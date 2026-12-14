"""
Evaluate a trained policy on one full trip and save what it did, second by second.

Writes two files to results/forward/ (the return trip: results/return/):

  action_profile[_stochastic].csv   one row per simulated second:
      time, position, x/y, speed, speed limit, the speed the driver followed,
      action (the target a as a fraction of the limit, 0 = coast) and its label,
      whether the simulator coasted (coast chosen, or the floor rule), the notch
      the simulator chose, grade, and the cumulative energy consumed
      (used by the RL), regenerated and net (reported only)
  eval_summary[_stochastic].json    trip totals: time, energy, arrival,
      deadline, reward, seconds coasting (and how many of them the floor rule
      chose) and per 10-point band of the target over the other seconds
      (10-20 %, ..., 90-100 %; below 10 % the env coasts), and the mean/min/max
      target while not coasting

rl/make_plots.py reads both.

Usage:
    source .venv/bin/activate
    python rl/evaluate.py --stochastic                  # latest checkpoint, sampled actions
    python rl/evaluate.py                               # mean actions
    python rl/evaluate.py --checkpoint checkpoints/policy_best.pth
    python rl/evaluate.py --stochastic --return-trip    # B→A trip, checkpoints/return/
    python rl/evaluate.py --stochastic --seed 1         # reproducible sampling
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Reuse training's factory + device so the eval policy can never drift from the
# trained one (same architecture and hyperparameters).
from rl.train import DEVICE, build_algorithm
from rl.train_env import (
    DEADLINE_STEPS,
    LINKS_FILE,
    NODES_FILE,
    SCHEDULE_S,
    TRAINS_FILE,
    TRAINS_FILE_RETURN,
    TARGET_SEMANTICS,
    NeTrainSimEnv,
    action_label,
)

_BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_BASE, "..", "results", "forward")
CHECKPOINT_DIR = os.path.join(_BASE, "..", "checkpoints")
# Return trip (B→A): separate checkpoints + outputs (see rl/train_return.py)
OUTPUT_DIR_RETURN = os.path.join(_BASE, "..", "results", "return")
CHECKPOINT_DIR_RETURN = os.path.join(CHECKPOINT_DIR, "return")

CSV_FIELDS = [
    "time_s",
    "position_m",
    "x_m",
    "y_m",
    "speed_mps",
    "speed_limit_mps",  # the limit the whole train must obey
    "applied_cap_mps",  # the speed the driver followed (target, or the limit when coasting)
    "action",  # the target a as a fraction of the limit, 0 = coast
    "target",  # "coast" or e.g. "73.4%"
    # 1 if the simulator coasted this second: coast chosen (a < 0.1), or a target
    # turned into coast by the floor rule (RL_TARGET_SEMANTICS=floor)
    "coasting",
    "notch",  # chosen by the simulator, not by the agent
    "acceleration_mps2",
    "grade_perc",  # in the direction of travel
    "next_stop_m",  # distance to the next station (or the end), as the agent sees it
    "energy_consumed_kwh_cum",  # used by the RL
    "energy_regenerated_kwh_cum",  # reported only
    "energy_net_kwh_cum",  # reported only
]


def load_route_xy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map distance along the route (forward direction, from node 1) to (x, y).

    Returns three parallel arrays (chainage_m, x_m, y_m) for np.interp. The links
    file lists the route's links in order; the node file's second line holds the
    x and y scale factors that convert its coordinates to metres."""
    nodes: dict[int, tuple[float, float]] = {}
    with open(NODES_FILE) as f:
        f.readline()  # description
        _count, x_scale, y_scale = (float(v) for v in f.readline().split()[:3])
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                nodes[int(parts[0])] = (
                    float(parts[1]) * x_scale,
                    float(parts[2]) * y_scale,
                )

    chainage, xs, ys = [0.0], [], []
    with open(LINKS_FILE) as f:
        f.readline()  # description
        f.readline()  # count / scales
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            from_id, to_id, length = int(parts[1]), int(parts[2]), float(parts[3])
            if not xs:
                xs.append(nodes[from_id][0])
                ys.append(nodes[from_id][1])
            chainage.append(chainage[-1] + length)
            xs.append(nodes[to_id][0])
            ys.append(nodes[to_id][1])
    return np.array(chainage), np.array(xs), np.array(ys)


def find_latest_checkpoint(checkpoint_dir: str = CHECKPOINT_DIR) -> str:
    """policy_best.pth, else policy_final.pth, else the highest epoch."""
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"No checkpoints directory found at {checkpoint_dir}")
    files = sorted(f for f in os.listdir(checkpoint_dir) if f.endswith(".pth"))
    if not files:
        raise FileNotFoundError(f"No .pth checkpoint files found in {checkpoint_dir}")
    for name in ("policy_best.pth", "policy_final.pth"):
        if name in files:
            return os.path.join(checkpoint_dir, name)
    return os.path.join(checkpoint_dir, files[-1])


def checkpoint_run_config(checkpoint_path: str) -> dict | None:
    """run_config.json next to a checkpoint (rl/train.py writes one per run since
    2026-11-28, and refuses to start in a folder that still holds older
    checkpoints, so it describes every .pth beside it), or None."""
    path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "run_config.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def checkpoint_semantics(checkpoint_path: str) -> str:
    """The target semantics the checkpoint was trained under (its run_config.json).
    No file → "target", the only semantics before 2026-11-28."""
    config = checkpoint_run_config(checkpoint_path)
    return (config or {}).get("target_semantics", "target")


def load_policy(checkpoint_path: str) -> ProbabilisticActorPolicy:
    """The trained policy from a checkpoint. Tianshou 2.x saves the whole PPO
    algorithm (policy.actor.*, critic.*, optimizer state). Tianshou 0.5.1
    checkpoints (actor.*, critic.*) and the discrete copies' 2.x checkpoints do
    not fit this actor (no sigma parameter), so they are refused."""
    algorithm = build_algorithm(DEVICE)
    state = torch.load(checkpoint_path, map_location=DEVICE)
    if "policy.actor.sigma_param" not in state:
        raise ValueError(
            f"{checkpoint_path} is not a checkpoint of this continuous policy "
            "(discrete or Tianshou 0.5.1); this copy needs one trained by its own "
            "rl/train.py"
        )
    algorithm.load_state_dict(state)
    algorithm.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    trained = checkpoint_semantics(checkpoint_path)
    if trained != TARGET_SEMANTICS:
        # e.g. a first-run checkpoint (target) driven under today's floor rule: the
        # trip is valid but measures another policy than the one trained
        print(
            f"WARNING: this checkpoint was trained under '{trained}' target semantics, "
            f"but RL_TARGET_SEMANTICS is '{TARGET_SEMANTICS}' now; the trip runs "
            f"under '{TARGET_SEMANTICS}'.",
            flush=True,
        )
    return algorithm.policy


def choose_action(
    policy: ProbabilisticActorPolicy, obs: np.ndarray, stochastic: bool
) -> float:
    """The target a in [0, 1] (below 0.1 coasts): the mean of the policy's Gaussian (its
    mode, as on the test trips in training), or a sample from it (--stochastic).

    The mean of a wide Gaussian can be unrepresentative; sampling reflects how the
    policy was trained. Either way the raw action goes through policy.map_action,
    as in training: clipped to [-1, 1], then mapped to a = (raw + 1) / 2."""
    obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        loc_scale, _ = policy.actor(obs_t)  # the Gaussian's mean and std
        dist = policy.dist_fn(loc_scale)
        raw = dist.sample() if stochastic else dist.mode
    return float(policy.map_action(raw.cpu().numpy()).reshape(-1)[0])


def run_episode(
    policy: ProbabilisticActorPolicy,
    trains_file: str = TRAINS_FILE,
    stochastic: bool = False,
    reverse: bool | None = None,
    verbose: bool = True,
) -> tuple[list[dict], dict]:
    """Drive one full trip. Returns (per-second rows, trip summary). The trip, its
    deadline and the x/y direction follow the trains file (env.trip); reverse is
    kept for old callers and must agree with it."""
    env = NeTrainSimEnv(trains_file=trains_file)
    if reverse is not None and reverse != (env.trip == "return"):
        raise ValueError(f"reverse={reverse} but {trains_file} is the {env.trip} trip")
    reverse = env.trip == "return"
    env.record_trace = True
    obs, _ = env.reset()
    chainage, xs, ys = load_route_xy()

    decisions = 0
    terminated = truncated = False
    if verbose:
        print(
            f"{'Decision':>8}  {'Time(s)':>8}  {'Pos(m)':>9}  {'Speed(m/s)':>10}  "
            f"{'Action':>6}  {'Consumed(kWh)':>13}"
        )
    while not (terminated or truncated):
        action = choose_action(policy, obs, stochastic)
        obs, _, terminated, truncated, _ = env.step(action)
        decisions += 1
        if verbose and decisions % 100 == 0:
            s = env._last_state
            print(
                f"{decisions:>8}  {env._step_count:>8}  {float(s['position_m']):>9.0f}  "
                f"{float(s['speed_mps']):>10.2f}  {action_label(action):>6}  "
                f"{env._cum_energy_kwh:>13.1f}"
            )

    trace = env.trace
    last = env._last_state
    reward = env._episode_reward
    arrived = env.arrived  # terminated is also True at the timeout
    env.close()

    # The trip's own path length (the train may not use every link in the file).
    # On the return trip, position counts from the far end, so it is turned into
    # forward chainage before looking up (x, y).
    path_len = float(trace[0]["position_m"]) + float(trace[0]["remaining_dist_m"])
    rows = []
    for s in trace:
        pos = float(s["position_m"])
        chain = path_len - pos if reverse else pos
        rows.append(
            {
                "time_s": s["time_s"],
                "position_m": round(pos, 2),
                "x_m": round(float(np.interp(chain, chainage, xs)), 2),
                "y_m": round(float(np.interp(chain, chainage, ys)), 2),
                "speed_mps": round(float(s["speed_mps"]), 4),
                "speed_limit_mps": round(float(s["speed_limit_mps"]), 4),
                "applied_cap_mps": round(float(s["applied_cap_mps"]), 4),
                "action": round(s["action"], 4),
                "target": action_label(s["action"]),
                "coasting": int(bool(s["coasting"]) or s["action"] == 0.0),
                "notch": int(s["notch"]),
                "acceleration_mps2": round(float(s["acceleration_mps2"]), 4),
                "grade_perc": float(s["grade_perc"]),
                "next_stop_m": round(float(s["next_stop_m"]), 1),
                "energy_consumed_kwh_cum": round(
                    float(s["energy_consumed_kwh_cum"]), 5
                ),
                "energy_regenerated_kwh_cum": round(
                    float(s["energy_regenerated_kwh_cum"]), 5
                ),
                "energy_net_kwh_cum": round(float(s["energy_net_kwh_cum"]), 5),
            }
        )

    trip_time = int(rows[-1]["time_s"])
    trip = env.trip
    deadline = DEADLINE_STEPS[trip]
    # Seconds coasting (coast chosen, or the floor rule), and the other seconds per
    # 10-point band of the target: [10, 20) %, ..., [80, 90) %, [90, 100] % of the
    # limit (as make_plots.py draws; targets below 10 % coast, COAST_BELOW)
    coast = np.array([r["coasting"] == 1 for r in rows])
    coast_chosen = np.array([r["target"] == "coast" for r in rows])
    target_pct = np.array([100 * r["action"] for r in rows])[~coast]
    band = np.clip(np.round(target_pct, 2) // 10, 1, 9).astype(int) - 1
    seconds_per_band = np.bincount(band, minlength=9)
    summary = {
        "trip": trip,
        "policy": "continuous",  # the run's name in charts
        "action_space": "continuous",  # a in [0, 1], 0 = coast
        # the mean of the policy's Gaussian, or samples from it
        "actions": "sampled" if stochastic else "mean",
        "target_semantics": TARGET_SEMANTICS,  # see rl/train_env.py
        "arrived": bool(arrived),
        "trip_time_s": trip_time,
        "schedule_s": SCHEDULE_S[trip],
        "deadline_s": deadline,  # the schedule minus ARRIVAL_MARGIN_S
        "on_time": bool(arrived and trip_time <= deadline),
        "late_s": max(0, trip_time - deadline),
        "distance_m": round(float(last["position_m"]), 1),
        "decisions": decisions,
        "energy_consumed_kwh": round(float(last["energy_consumed_kwh_cum"]), 3),
        # reported only, never used by the RL
        "energy_regenerated_kwh": round(float(last["energy_regenerated_kwh_cum"]), 3),
        "energy_net_kwh": round(float(last["energy_net_kwh_cum"]), 3),
        "episode_reward": round(reward, 2),
        "seconds_coasting": int(coast.sum()),
        # of them, seconds the agent chose a target but the floor rule coasted
        "seconds_coasting_floor_rule": int((coast & ~coast_chosen).sum()),
        "seconds_per_target_band": {
            f"{10 * (b + 1)}-{10 * (b + 2)} %": int(n)
            for b, n in enumerate(seconds_per_band)
        },
        # the target over the seconds not coasting, % of the limit (None: only coasted)
        "target_pct_not_coasting": (
            {
                "mean": round(float(target_pct.mean()), 2),
                "min": round(float(target_pct.min()), 2),
                "max": round(float(target_pct.max()), 2),
            }
            if target_pct.size
            else None
        ),
    }
    return rows, summary


def eval_policy(
    policy: ProbabilisticActorPolicy,
    trains_file: str = TRAINS_FILE,
    stochastic: bool = False,
) -> dict:
    """Score a checkpoint programmatically: the trip summary only, no files."""
    _rows, summary = run_episode(policy, trains_file, stochastic, verbose=False)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to .pth checkpoint (default: best/final/latest in "
        "checkpoints/, or checkpoints/return/ with --return-trip)",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the policy instead of taking its mean",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for --stochastic sampling (reproducible runs)",
    )
    parser.add_argument(
        "--return-trip",
        action="store_true",
        help="Evaluate the B→A return trip (TRAIN_RETURN_FILE, "
        "checkpoints/return/, results/return/)",
    )
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    checkpoint_dir = CHECKPOINT_DIR_RETURN if args.return_trip else CHECKPOINT_DIR
    output_dir = OUTPUT_DIR_RETURN if args.return_trip else OUTPUT_DIR
    trains_file = TRAINS_FILE_RETURN if args.return_trip else TRAINS_FILE
    checkpoint = args.checkpoint or find_latest_checkpoint(checkpoint_dir)

    print(
        f"Trip: {'B→A return' if args.return_trip else 'A→B forward'}  "
        f"({'sampled' if args.stochastic else 'mean'} actions)"
    )
    policy = load_policy(checkpoint)
    rows, summary = run_episode(policy, trains_file, args.stochastic)
    summary["checkpoint"] = os.path.relpath(checkpoint)
    # target_semantics is what this trip ran under; this is what the policy learned under
    summary["trained_target_semantics"] = checkpoint_semantics(checkpoint)

    # make_plots.py looks for exactly these names
    suffix = "_stochastic" if args.stochastic else ""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"action_profile{suffix}.csv")
    json_path = os.path.join(output_dir, f"eval_summary{suffix}.json")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    status = "ARRIVED" if summary["arrived"] else "TIMEOUT"
    on_time = "on time" if summary["on_time"] else f"{summary['late_s']:,} s late"
    t = summary["target_pct_not_coasting"]
    target = (
        f"  target otherwise   : mean {t['mean']:.1f} %, min {t['min']:.1f} %, "
        f"max {t['max']:.1f} % of the limit\n"
        if t
        else ""
    )
    print(
        f"\n[{status}] {summary['trip_time_s']:,} s ({on_time}, deadline {summary['deadline_s']:,} s), "
        f"{summary['decisions']} decisions\n"
        f"  energy consumed    : {summary['energy_consumed_kwh']:>9.2f} kWh   (used by the RL)\n"
        f"  energy regenerated : {summary['energy_regenerated_kwh']:>9.2f} kWh   (reported only)\n"
        f"  net energy         : {summary['energy_net_kwh']:>9.2f} kWh   (reported only)\n"
        f"  coasting           : {summary['seconds_coasting']:>9,} s"
        f"  ({summary['seconds_coasting_floor_rule']:,} s of them by the floor rule)\n"
        f"{target}"
        f"\nPer-second profile → {os.path.relpath(csv_path)}  ({len(rows):,} rows)\n"
        f"Trip summary       → {os.path.relpath(json_path)}"
    )


if __name__ == "__main__":
    main()
