"""
Before training: is the reward's best policy the cheapest on-time policy, for the
mean-action trips PPO is tested on AND for the sampled trips it trains on?

Every trip is driven only through NeTrainSimEnv.step(), so the target semantics
(RL_TARGET_SEMANTICS: the floor rule), the smoothness charge, the terminal handling
and the reward are the env's own. A subclass (_Recorder) keeps, per 15-s decision,
the energy consumed, the behind-schedule fraction, the overspeed, the late seconds
and the target change. The reward is linear in their sums, so each trip stores them
(undiscounted and at DISCOUNT, PPO's per-decision discount) and is rescored at any
weights. Self-check: rescoring a trip at the env's own weights must give
env._episode_reward (gamma 1) and the discounted sum of step()'s rewards (DISCOUNT)
to 1e-6, or the run stops.

Candidates per trip:
  - constant targets a on a 1 % grid, mean action (default 0.30-1.00);
  - sampled constant means from 0.03 below the cheapest on-time constant up to 1.00,
    plus 1.02, 1.05, 1.10 (the policy's mean is unbounded; a sample is clipped) and
    MU_INIT_A +/- 0.02. PPO-exact: raw = clip(N(2 mu - 1, 2 sigma), -1, 1),
    a = (raw + 1) / 2, a fresh draw every decision, the same seeds for every mean
    (paired), sigma = SIGMA_INIT_A;
  - the reference profiles in rl/reference_profiles.json, mean action and sampled;
  - optionally a checkpoint (--checkpoint), mean action and sampled (its own sigma).

Tests, on the discounted reward at the current weights (what PPO maximises).
E* = least energy of any on-time mean-action candidate; J_d = mean-action reward,
J_s = mean sampled reward over the seeds.
  T1 the argmax of J_d is on time and uses at most 1 kWh more than E*
  T2 the argmax of J_s has an on-time mean-action trip at most 2 kWh above E* (the
     time margin sampling noise forces)
  T3 table: the J_d and J_s picks and their energy gaps for W_PACE 0 ... 20, late
     picks marked
  T4 the noise cost does not depend on the mean: OLS slope of J_s - J_d against the
     constant mean within +/-1 reward per 0.01, over the means below 1.00 whose
     trips are all on time (late seconds and the clip above 1.00 move J_s - J_d for
     other reasons; the slope over all means is printed for information)
  T5 no trap: from the argmax of J_s up to 1.10, J_s never rises above its lowest
     value at a smaller mean by more than 2 paired standard errors AND the reward of
     1 kWh (W_ENERGY, T1's tolerance)
  T6 the constants rank the same way in both views: Spearman(J_d, J_s) >= 0.95
  T7 at the starting mean MU_INIT_A the paired J_s slope (+/-0.02) points toward
     the cheapest on-time constant
The policy-gradient signal-to-noise test is not computed: it needs a fitted critic.

Measured 2026-11-28 (floor semantics, W_PACE 0, sigma_a 0.02), all tests PASS.
Forward, full default (476 trips, about 2 min on 6 workers): E* = 717.97 kWh (profile
sections_least_kwh, 7,680 s), also the argmax of J_d; the argmax of J_s is the
sections_60s_margin profile, 719.24 kWh (+1.27: sections_least_kwh was late in 9/10
sampled trips); cheapest on-time constant 0.72 = 768.27 kWh, 7,660 s, also the best
sampled constant; noise cost 4-11 kWh on the on-time constants below 1.00, 14-17 on the
profiles; T4 slope +0.13 per 0.01 (-0.46 over all 35 means), T6 Spearman 0.999,
T7 -73.6 +/- 2.0 from 0.83 to 0.87. From W_PACE 0.5 up the reward picks the
pace-feasible profile (+17.56 kWh). Return, full default (704 trips): E* = 124.00
kWh (tenths_least_kwh, 7,560 s), the argmax of J_d; the argmax of J_s is
tenths_30s_margin, 124.80 kWh (+0.81); cheapest on-time constant 0.47 = 133.20 kWh,
7,546 s; T4 -0.29, T6 1.000, T7 -73.4 +/- 3.5 from 0.73 to 0.77. Both trips: 1,180
trips in about 5 min on 6 workers; --quick: 156 trips, 40 s.
Under the first run's settings ("target" semantics, W_PACE 20, start 0.95), --quick
forward FAILS T4 (+1.58), T5 (J_s rises 103.9 +/- 7.1 from 0.97 to 1.05: the trap
that run drifted into) and T6 (0.656).

Usage:
    python -W ignore rl/reward_theory.py                 # both trips → results/<trip>/reward_theory.json
    python -W ignore rl/reward_theory.py --quick         # smoke test: 3 seeds, 5 % grids
    python -W ignore rl/reward_theory.py --trip return --checkpoint checkpoints/return/policy_best.pth
    python -W ignore rl/reward_theory.py --trip forward --seeds 20 --sigma 0.03 --out /tmp/rt
"""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl.evaluate import checkpoint_run_config, choose_action, load_policy
from rl.train import DISCOUNT, MU_INIT_A, SIGMA_INIT_A
from rl.train_env import (
    ARRIVAL_BONUS,
    DEADLINE_STEPS,
    FLOOR_BAND_MPS,
    LATE_PENALTY,
    ON_TIME_BONUS,
    TARGET_SEMANTICS,
    TIMEOUT_PENALTY,
    TOTAL_ROUTE_LENGTH_M,
    TRAINS_FILE,
    TRAINS_FILE_RETURN,
    W_ENERGY,
    W_LATE,
    W_OVERSPEED,
    W_PACE,
    W_SMOOTH,
    NeTrainSimEnv,
    action_value,
    effective_target,
    target_change,
)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(_REPO, "results")  # <out>/<trip>/reward_theory.json
PROFILES_FILE = os.path.join(_REPO, "rl", "reference_profiles.json")
# The env's weights; the reward is rescored at these unless a test varies one.
WEIGHTS = {
    "energy": W_ENERGY,
    "pace": W_PACE,
    "overspeed": W_OVERSPEED,
    "late": W_LATE,
    "late_penalty": LATE_PENALTY,
    "smooth": W_SMOOTH,
    "arrival": ARRIVAL_BONUS,
    "on_time": ON_TIME_BONUS,
    "timeout": TIMEOUT_PENALTY,
}
W_PACE_TABLE = [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
# Means past 1.00: the mean head is unbounded and a sample is clipped at a = 1, so
# above 1 the noise fades out. Under "target" semantics that made a plateau that
# beat the means just below 1 (2026-11-28: forward sampled reward -697.7 at 1.00,
# -637.0 at 1.05); T5 looks for it.
EXTRA_MEANS = [1.02, 1.05, 1.10]


class _Recorder(NeTrainSimEnv):
    """The env, unchanged, plus one row per decision (step() call):
    [energy kWh, sum of behind_frac, sum of overspeed m/s, late seconds, target change]."""

    def reset(self, *args, **kwargs):
        self.decisions = []
        return super().reset(*args, **kwargs)

    def step(self, action):
        # exactly what step() charges W_SMOOTH for: 0 on the first decision
        a = effective_target(action_value(action))
        prev = self._prev_action
        change = target_change(a, prev) if prev is not None else 0.0
        self.decisions.append([0.0, 0.0, 0.0, 0.0, change])
        return super().step(action)

    def _sim_step(self, action):
        out = super()._sim_step(action)
        st = self._last_state
        row = self.decisions[-1]
        row[0] += self._last_step_energy_kwh
        row[1] += self._behind_frac(float(st["position_m"]))
        # speed_limit_mps is the limit the env's overspeed term uses
        row[2] += max(0.0, float(st["speed_mps"]) - float(st["speed_limit_mps"]))
        row[3] += self._step_count > self._deadline
        return out


def _sums(rows: np.ndarray, g: float) -> dict:
    """The reward's ingredients summed with decision k weighted by g**k."""
    w = g ** np.arange(len(rows))
    late = np.flatnonzero(rows[:, 3] > 0)
    return {
        "E": float(w @ rows[:, 0]),
        "B": float(w @ rows[:, 1]),
        "OS": float(w @ rows[:, 2]),
        "L": float(w @ rows[:, 3]),
        # LATE_PENALTY falls in the decision holding the first late second
        "late_once": float(w[late[0]]) if late.size else 0.0,
        "D": float(w @ rows[:, 4]),
        "term_w": float(w[-1]),  # the arrival bonus / timeout penalty decision
    }


def score(rec: dict, w: dict = WEIGHTS, view: str = "gd") -> float:
    """A stored trip's episode reward at weights w; view "g1" undiscounted, "gd" at
    DISCOUNT per decision (the return PPO maximises)."""
    s = rec["sums"][view]
    terminal = {
        "on_time": w["arrival"] + w["on_time"],
        "late": w["arrival"],
        "timeout": -w["timeout"],
    }[rec["end"]]
    return (
        -w["energy"] * s["E"]
        - w["pace"] * s["B"]
        - w["overspeed"] * s["OS"]
        - w["late"] * s["L"]
        - w["late_penalty"] * s["late_once"]
        - w["smooth"] * s["D"]
        + s["term_w"] * terminal
    )


def _fmt(mu: float) -> str:
    return f"{mu:.2f}" if abs(mu - round(mu, 2)) < 1e-9 else f"{mu:g}"


def const_spec(mu: float, seed=None, sigma: float = 0.0) -> dict:
    return {"kind": "const", "key": f"const {_fmt(mu)}", "mu": mu, "seed": seed, "sigma": sigma}


def run_trip(trip: str, spec: dict) -> dict:
    """Drive one trip with the policy in spec; return its summary and sums."""
    env = _Recorder(trains_file=TRAINS_FILE_RETURN if trip == "return" else TRAINS_FILE)
    try:
        obs, _ = env.reset()
        seed, sigma = spec["seed"], spec.get("sigma", 0.0)
        rng = np.random.default_rng(seed) if seed is not None else None
        policy = None
        if spec["kind"] == "checkpoint":
            torch.set_num_threads(1)  # one simulator per worker; no thread contention
            policy = load_policy(spec["path"])
            if seed is not None:
                torch.manual_seed(seed)
        done, k, ret_gd = False, 0, 0.0  # ret_gd: the discounted return of step()'s rewards
        while not done:
            if policy is not None:
                a = choose_action(policy, obs, stochastic=seed is not None)
            else:
                if spec["kind"] == "const":
                    mu = spec["mu"]
                else:  # profile: the section holding the train's position now
                    x = float(env._last_state["position_m"]) / TOTAL_ROUTE_LENGTH_M
                    mu = spec["targets"][int(np.searchsorted(spec["breaks_frac"], x, side="right"))]
                if rng is None:
                    a = min(max(mu, 0.0), 1.0)  # the mean action (the policy's mode, clipped)
                else:
                    raw = 2 * mu - 1 + 2 * sigma * rng.standard_normal()
                    a = (min(max(raw, -1.0), 1.0) + 1) / 2
            obs, r, terminated, truncated, _ = env.step(a)
            ret_gd += DISCOUNT**k * r
            done, k = terminated or truncated, k + 1
        rows = np.array(env.decisions)
        if not env.arrived:
            end = "timeout"
        else:
            end = "late" if env._step_count > env._deadline else "on_time"
        rec = {
            "trip": trip,
            **{f: spec.get(f) for f in ("kind", "key", "mu", "seed")},
            "energy_kwh": env._cum_energy_kwh,  # consumed, incl. the bootstrap second
            "time_s": env._step_count,
            "end": end,
            "decisions": len(rows),
            "sums": {"g1": _sums(rows, 1.0), "gd": _sums(rows, DISCOUNT)},
            "env_reward": env._episode_reward,
        }
        # gamma 1 against the env's own total; at DISCOUNT against step()'s rewards,
        # which also checks the per-decision grouping
        rec["self_check_err"] = max(
            abs(score(rec, WEIGHTS, "g1") - env._episode_reward),
            abs(score(rec, WEIGHTS, "gd") - ret_gd),
        )
        if not rec["self_check_err"] <= 1e-6:
            raise RuntimeError(
                f"self-check failed: {trip} {spec['key']} seed {seed}: rescored "
                f"{score(rec, WEIGHTS, 'g1'):.9f} vs env {env._episode_reward:.9f}, "
                f"discounted {score(rec, WEIGHTS, 'gd'):.9f} vs {ret_gd:.9f}"
            )
        return rec
    finally:
        env.close()


def _job(job):
    trip, spec = job
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # the env prints a line per trip
            return run_trip(trip, spec)
    except Exception:
        return {"trip": trip, "key": spec["key"], "seed": spec["seed"], "error": traceback.format_exc()}


def run_jobs(pool, jobs: list, label: str) -> tuple[list, float]:
    """Run the jobs (one trip each); stop with every failure printed."""
    t0, out, n = time.time(), [], len(jobs)
    for i, rec in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
        out.append(rec)
        if i % max(1, n // 5) == 0 or i == n:
            print(f"  {label}: {i}/{n} trips, {time.time() - t0:.0f} s", flush=True)
    errors = [r for r in out if "error" in r]
    for r in errors:
        print(f"\nJOB FAILED: {r['trip']} {r['key']} seed {r['seed']}\n{r['error']}", file=sys.stderr)
    if errors:
        sys.exit(f"{len(errors)} of {n} trips failed (tracebacks above)")
    return out, time.time() - t0


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (means above 1.00 share one mean-action trip)."""
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def _paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean and standard error of the paired differences a - b (same seeds)."""
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def analyze(trip: str, recs: list, cfg: dict, profiles: dict) -> dict:
    """Ground truth, the tests and the console report for one trip."""
    det = {r["key"]: r for r in recs if r["seed"] is None}
    samp: dict[str, list] = {}
    for r in sorted((r for r in recs if r["seed"] is not None), key=lambda r: r["seed"]):
        samp.setdefault(r["key"], []).append(r)

    def det_of(key: str) -> dict:  # the mean-action trip of a sampled candidate
        r0 = samp[key][0]
        return det[const_spec(min(r0["mu"], 1.0))["key"]] if r0["kind"] == "const" else det[key]

    def picks(w: dict) -> tuple[str, str, dict]:
        jd = {k: score(r, w) for k, r in det.items()}
        js = {k: np.array([score(r, w) for r in rs]) for k, rs in samp.items()}
        return max(jd, key=jd.get), max(js, key=lambda k: js[k].mean()), js

    on_time = {k: r for k, r in det.items() if r["end"] == "on_time"}
    if not on_time:
        sys.exit(f"{trip}: no mean-action candidate arrives by the {DEADLINE_STEPS[trip]:,} s deadline")
    star = min(on_time, key=lambda k: on_time[k]["energy_kwh"])
    e_star = on_time[star]["energy_kwh"]
    consts_ok = [k for k, r in on_time.items() if r["kind"] == "const"]
    # eco: the CHEAPEST on-time constant (the old script took the slowest one)
    eco = min(consts_ok, key=lambda k: on_time[k]["energy_kwh"])
    best_d, best_s, js = picks(WEIGHTS)
    robust = [k for k, rs in samp.items()
              if det_of(k)["end"] == "on_time" and all(r["end"] == "on_time" for r in rs)]
    robust_key = min(robust, key=lambda k: det_of(k)["energy_kwh"]) if robust else None

    rows = []
    for k, rs in samp.items():
        E = np.array([r["energy_kwh"] for r in rs])
        T = np.array([r["time_s"] for r in rs])
        d = det_of(k)
        rows.append({
            "key": k, "kind": rs[0]["kind"], "mu": rs[0]["mu"],
            "J_s": float(js[k].mean()), "J_s_se": float(js[k].std(ddof=1) / np.sqrt(len(rs))),
            "J_d": score(d), "energy_s_kwh": float(E.mean()), "energy_d_kwh": d["energy_kwh"],
            "noise_cost_kwh": float(E.mean() - d["energy_kwh"]),
            "p_late": float(np.mean([r["end"] != "on_time" for r in rs])),
            "time_mean_s": float(T.mean()), "time_sd_s": float(T.std(ddof=1)), "time_max_s": int(T.max()),
        })
    rows.sort(key=lambda r: (r["kind"] != "const", r["mu"] or 0.0, r["key"]))
    const_rows = [r for r in rows if r["kind"] == "const"]
    mus = np.array([r["mu"] for r in const_rows])
    by_mu = {r["mu"]: r["key"] for r in const_rows}
    tests = {}

    def p_late(key: str) -> float:  # share of a sampled candidate's trips not on time
        return float(np.mean([r["end"] != "on_time" for r in samp[key]]))

    # A late pick can use LESS energy than E* (negative gap), so on time is required.
    gap1 = det[best_d]["energy_kwh"] - e_star
    end1 = det[best_d]["end"]
    tests["T1"] = {"pass": end1 == "on_time" and gap1 <= 1.0, "argmax_J_d": best_d,
                   "end": end1, "energy_kwh": det[best_d]["energy_kwh"], "gap_kwh": gap1}
    gap2 = det_of(best_s)["energy_kwh"] - e_star
    end2 = det_of(best_s)["end"]
    tests["T2"] = {"pass": end2 == "on_time" and gap2 <= 2.0, "argmax_J_s": best_s, "mean_action_end": end2,
                   "p_late": p_late(best_s), "mean_action_energy_kwh": det_of(best_s)["energy_kwh"], "gap_kwh": gap2}
    table = []
    for wp in sorted(set(W_PACE_TABLE) | {W_PACE}):
        pd, ps, _ = picks(dict(WEIGHTS, pace=wp))
        table.append({"w_pace": wp, "det_pick": pd, "det_gap_kwh": det[pd]["energy_kwh"] - e_star,
                      "det_end": det[pd]["end"], "samp_pick": ps,
                      "samp_gap_kwh": det_of(ps)["energy_kwh"] - e_star, "samp_p_late": p_late(ps)})
    tests["T3"] = {"table": table}
    y = np.array([r["J_s"] - r["J_d"] for r in const_rows])
    slope = float(np.polyfit(mus, y, 1)[0]) * 0.01
    # The noise cost alone: the means below 1.00 whose trips are all on time. Late
    # means move J_s - J_d through the late seconds (one late sampled trip moves its
    # mean's J_s by about 7,000 / seeds), and from 1.00 up the clip switches the
    # noise (and the smoothness charge it causes) off. In the first full forward run
    # the slope was +0.13 over these, -0.46 over all 35 means and -1.30 over 0.69-1.00.
    calm = np.array([r["mu"] < 1.0 and r["p_late"] == 0 and det_of(r["key"])["end"] == "on_time"
                     for r in const_rows])
    slope_calm = float(np.polyfit(mus[calm], y[calm], 1)[0]) * 0.01 if calm.sum() > 1 else None
    # The verdict uses the calm means: at least 3, else it cannot be judged (FAIL).
    tests["T4"] = {"pass": slope_calm is not None and calm.sum() >= 3 and abs(slope_calm) <= 1.0,
                   "slope_per_0.01_on_time_below_1": slope_calm, "n_means_on_time_below_1": int(calm.sum()),
                   "slope_per_0.01_all_means": slope, "means": [float(mus.min()), float(mus.max())]}
    # Each mean above the argmax against the LOWEST J_s at a smaller mean from the
    # argmax up (paired), so a rise spread over many small grid steps still counts.
    # A rise must exceed both 2 paired SE and the reward of 1 kWh (T1's tolerance):
    # past 1.00 the clip leaves J_s nearly flat (forward 1.05 -> 1.10: +0.5, SE 0.5).
    # The running minimum is taken over means with no late sampled trip (plus the
    # argmax): one late trip (about -7,000 / seeds) would otherwise become the
    # minimum and hide a later trap inside its own standard error.
    start = int(np.argmax([r["J_s"] for r in const_rows]))
    tol = W_ENERGY * 1.0
    steps = []
    for i in range(start + 1, len(mus)):
        pool = [j for j in range(start, i) if j == start or const_rows[j]["p_late"] == 0]
        low = min(pool, key=lambda j: const_rows[j]["J_s"])
        m, se = _paired(js[by_mu[mus[i]]], js[by_mu[mus[low]]])
        steps.append({"from": float(mus[low]), "to": float(mus[i]), "rise": m, "se": se,
                      "trap": bool(m > 2 * se and m > tol)})
    traps = [st for st in steps if st["trap"]]
    # reported: the failing step with the largest rise / SE, else the largest rise
    worst = (max(traps, key=lambda st: st["rise"] / max(st["se"], 1e-12)) if traps
             else max((st for st in steps if st["rise"] > 0), key=lambda st: st["rise"], default=None))
    tests["T5"] = {"pass": not any(s["trap"] for s in steps), "largest_rise": worst,
                   "tolerance_reward": tol, "steps": steps}
    rho = float(np.corrcoef(_ranks(np.array([r["J_d"] for r in const_rows])),
                            _ranks(np.array([r["J_s"] for r in const_rows])))[0, 1])
    tests["T6"] = {"pass": rho >= 0.95, "spearman": rho, "n_means": len(const_rows)}
    mu0 = MU_INIT_A[trip]
    lo_k, hi_k = const_spec(round(mu0 - 0.02, 4))["key"], const_spec(round(mu0 + 0.02, 4))["key"]
    m7, se7 = _paired(js[hi_k], js[lo_k])
    eco_mu = det[eco]["mu"]
    toward = m7 < 0 if eco_mu < mu0 else (m7 > 0 if eco_mu > mu0 else abs(m7) <= 2 * se7)
    tests["T7"] = {"pass": bool(toward), "mu0": mu0, "diff": m7, "se": se7, "eco_mu": eco_mu}
    for t in tests.values():
        if "pass" in t:
            t["pass"] = bool(t["pass"])

    # ── console report ───────────────────────────────────────────────────────
    n = cfg["seeds"]
    print(f"\n=== {trip.upper()} trip: deadline {DEADLINE_STEPS[trip]:,} s, {TARGET_SEMANTICS} semantics, "
          f"sigma_a {cfg['sigma']:g}, {n} seeds, W_PACE {W_PACE:g}, J at gamma {DISCOUNT} ===")
    er = det[eco]
    print(f"eco (cheapest on-time constant): {eco} = {er['energy_kwh']:.2f} kWh, {er['time_s']:,} s")
    stored = {p["name"]: p for p in profiles.get(trip, [])}
    same = (profiles["measured_with"]["target_semantics"] == TARGET_SEMANTICS
            and profiles["measured_with"]["deadline_s"][trip] == DEADLINE_STEPS[trip])
    for k, r in det.items():
        if r["kind"] == "const":
            continue
        line = f"  {k:<34} {r['energy_kwh']:8.2f} kWh {r['time_s']:6,} s  {r['end']}"
        p = stored.get(k.removeprefix("profile ")) if r["kind"] == "profile" else None
        if p is not None:
            ok = abs(r["energy_kwh"] - p["energy_kwh"]) <= 0.01 and r["time_s"] == p["time_s"]
            line += f"  stored {p['energy_kwh']:.2f} / {p['time_s']:,}: " + (
                ("reproduced" if ok else "DIFFERS") if same else "stored under other settings")
        print(line)
    print(f"E* = {e_star:.2f} kWh ({star}, {on_time[star]['time_s']:,} s)")
    if robust_key:
        print(f"E*_robust = {det_of(robust_key)['energy_kwh']:.2f} kWh ({robust_key}, 0/{n} sampled trips late)")
    else:
        print(f"E*_robust: none (every sampled candidate had a late trip)")
    print(f"\nsampled candidates (J +/- SE; noise = sampled - mean-action kWh; time mean/SD/max s):")
    for r in rows:
        print(f"  {r['key']:<34} J_s {r['J_s']:9.1f} +/- {r['J_s_se']:5.1f}  J_d {r['J_d']:9.1f}  "
              f"{r['energy_s_kwh']:7.1f} kWh  noise {r['noise_cost_kwh']:+6.1f}  late {r['p_late']:4.0%}  "
              f"{r['time_mean_s']:6.0f} / {r['time_sd_s']:3.0f} / {r['time_max_s']:,}")
    v = {True: "PASS", False: "FAIL"}
    t = tests
    print(f"\nT1 {v[t['T1']['pass']]}  argmax J_d = {best_d}, {t['T1']['energy_kwh']:.2f} kWh, {end1}: "
          f"{gap1:+.2f} kWh over E* (limit: on time, 1)")
    print(f"T2 {v[t['T2']['pass']]}  argmax J_s = {best_s}, mean-action {t['T2']['mean_action_energy_kwh']:.2f} kWh, "
          f"{end2}, sampled late {t['T2']['p_late']:.0%}: {gap2:+.2f} kWh over E* (limit: on time, 2)")
    print("T3 the reward's picks by W_PACE (energy gap to E*, kWh):")
    for row in table:
        mark = "  <- current" if row["w_pace"] == W_PACE else ""
        late_d = "" if row["det_end"] == "on_time" else f" {row['det_end'].upper()}"
        late_s = f" late {row['samp_p_late']:.0%}" if row["samp_p_late"] else ""
        print(f"     W_PACE {row['w_pace']:>5g}: mean action {row['det_pick']:<34} {row['det_gap_kwh']:+7.2f}{late_d}   "
              f"sampled {row['samp_pick']:<34} {row['samp_gap_kwh']:+7.2f}{late_s}{mark}")
    calm_txt = (f"{slope_calm:+.2f} reward per 0.01 over {int(calm.sum())} on-time means below 1.00"
                if calm.sum() >= 3 else
                f"needs at least 3 on-time means below 1.00, has {int(calm.sum())}")
    print(f"T4 {v[t['T4']['pass']]}  slope of J_s - J_d: {calm_txt} (limit +/-1); "
          f"over all means {_fmt(mus.min())}-{_fmt(mus.max())}: {slope:+.2f} (information)")
    w5 = worst
    rise = (f"{'trap' if w5['trap'] else 'largest rise'} {_fmt(w5['from'])} -> {_fmt(w5['to'])}: "
            f"{w5['rise']:+.1f} (paired SE {w5['se']:.1f})" if w5 else "J_s never rises")
    fall = const_rows[start]["J_s"] - const_rows[-1]["J_s"]
    print(f"T5 {v[t['T5']['pass']]}  from argmax J_s {_fmt(mus[start])} up to {_fmt(mus.max())}: {rise} "
          f"(limit: 2 SE and {tol:g}); J_s falls {fall:.1f} in all")
    print(f"T6 {v[t['T6']['pass']]}  Spearman(J_d, J_s) over {len(const_rows)} constant means = {rho:.3f} (limit 0.95)")
    print(f"T7 {v[t['T7']['pass']]}  J_s({_fmt(mu0 + 0.02)}) - J_s({_fmt(mu0 - 0.02)}) = {m7:+.1f} +/- {se7:.1f} "
          f"(paired SE); eco {_fmt(eco_mu)} is {'below' if eco_mu < mu0 else 'above'} the start {_fmt(mu0)}")
    print("policy-gradient SNR: not computed (needs a fitted critic)")
    err = max(r["self_check_err"] for r in recs)
    print(f"self-check: {len(recs)} trips, max |rescored - env reward| = {err:.2e} (current weights, gamma 1 and {DISCOUNT})")
    return {
        "trip": trip, "deadline_s": DEADLINE_STEPS[trip], "mu_init_a": mu0,
        "eco": {"key": eco, "energy_kwh": er["energy_kwh"], "time_s": er["time_s"]},
        "E_star": {"key": star, "energy_kwh": e_star, "time_s": on_time[star]["time_s"]},
        "E_star_robust": ({"key": robust_key, "energy_kwh": det_of(robust_key)["energy_kwh"]}
                          if robust_key else None),
        "tests": tests,
        "policy_gradient_snr": "not computed: needs a fitted critic",
        "sampled": rows,
        "self_check_max_err": err,
        "trips": recs,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trip", choices=["forward", "return", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=None, help="paired seeds (default 10, --quick 3)")
    ap.add_argument("--sigma", type=float, default=SIGMA_INIT_A, help="sampling std in a")
    ap.add_argument("--grid", type=float, nargs=2, default=[0.30, 1.00], metavar=("LO", "HI"),
                    help="mean-action constants from LO to HI")
    ap.add_argument("--step", type=float, default=None, help="grid step (default 0.01, --quick 0.05)")
    ap.add_argument("--checkpoint", default=None, help="also score this checkpoint (one trip only)")
    ap.add_argument("--out", default=RESULTS, help="writes <out>/<trip>/reward_theory.json")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 seeds, 5 %% grids")
    args = ap.parse_args()
    seeds = args.seeds if args.seeds is not None else (3 if args.quick else 10)
    step = args.step if args.step is not None else (0.05 if args.quick else 0.01)
    if step <= 0:
        ap.error("--step must be above 0")
    if args.checkpoint and not os.path.isfile(args.checkpoint):
        ap.error(f"no checkpoint at {args.checkpoint}")
    ckpt_semantics = None
    if args.checkpoint:
        # load_policy's own warning is printed inside a worker whose output is dropped
        run = checkpoint_run_config(args.checkpoint) or {}
        ckpt_semantics = run.get("target_semantics", "target")
        if run.get("trip") and len(trips) == 1 and run["trip"] != trips[0]:
            ap.error(f"{args.checkpoint} was trained on the {run['trip']} trip, not {trips[0]}")
        if ckpt_semantics != TARGET_SEMANTICS:
            print(f"WARNING: {args.checkpoint} was trained under '{ckpt_semantics}' target semantics; "
                  f"it is scored under '{TARGET_SEMANTICS}' (RL_TARGET_SEMANTICS)", file=sys.stderr)
    trips = ["forward", "return"] if args.trip == "both" else [args.trip]
    if seeds < 2:
        ap.error("--seeds must be at least 2 (paired standard errors)")
    if args.checkpoint and len(trips) > 1:
        ap.error("checkpoints are per trip: give --trip forward or --trip return with --checkpoint")
    with open(PROFILES_FILE) as f:
        profiles = json.load(f)
    cfg = {"seeds": seeds, "sigma": args.sigma, "step": step}

    def grid(lo, hi):
        # never past hi: 0.72 to 1.00 in 0.05 steps ends at 0.97
        return [round(lo + i * step, 4) for i in range(int(np.floor((hi - lo) / step + 1e-9)) + 1)]

    def profile_specs(trip, seed, sigma):
        return [{"kind": "profile", "key": f"profile {p['name']}", "mu": None, "seed": seed,
                 "sigma": sigma, "breaks_frac": p["breaks_frac"], "targets": p["targets"]}
                for p in profiles.get(trip, [])]

    def ckpt_spec(seed):
        return {"kind": "checkpoint", "key": "checkpoint", "mu": None, "seed": seed, "path": args.checkpoint}

    t_start = time.time()
    print(f"reward theory: {', '.join(trips)}; {TARGET_SEMANTICS} semantics; sigma_a {args.sigma:g}; "
          f"{seeds} seeds; grid {_fmt(args.grid[0])}-{_fmt(args.grid[1])} step {step:g}; {args.workers} workers")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        # Phase 1: mean-action trips (constants slowest first, profiles, checkpoint)
        jobs = []
        for trip in trips:
            jobs += [(trip, const_spec(mu)) for mu in grid(*args.grid)]
            jobs += [(trip, s) for s in profile_specs(trip, None, 0.0)]
            jobs += [(trip, ckpt_spec(None))] if args.checkpoint else []
        recs, t1 = run_jobs(pool, jobs, "mean-action")
        # Phase 2: sampled trips, from 0.03 below the cheapest on-time constant
        jobs = []
        for trip in trips:
            ok = [r for r in recs if r["trip"] == trip and r["kind"] == "const" and r["end"] == "on_time"]
            if not ok:
                sys.exit(f"{trip}: no constant target on {_fmt(args.grid[0])}-{_fmt(args.grid[1])} "
                         f"arrives by the {DEADLINE_STEPS[trip]:,} s deadline")
            c_star = min(ok, key=lambda r: r["energy_kwh"])["mu"]
            mu0 = MU_INIT_A[trip]
            means = set(grid(round(c_star - 0.03, 4), 1.0)) | set(EXTRA_MEANS)
            means |= {round(mu0 - 0.02, 4), round(mu0 + 0.02, 4)}
            have = {r["key"] for r in recs if r["trip"] == trip}
            # the mean-action trip of every sampled mean (above 1.00: a = 1)
            jobs += [(trip, const_spec(m)) for m in sorted({min(m, 1.0) for m in means})
                     if const_spec(m)["key"] not in have]
            for seed in range(seeds):
                jobs += [(trip, const_spec(m, seed, args.sigma)) for m in sorted(means)]
                jobs += [(trip, s) for s in profile_specs(trip, seed, args.sigma)]
                jobs += [(trip, ckpt_spec(seed))] if args.checkpoint else []
        recs2, t2 = run_jobs(pool, jobs, "sampled")
    recs += recs2

    for trip in trips:
        mine = sorted((r for r in recs if r["trip"] == trip),
                      key=lambda r: (r["kind"], r["mu"] or 0.0, r["key"], -1 if r["seed"] is None else r["seed"]))
        result = analyze(trip, mine, cfg, profiles)
        result["settings"] = {
            "target_semantics": TARGET_SEMANTICS, "floor_band_mps": FLOOR_BAND_MPS,
            "weights": WEIGHTS, "discount": DISCOUNT, "sigma_a": args.sigma, "seeds": list(range(seeds)),
            "grid": [*args.grid, step], "extra_means": EXTRA_MEANS, "quick": args.quick,
            "checkpoint": args.checkpoint, "checkpoint_target_semantics": ckpt_semantics,
            "profile_definition": profiles["definition"],
            "runtime_s": {"mean_action": round(t1, 1), "sampled": round(t2, 1), "workers": args.workers},
        }
        path = os.path.join(args.out, trip, "reward_theory.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
        print(f"wrote {path}")
    print(f"\n{len(recs)} trips in {time.time() - t_start:.0f} s "
          f"(mean-action {t1:.0f} s, sampled {t2:.0f} s, {args.workers} workers)")


if __name__ == "__main__":
    main()
