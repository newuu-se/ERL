"""
Closed-form reward analysis of constant-target policies — the theoretical
justification for the reward coefficients.

A constant-target policy ignores the reward, so its trajectory x_t, and hence its
episode return under Eq. (reward), is fixed and computable. Writing the return of
constant target n as a function of the pace weight w_P:

    R(n; w_P) = -W_ENERGY * E(n)            (total energy, gamma-discounted)
                - w_P     * Sigma_beta(n)   (behind-schedule fraction, discounted)
                - W_OVERSPEED * OS(n)        (~0, the sim caps speed)
                - W_LATE * late seconds      (discounted)
                - LATE_PENALTY  once, if the train is ever late (discounted)
                + ARRIVAL_BONUS  if the train reaches the terminus
                  (+ ON_TIME_BONUS if it arrives by the deadline)
                - TIMEOUT_PENALTY otherwise

The deadline is the trip's own, DEADLINE_STEPS[trip].

This is LINEAR in w_P: R(n; w_P) = a(n) - w_P * Sigma_beta(n). The reward-optimal
constant target is therefore argmax_n R(n; w_P), and there is a threshold w_P* at
which the schedule-feasible eco target (the slowest target that still arrives by
the deadline) overtakes the cheaper-but-late target below it. Computing w_P* tells us,
before any training, the coefficient range for which the reward's optimum is the
operating point we actually want.

We log each constant target's per-second trajectory through the interactive
simulator and reconstruct the return with the exact env reward constants at the
resolution PPO actually sees: per-second components are summed into
CONTROL_INTERVAL-second decisions and each decision is weighted by gamma**k
(DISCOUNT, read from rl.train so the two cannot drift). A constant-target policy
has no action changes, so the smoothness term is identically zero. Aggregating and
discounting this way matters: PPO sees one discounted return per decision, so an
undiscounted per-second sum would report a w_P* that is not the return it optimises.

Every target from 10 % to 95 % is driven, because with 1 % steps the slowest
on-time target sits between the old 10 % ones. That is 86 trips per direction,
roughly 10-15 minutes each way; targets below about 45 % end as timeouts.

Usage:
    python rl/reward_theory.py            # both trips → results/<trip>/ + charts
    python rl/reward_theory.py --replot   # redraw the charts from results/<trip>/reward_theory.json

Charts: results/<trip>/plots/reward_theory.png (+ .pdf), one per trip:
the constant target the reward prefers at each pace weight, against the targets that
arrive before the deadline, with the current W_PACE marked.
"""

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl.train import DISCOUNT
from rl.train_env import (
    NeTrainSimEnv,
    TRAINS_FILE,
    TRAINS_FILE_RETURN,
    DEADLINE_STEPS,
    CONTROL_INTERVAL,
    W_ENERGY,
    W_OVERSPEED,
    W_PACE,
    W_LATE,
    ARRIVAL_BONUS,
    LATE_PENALTY,
    ON_TIME_BONUS,
    TIMEOUT_PENALTY,
    N_ACTIONS,
    TARGET_FRACTIONS,
    action_label,
)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(_REPO, "results")  # results/<trip>/reward_theory.json, constant_targets.csv
ACTIONS = list(range(1, N_ACTIONS))  # 0 = coast, which never leaves the start


def percent(action: int) -> float:
    """The target of an action in % of the limit (chart axis)."""
    return 100.0 * TARGET_FRACTIONS[action]


def log_constant_action(action: int, trains_file: str) -> dict:
    """Drive one constant-target trip at 1-second resolution; return the per-step
    energy and behind-schedule-fraction sums plus trip summary."""
    env = NeTrainSimEnv(trains_file=trains_file)
    env.reset()
    deadline = env._deadline  # this trip's deadline
    sum_E = float(env._cum_energy_kwh)  # bootstrap step-0 energy
    sum_beta = 0.0
    sum_overspeed = 0.0

    # The same totals again, but bucketed into CONTROL_INTERVAL-second PPO
    # decisions and weighted by gamma**k — this is the return PPO maximises.
    disc_E = disc_beta = disc_overspeed = disc_late = 0.0
    disc = 1.0  # gamma**k for the current decision
    disc_terminal = 1.0  # weight of the arrival/timeout term
    disc_late_once = 0.0  # weight of LATE_PENALTY (0 if never late)
    acc_E = acc_beta = acc_overspeed = acc_late = 0.0
    secs_in_decision = 0

    terminated = truncated = False
    while not (terminated or truncated):
        # Call the 1-second core directly to get per-second resolution (step()
        # would repeat the action CONTROL_INTERVAL times before returning).
        _, terminated, truncated, e_t = env._sim_step(action)
        st = env._last_state
        pos = float(st["position_m"])
        beta_t = env._behind_frac(pos)  # the env's own pace schedule
        os_t = max(0.0, float(st["speed_mps"]) - float(st["link_max_speed_mps"]))
        if env._step_count == deadline + 1:  # the second the train becomes late
            disc_late_once = disc
        sum_E += e_t
        sum_beta += beta_t
        sum_overspeed += os_t
        acc_E += e_t
        acc_beta += beta_t
        acc_overspeed += os_t
        acc_late += env._step_count > deadline
        secs_in_decision += 1
        # A decision ends every CONTROL_INTERVAL seconds, or when the episode
        # ends mid-decision (the terminal step still counts as a decision).
        if secs_in_decision == CONTROL_INTERVAL or terminated or truncated:
            disc_E += disc * acc_E
            disc_beta += disc * acc_beta
            disc_overspeed += disc * acc_overspeed
            disc_late += disc * acc_late
            disc_terminal = disc
            disc *= DISCOUNT
            acc_E = acc_beta = acc_overspeed = acc_late = 0.0
            secs_in_decision = 0
    steps = env._step_count
    env.close()
    return {
        "action": action,
        "target_frac": TARGET_FRACTIONS[action],
        "steps": steps,
        "energy_kwh": round(sum_E, 3),
        "sum_beta": round(sum_beta, 4),
        "sum_overspeed": round(sum_overspeed, 4),
        "disc_energy_kwh": round(disc_E, 3),
        "disc_sum_beta": round(disc_beta, 4),
        "disc_sum_overspeed": round(disc_overspeed, 4),
        "disc_terminal": round(disc_terminal, 6),
        "late_s": max(0, steps - deadline),
        "disc_late_s": round(disc_late, 3),
        "disc_late_once": round(disc_late_once, 6),
        "arrived": bool(env.arrived),  # terminated also ends a timeout
        "on_schedule": bool(env.arrived and steps <= deadline),
    }


def reward_of(rec: dict, w_p: float) -> float:
    """Discounted episode return of a constant-target policy, in the units PPO sees."""
    term = ARRIVAL_BONUS if rec["arrived"] else -TIMEOUT_PENALTY
    if rec["on_schedule"]:
        term += ON_TIME_BONUS
    return (
        -W_ENERGY * rec["disc_energy_kwh"]
        - w_p * rec["disc_sum_beta"]
        - W_OVERSPEED * rec["disc_sum_overspeed"]
        - W_LATE * rec["disc_late_s"]
        - LATE_PENALTY * rec["disc_late_once"]
        + rec["disc_terminal"] * term
    )


def analyze_trip(trip: str):
    trains_file = TRAINS_FILE_RETURN if trip == "return" else TRAINS_FILE
    print(f"\n=== {trip.upper()} TRIP — logging constant-target trajectories ===")
    recs = []
    for a in ACTIONS:
        r = log_constant_action(a, trains_file)
        recs.append(r)
        print(
            f"  {action_label(a):>5}: {r['steps']:>5d} s  {r['energy_kwh']:>7.1f} kWh  "
            f"sum_beta={r['disc_sum_beta']:>7.3f} (disc)  on_schedule={r['on_schedule']}"
        )

    # eco target = slowest ON-SCHEDULE target (lowest energy that still arrives by deadline)
    on_sched = [r for r in recs if r["on_schedule"]]
    if not on_sched:
        sys.exit(
            f"No constant target reaches the {trip} terminus by its deadline "
            f"({DEADLINE_STEPS[trip]:,} s): the schedule is too tight for this route."
        )
    eco = min(on_sched, key=lambda r: r["action"])  # slowest target that is on-schedule
    # the cheaper-but-late target just below it (the basin the policy mode falls into)
    below = [r for r in recs if r["action"] < eco["action"]]
    rival = max(below, key=lambda r: r["action"]) if below else None

    # threshold w_P* where R(eco) overtakes R(rival): linear in w_P
    # R(eco;w) - R(rival;w) = (a_eco - a_rival) - w*(beta_eco - beta_rival) >= 0
    wp_star = None
    if rival is not None:
        a_eco = reward_of(eco, 0.0)
        a_riv = reward_of(rival, 0.0)
        d_beta = (
            eco["disc_sum_beta"] - rival["disc_sum_beta"]
        )  # eco lags less → negative
        if d_beta < 0:
            # > this, eco wins. 0 when eco already wins without any pace penalty
            # (the lateness penalty alone rules the late rival out).
            wp_star = max(0.0, (a_riv - a_eco) / (-d_beta))

    # reward-optimal action as a function of w_P, over a grid
    wp_grid = np.linspace(0, 10, 1001)
    argmax_action = [
        max(recs, key=lambda r: reward_of(r, w))["action"] for w in wp_grid
    ]

    os.makedirs(os.path.join(RESULTS, trip), exist_ok=True)
    with open(
        os.path.join(RESULTS, trip, "constant_targets.csv"), "w", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    result = {
        "trip": trip,
        "eco_action": eco["action"],
        "rival_action": (rival["action"] if rival else None),
        "wp_star": (round(wp_star, 3) if wp_star is not None else None),
        "records": recs,
        "wp_grid": wp_grid.tolist(),
        "argmax_action": argmax_action,
    }
    print(
        f"  eco target = {action_label(eco['action'])} ({eco['energy_kwh']:.1f} kWh, "
        f"{eco['steps']} s);  rival below = {action_label(rival['action']) if rival else None}"
    )
    print(
        f"  --> theoretical threshold  w_P* = {result['wp_star']}  "
        f"(eco target is reward-optimal for w_P >= w_P*)"
    )
    return result


def plot(results: dict):
    """One chart per trip: the constant target the reward prefers at each pace
    weight, against the targets that arrive before the deadline.

    Writes results/<trip>/plots/reward_theory.png (+ .pdf)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, grey, green, ink = "#2a78d6", "#8a8984", "#1baf7a", "#1b1b19"
    trip_names = {"forward": "Forward trip A→B", "return": "Return trip B→A"}

    for trip, res in results.items():
        recs = {r["action"]: r for r in res["records"]}
        wp = np.array(res["wp_grid"])
        best = np.array(res["argmax_action"])
        on_time = sorted(a for a, r in recs.items() if r["on_schedule"])
        eco = res["eco_action"]
        now = int(best[np.argmin(np.abs(wp - W_PACE))])  # what the current weight picks

        # the finding, for the title: the pace-weight range where the eco target wins
        eco_ws = wp[best == eco]
        picks = f"the reward picks the on-time {action_label(eco)} target"
        if not len(eco_ws):
            finding = "the reward never picks an on-time target"
        elif eco_ws.min() == wp.min() and eco_ws.max() == wp.max():
            finding = f"{picks} for every W_PACE"
        elif eco_ws.max() < wp.max():
            finding = f"{picks} for W_PACE {eco_ws.min():.2f} to {eco_ws.max():.2f}"
        else:
            finding = f"{picks} only for W_PACE ≥ {eco_ws.min():.2f}"

        # y axis in % of the limit: 86 targets are too many for one tick each
        fig, ax = plt.subplots(figsize=(7.0, 3.4))
        ax.axhspan(
            percent(min(on_time)) - 0.5,
            percent(max(on_time)) + 0.5,
            color=green,
            alpha=0.12,
            lw=0,
            label=f"targets that arrive before the {DEADLINE_STEPS[trip]:,} s deadline",
        )
        ax.step(wp, [percent(a) for a in best], where="post", color=blue, lw=2)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5)
        ax.axvline(W_PACE, color=grey, ls="--", lw=1.2)
        ax.plot([W_PACE], [percent(now)], "o", color=blue, ms=7, zorder=3)
        status = "on time" if recs[now]["on_schedule"] else "late"
        ax.annotate(
            f"now: W_PACE = {W_PACE:g} → {action_label(now)} ({status})",
            (W_PACE, percent(now)),
            xytext=(8, -30),
            textcoords="offset points",
            fontsize=8.5,
            color=ink,
        )
        lo, hi = percent(min(recs)), percent(max(recs))
        ticks = [p for p in [*range(10, 100, 10), 95] if lo <= p <= hi]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{p}%" for p in ticks])
        ax.set_ylim(lo - 2, hi + 2)
        ax.set_xlim(0, wp.max())
        ax.set_xlabel(
            "pace weight W_PACE (penalty for falling behind the deadline pace)"
        )
        ax.set_ylabel("constant target the\nreward prefers")
        ax.set_title(
            f"{trip_names[trip]}: {finding}",
            loc="left",
            fontsize=10,
            fontweight="bold",
            pad=8,
        )
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#e4e3df", lw=0.6)
        outdir = os.path.join(RESULTS, trip, "plots")
        os.makedirs(outdir, exist_ok=True)
        name = os.path.join(outdir, "reward_theory")
        fig.savefig(name + ".png", dpi=200, bbox_inches="tight")
        fig.savefig(name + ".pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    caches = {t: os.path.join(RESULTS, t, "reward_theory.json") for t in ("forward", "return")}
    if "--replot" in sys.argv and all(os.path.isfile(p) for p in caches.values()):
        results = {}
        for t, p in caches.items():
            with open(p) as f:
                results[t] = json.load(f)  # reuse logged trajectories, just redraw
        plot(results)
        print("replotted from results/<trip>/reward_theory.json")
        return
    results = {t: analyze_trip(t) for t in ["forward", "return"]}
    for t, p in caches.items():
        with open(p, "w") as f:
            json.dump(results[t], f, indent=2)
    plot(results)
    print("\n=== SUMMARY ===")
    for t, r in results.items():
        print(
            f"{t:>8}: eco target {action_label(r['eco_action'])}, "
            f"rival {action_label(r['rival_action']) if r['rival_action'] is not None else None}, "
            f"w_P* = {r['wp_star']}  (current w_P={W_PACE:g})"
        )
    print("\nWrote results/<trip>/reward_theory.json, constant_targets.csv and plots/reward_theory.png")


if __name__ == "__main__":
    main()
