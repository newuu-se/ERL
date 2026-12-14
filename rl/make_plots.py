"""
Plots for the train-energy RL study. Every image holds ONE chart.

Training (the training log: logs/train_run_*.log, logs/train_return_*.log):
  training_reward             test reward per epoch
  training_energy             energy consumed per trip (test trips), per epoch
  training_time               trip time per epoch, against the deadline
  training_arrivals           share of test trips that reached the end

The policy against constant targets (results/<trip>/baselines.json + eval summary):
  energy_vs_time              every constant target as a point, the RL policy on top

One evaluated trip (rl/evaluate.py: results/<trip>/action_profile[_stochastic].csv):
  speed                       train speed and speed limit along the route
  actions                     the target the agent chose along the route (or coast)
  action_share                how much of the trip time coast and each 10-point band
                              of targets (10-20 %, ..., 90-100 % of the limit) were used
  notch                       the notch the simulator chose along the route
  elevation                   route height profile, from the grade
  energy_cumulative           energy consumed along the route
  energy_per_km               energy consumed in each kilometre

Every ERL copy together (results/<trip>/ of this repo and of each ../ERL-* copy):
  ../comparison/comparison_table trip time and energy of the NeTrainSim driver, each
                              copy's RL policy and the best on-time constant target,
                              forward trip only, deterministic (mean / argmax) and
                              sampled actions side by side (TABLE_MODES); PNG, PDF
                              and CSV in the comparison/ folder
                              beside the ERL copies, rewritten on every run of this
                              script

Energy is always energy CONSUMED (what the RL optimises). Regenerated and net
energy are reported by rl/evaluate.py only and are not plotted.

Every chart is saved as PNG and PDF under results/<trip>/plots/, trip = forward or
return. A chart whose input is missing is skipped with the command that makes it.

Usage:
    source .venv/bin/activate
    python rl/make_plots.py
    python rl/make_plots.py --log logs/train_run_20261030_101500.log   # pick a log
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
from rl.train_env import ARRIVAL_MARGIN_S, DEADLINE_STEPS, SCHEDULE_S, TARGET_SEMANTICS

RESULTS = os.path.join(_REPO, "results")  # results/forward/ and results/return/
COPIES_DIR = os.path.dirname(_REPO)  # holds this repo and the other ERL-* copies
COMPARISON_DIR = os.path.join(COPIES_DIR, "comparison")  # the cross-copy comparison table

TRIP_NAMES = {"forward": "forward trip A→B", "return": "return trip B→A"}

# One main colour for the policy, grey for context, red only for the deadline.
BLUE = "#2a78d6"
GREY = "#8a8984"
RED = "#d1453b"
INK = "#1b1b19"
MUTED = "#5f5e5a"  # secondary text in the comparison table
FIGSIZE = (7.0, 3.2)
# Charts with every ERL copy: one colour per action space (the number of discrete
# actions, or "continuous"), the same in every chart; others get the next free one.
RUN_COLORS = {7: "#2a78d6", 19: "#eb6834", 87: "#1baf7a", "continuous": "#6250d6"}
SPARE_COLORS = ["#eda100", "#e87ba4"]

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        # Arial first: the macOS Helvetica lacks the → used in the trip names
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e4e3df",
        "grid.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.6,
    }
)

thousands = FuncFormatter(lambda v, _pos: f"{v:,.0f}")


def save(fig, name: str, trip: str) -> str:
    """Write results/<trip>/plots/<name>.png and .pdf."""
    outdir = plots_dir(trip)
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, f"{name}.png")
    fig.savefig(png)
    fig.savefig(os.path.join(outdir, f"{name}.pdf"))
    plt.close(fig)
    return png


def new_chart(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_title(title, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def hours_minutes(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min"


def hr_min(seconds: float) -> str:
    """Trip time for axes and legends: '3hr', '2hr 30mins', '2hr 1min'."""
    h, m = divmod(round(seconds / 60), 60)
    if m == 0:
        return f"{h}hr"
    return f"{h}hr {m}min{'' if m == 1 else 's'}"


def results_dir(trip: str) -> str:
    """Everything of one trip: data files here, charts in plots/."""
    return os.path.join(RESULTS, trip)


def plots_dir(trip: str) -> str:
    return os.path.join(results_dir(trip), "plots")


def erl_copies() -> list:
    """This repo and every other ERL copy next to it (../ERL-*), plus the ERL-*
    copies in each folder listed in ERL_COPIES_DIRS (os.pathsep-separated, e.g.
    the discrete-actions/ folder). Read only: nothing is written into those."""
    folders = [COPIES_DIR]
    folders += [d for d in os.environ.get("ERL_COPIES_DIRS", "").split(os.pathsep) if d]
    repos = {os.path.realpath(_REPO)}
    for folder in folders:
        repos |= {os.path.realpath(p) for p in glob.glob(os.path.join(folder, "ERL-*"))}
    return sorted(repos)


def assign_colors(runs: list) -> None:
    """Give each run (a dict with n_actions, None for the continuous copy, and
    action_space) the colour of its action space."""
    spare = iter(SPARE_COLORS)
    for r in runs:
        key = r.get("n_actions") or r.get("action_space")
        r["color"] = RUN_COLORS.get(key) or next(spare, GREY)


def target_text(frac: float) -> str:
    """A target given as a fraction of the limit, for labels: 'coast', '70%', '72.5%'."""
    return "coast" if frac == 0 else f"{round(100 * frac, 1):g}%"


def target_seconds(action: np.ndarray, coast: np.ndarray) -> np.ndarray:
    """Seconds coasting, then per 10-point band of the target a: [10, 20) %, ...,
    [80, 90) %, [90, 100] % of the limit (10 numbers, as rl/evaluate.py counts;
    targets below 10 % coast)."""
    band = np.clip(np.round(100 * action[~coast], 2) // 10, 1, 9).astype(int) - 1
    return np.concatenate([[coast.sum()], np.bincount(band, minlength=9)])


# ── data loaders ─────────────────────────────────────────────────────────────


def baseline_frac(r: dict) -> float:
    """The constant target of a baselines.json record, as a fraction of the limit:
    target_frac (rl/run_baselines.py; also in the discrete copies' records), else
    percent / 100, else the action a itself if it is a fraction (a float in [0, 1]).
    An integer action is a discrete index, not a fraction, so it raises."""
    if r.get("target_frac") is not None:
        return float(r["target_frac"])
    if r.get("percent") is not None:
        return float(r["percent"]) / 100
    a = r.get("action")
    if isinstance(a, float) and 0.0 <= a <= 1.0:
        return a
    raise ValueError(f"baseline record has no target fraction: {r}")


def semantics_of(payload: dict) -> str:
    """The target semantics a results file was measured under (rl/train_env.py
    TARGET_SEMANTICS). Files written before 2026-11-28 have none: "target"."""
    return payload.get("target_semantics", "target")


def semantics_label(summary: dict) -> str:
    """', floor' (and ', trained target' when the policy learned under other
    semantics than the trip ran under, rl/evaluate.py), '' for plain target."""
    sem = semantics_of(summary)
    trained = summary.get("trained_target_semantics", sem)
    return (f", {sem}" if sem != "target" else "") + (
        f", trained {trained}" if trained != sem else ""
    )


def load_baselines(trip: str):
    """Constant-target trips measured by rl/run_baselines.py (arrived ones only).
    None if missing, or if measured under another target semantics than this copy
    runs now: a floor-trained policy against the target frontier would look 36 kWh
    (forward) and 183 kWh (return) better than it is."""
    path = os.path.join(results_dir(trip), "baselines.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        payload = json.load(f)
    if semantics_of(payload) != TARGET_SEMANTICS:
        print(
            f"    {os.path.relpath(path, _REPO)} was measured under "
            f"'{semantics_of(payload)}' target semantics, this copy runs "
            f"'{TARGET_SEMANTICS}': not used"
        )
        return None
    records = [r for r in payload["records"] if r.get("arrived", True)]
    return sorted(records, key=baseline_frac) or None


def best_on_time_baseline(trip, baselines):
    """The lowest-energy constant target that arrives before the trip's deadline."""
    on_time = [r for r in baselines or [] if r["steps"] <= DEADLINE_STEPS[trip]]
    return min(on_time, key=lambda r: r["energy_kwh"]) if on_time else None


def load_profile(trip: str):
    """Per-second profile from rl/evaluate.py: the sampled run if present, else the mean.

    Returns (columns, summary, actions_label) or None. columns["action"] is the
    target a (fraction of the limit), columns["coast"] True where it coasted."""
    # the run is named after its action space
    for suffix, label in (
        ("_stochastic", "continuous"),
        ("", "continuous, mean"),
    ):
        path = os.path.join(results_dir(trip), f"action_profile{suffix}.csv")
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if not rows or "speed_limit_mps" not in rows[0]:
            print(
                f"    {os.path.relpath(path, _REPO)} is from an older evaluate.py; re-run it"
            )
            return None
        cols = {
            key: np.array([float(r[key]) for r in rows])
            for key in rows[0]
            if key != "target"
        }
        # coasted: coast chosen, or (newer files) the floor rule turned a target
        # into coast (the "coasting" column, rl/evaluate.py)
        cols["coast"] = np.array(
            [r["target"] == "coast" or r.get("coasting") == "1" for r in rows]
        )
        cols["km"] = cols["position_m"] / 1000.0
        summary_path = os.path.join(results_dir(trip), f"eval_summary{suffix}.json")
        summary = None
        if os.path.isfile(summary_path):
            with open(summary_path) as f:
                summary = json.load(f)
        return cols, summary, label
    return None


def find_log(trip: str, given: str | None):
    if given:
        return given if os.path.isfile(given) else None
    pattern = "train_return_*.log" if trip == "return" else "train_run_*.log"
    logs = sorted(glob.glob(os.path.join(_REPO, "logs", pattern)), key=os.path.getmtime)
    return logs[-1] if logs else None


EPOCH_RE = re.compile(
    r"Epoch #(\d+):.*?test_reward:\s*(-?[\d.]+).*?best_reward:\s*(-?[\d.]+)"
)
EPISODE_RE = re.compile(
    r"\[(✓ ARRIVED|✗ TIMEOUT)\]\s+ep=\s*\d+\s+([\d,]+) steps.*?energy=\s*([\d.]+) kWh"
)
HEADER_RE = re.compile(r"^\s*Epoch\s+(\d+)/\d+")  # train.py, at each training collect
# train.py's run header since 2026-11-28; older logs have none: "target" semantics
SEMANTICS_RE = re.compile(r"^\s*Target\s*:\s*(floor|target)\b")
TEST_MARK = "[test]"  # train.py, right before the test trips of an epoch


def load_training(trip: str, log_path: str | None):
    """Per-epoch numbers from a training log.

    train.py prints "Epoch N/M" while it trains and "[test]" before the test trips;
    trips printed after "[test]" are the test trips of that epoch (epoch 0 = the
    test before any training). Test trips use the current policy, so their
    per-epoch average is a clean learning curve."""
    path = find_log(trip, log_path)
    if path is None:
        return None
    rewards = {}  # epoch -> (test reward, best reward)
    tests = {}  # epoch -> list of (arrived, steps, energy)
    epoch, testing, semantics = 0, False, "target"
    with open(path, errors="replace") as f:
        for line in f:
            if m := SEMANTICS_RE.search(line):
                semantics = m.group(1)
            elif m := HEADER_RE.search(line):
                epoch, testing = int(m.group(1)), False
            elif TEST_MARK in line:
                testing = True
            elif m := EPOCH_RE.search(line):
                rewards[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
            elif testing and (m := EPISODE_RE.search(line)):
                arrived = m.group(1).endswith("ARRIVED")
                tests.setdefault(epoch, []).append(
                    (arrived, float(m.group(2).replace(",", "")), float(m.group(3)))
                )
    if not rewards and not tests:
        return None

    epochs = sorted(tests)
    energy = []
    for e in epochs:  # energy of arrived trips only: a timed-out trip is partial
        arrived_energy = [en for ok, _s, en in tests[e] if ok]
        energy.append(np.mean(arrived_energy) if arrived_energy else np.nan)
    return {
        "log": os.path.relpath(path, _REPO),
        "target_semantics": semantics,
        "reward_epoch": np.array(sorted(rewards)),
        "test_reward": np.array([rewards[e][0] for e in sorted(rewards)]),
        "best_reward": np.array([rewards[e][1] for e in sorted(rewards)]),
        "epoch": np.array(epochs),
        "energy": np.array(energy),
        "time": np.array([np.mean([s for _ok, s, _en in tests[e]]) for e in epochs]),
        "arrived_pct": np.array(
            [100.0 * np.mean([ok for ok, _s, _en in tests[e]]) for e in epochs]
        ),
    }


# ── training ─────────────────────────────────────────────────────────────────


def fig_training_reward(trip, train):
    if train is None or not len(train["reward_epoch"]):
        return None
    fig, ax = new_chart(
        f"Test reward per epoch, {TRIP_NAMES[trip]}", "epoch", "episode reward"
    )
    ax.plot(
        train["reward_epoch"],
        train["best_reward"],
        color=GREY,
        ls="--",
        label="best so far",
    )
    ax.plot(
        train["reward_epoch"],
        train["test_reward"],
        color=BLUE,
        marker="o",
        ms=3,
        label="test reward",
    )
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="lower right")
    return save(fig, "training_reward", trip)


def fig_training_energy(trip, train, baselines):
    if train is None or not len(train["epoch"]):
        return None
    fig, ax = new_chart(
        f"Energy consumed per trip, {TRIP_NAMES[trip]} (test trips)",
        "epoch",
        "energy (kWh)",
    )
    ax.plot(
        train["epoch"], train["energy"], color=BLUE, marker="o", ms=3, label="RL policy"
    )
    # the frontier only when the log trained under the baselines' semantics
    # (load_baselines keeps only this copy's current TARGET_SEMANTICS)
    best = best_on_time_baseline(trip, baselines)
    if best and train.get("target_semantics", "target") != TARGET_SEMANTICS:
        print(
            f"    {train['log']} trained under '{train['target_semantics']}' target "
            f"semantics: the '{TARGET_SEMANTICS}' constant-target line is left out"
        )
        best = None
    if best:
        ax.axhline(
            best["energy_kwh"],
            color=GREY,
            ls="--",
            label=f"best on-time constant target: {target_text(baseline_frac(best))} "
            f"({best['energy_kwh']:,.0f} kWh)",
        )
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)  # below the chart
    return save(fig, "training_energy", trip)


def fig_training_time(trip, train):
    if train is None or not len(train["epoch"]):
        return None
    fig, ax = new_chart(
        f"Trip time per epoch, {TRIP_NAMES[trip]} (test trips)",
        "epoch",
        "trip time (s)",
    )
    ax.plot(
        train["epoch"], train["time"], color=BLUE, marker="o", ms=3, label="RL policy"
    )
    ax.axhline(
        DEADLINE_STEPS[trip],
        color=RED,
        ls="--",
        lw=1.2,
        label=f"deadline {DEADLINE_STEPS[trip]:,} s",
    )
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)  # below the chart
    return save(fig, "training_time", trip)


def fig_training_arrivals(trip, train):
    if train is None or not len(train["epoch"]):
        return None
    fig, ax = new_chart(
        f"Test trips that reached the end, {TRIP_NAMES[trip]}", "epoch", "arrived (%)"
    )
    ax.plot(train["epoch"], train["arrived_pct"], color=BLUE, marker="o", ms=3)
    ax.set_ylim(0, 105)
    return save(fig, "training_arrivals", trip)


# ── the policy against constant targets ──────────────────────────────────────


def fig_energy_vs_time(trip, baselines, profile):
    if baselines is None:
        return None
    fig, ax = new_chart(
        f"Energy vs trip time, {TRIP_NAMES[trip]}",
        "trip time",
        "energy consumed (kWh)",
    )
    times = [r["steps"] for r in baselines]
    energies = [r["energy_kwh"] for r in baselines]
    ax.plot(times, energies, color=GREY, lw=1, zorder=1)
    ax.scatter(
        times,
        energies,
        s=28,
        color="white",
        edgecolors=GREY,
        linewidths=1.2,
        zorder=2,
        label="constant target: the train holds the labelled % of the speed limit\n"
        "for the whole trip (60% = 60 % of the limit everywhere)",
    )
    best = best_on_time_baseline(trip, baselines)
    for r in baselines:
        # with many targets measured, label only every 10 % and the best on-time one
        if len(baselines) > 12 and round(100 * baseline_frac(r)) % 10 and r is not best:
            continue
        ax.annotate(
            target_text(baseline_frac(r)),
            (r["steps"], r["energy_kwh"]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=GREY,
        )
    ax.axvline(
        DEADLINE_STEPS[trip],
        color=RED,
        ls="--",
        lw=1.2,
        label=f"deadline {hr_min(DEADLINE_STEPS[trip])}: {ARRIVAL_MARGIN_S // 60} min "
        f"before the {hr_min(SCHEDULE_S[trip])} timetable",
    )
    if profile is not None and profile[1] is not None:
        s = profile[1]
        ax.scatter(
            [s["trip_time_s"]],
            [s["energy_consumed_kwh"]],
            s=70,
            color=BLUE,
            zorder=3,
            label=f"RL policy ({profile[2]}): {s['energy_consumed_kwh']:,.0f} kWh, "
            f"{hr_min(s['trip_time_s'])}",
        )
    # trip time as hours and minutes, a tick every 30 min (every hour if wide)
    span = max(times) - min(times)
    ax.xaxis.set_major_locator(MultipleLocator(1800 if span <= 4 * 3600 else 3600))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: hr_min(v)))
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1)  # below the chart
    return save(fig, "energy_vs_time", trip)


# ── one evaluated trip ───────────────────────────────────────────────────────


def fig_speed(trip, profile):
    if profile is None:
        return None
    p, s, label = profile
    title = f"Speed along the {TRIP_NAMES[trip]} ({label})"
    if s:
        title += f", trip time {hours_minutes(s['trip_time_s'])}"
    fig, ax = new_chart(title, "distance from the start (km)", "speed (m/s)")
    ax.step(
        p["km"],
        p["speed_limit_mps"],
        where="post",
        color=GREY,
        lw=1.2,
        label="speed limit",
    )
    ax.plot(p["km"], p["speed_mps"], color=BLUE, lw=1.1, label="train speed")
    ax.set_xlim(0, p["km"][-1])
    ax.set_ylim(0, max(p["speed_limit_mps"].max(), p["speed_mps"].max()) * 1.08)
    ax.legend(loc="upper right", ncol=2)
    return save(fig, "speed", trip)


def fig_actions(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    fig, ax = new_chart(
        f"Target chosen along the {TRIP_NAMES[trip]} ({label})",
        "distance from the start (km)",
        "target (% of the speed limit)",
    )
    # the target a in % of the limit; coast is a = 0, drawn at 0
    ax.step(p["km"], 100 * p["action"], where="post", color=BLUE, lw=0.8)
    ax.set_yticks(range(0, 101, 10))
    ax.set_yticklabels(["coast"] + [f"{t}%" for t in range(10, 101, 10)])
    ax.set_ylim(-4, 104)
    ax.set_xlim(0, p["km"][-1])
    return save(fig, "actions", trip)


def fig_action_share(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    # coast, then 10-point bands of the target: [10, 20) %, ..., [90, 100] %
    labels = ["coast"] + [f"{b}-{b + 10} %" for b in range(10, 100, 10)]
    seconds = target_seconds(p["action"], p["coast"])
    share = 100.0 * seconds / seconds.sum()
    fig, ax = new_chart(
        f"Share of trip time per target, {TRIP_NAMES[trip]} ({label})",
        "share of trip time (%)",
        "",
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.barh(labels, share, color=BLUE, height=0.6)
    for y, v in enumerate(share):
        ax.text(v + 0.5, y, f"{v:.0f} %", va="center", fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(share.max() * 1.15, 10))
    return save(fig, "action_share", trip)


def fig_notch(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    fig, ax = new_chart(
        f"Notch chosen by the simulator, {TRIP_NAMES[trip]} ({label})",
        "distance from the start (km)",
        "notch",
    )
    ax.step(p["km"], p["notch"], where="post", color=BLUE, lw=0.8)
    ax.set_yticks(range(9))
    ax.set_ylim(-0.3, 8.3)
    ax.set_xlim(0, p["km"][-1])
    return save(fig, "notch", trip)


def fig_elevation(trip, profile):
    """Height along the trip, from the grade the train saw each second."""
    if profile is None:
        return None
    p, _s, _label = profile
    step_m = np.diff(p["position_m"], prepend=p["position_m"][0])
    height = np.cumsum(step_m * p["grade_perc"] / 100.0)
    fig, ax = new_chart(
        f"Route height profile, {TRIP_NAMES[trip]} (net {height[-1]:+,.0f} m)",
        "distance from the start (km)",
        "height above the start (m)",
    )
    ax.fill_between(p["km"], height, height.min(), color=GREY, alpha=0.25, lw=0)
    ax.plot(p["km"], height, color=INK, lw=1.0)
    ax.set_xlim(0, p["km"][-1])
    return save(fig, "elevation", trip)


def fig_energy_cumulative(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    km, e = p["km"], p["energy_consumed_kwh_cum"]
    fig, ax = new_chart(
        f"Energy consumed: {e[-1]:,.0f} kWh over {km[-1]:.1f} km, {TRIP_NAMES[trip]} ({label})",
        "distance from the start (km)",
        "energy consumed (kWh)",
    )
    ax.plot(
        [0, km[-1]],
        [0, e[-1]],
        color=GREY,
        ls="--",
        lw=1.0,
        label=f"uniform rate ({e[-1] / km[-1]:.1f} kWh/km)",
    )
    ax.plot(km, e, color=BLUE, label="RL policy")
    ax.set_xlim(0, km[-1])
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left")
    return save(fig, "energy_cumulative", trip)


def fig_energy_per_km(trip, profile):
    if profile is None:
        return None
    p, _s, label = profile
    km, e = p["km"], p["energy_consumed_kwh_cum"]
    edges = np.arange(0.0, np.floor(km[-1]) + 1.0)
    per_km = np.diff(np.interp(edges, km, e))
    fig, ax = new_chart(
        f"Energy consumed in each kilometre, {TRIP_NAMES[trip]} ({label})",
        "distance from the start (km)",
        "energy (kWh per km)",
    )
    ax.bar(edges[:-1] + 0.5, per_km, width=0.8, color=BLUE)
    ax.set_xlim(0, km[-1])
    return save(fig, "energy_per_km", trip)


# ── comparison table: every ERL copy, forward trip ──────────────────────────
# Forward only: the return trip is left out of the table on purpose.
TABLE_TRIP = "forward"
# Column groups: each RL policy driven with its mean action and with sampled actions
# (rl/evaluate.py without and with --stochastic): (key, eval file suffix, title).
# The driver and the constant target have no such choice, so both groups show the
# same numbers for them.
TABLE_MODES = (
    ("mean", "", "Deterministic (mean / argmax)"),
    ("sampled", "_stochastic", "Sampled actions"),
)


def h_min(seconds: float) -> str:
    """Trip time for the table: '1 h 35 min', '9 min'."""
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m} min" if h else f"{m} min"


def table_cell(trip: str, time_s, kwh, arrived=True, note=None) -> dict:
    late_s = int(time_s) - DEADLINE_STEPS[trip]
    return {
        "time_s": int(time_s),
        "kwh": float(kwh),
        "arrived": arrived,
        "on_time": arrived and late_s <= 0,
        "late_s": max(late_s, 0),
        "note": note,
    }


def training_time(repo: str, trip: str):
    """(minutes, epochs) of the copy's newest finished training of this trip, as
    rl/train.py prints them at the end of its log; None if there is none."""
    pattern = "train_return_*.log" if trip == "return" else "train_run_*.log"
    logs = sorted(glob.glob(os.path.join(repo, "logs", pattern)), key=os.path.getmtime)
    if not logs:
        return None
    with open(logs[-1], errors="replace") as f:
        txt = f.read().replace("\r", "\n")
    done = re.search(r"Training complete in ([\d.]+) min", txt)
    if not done:
        return None  # still running, or stopped before the end
    # "Epochs run" since early stopping; older logs: the last epoch header
    epochs = re.findall(r"Epochs run\s*:\s*(\d+)", txt) or re.findall(
        r"^\s*Epoch\s+(\d+)/\d+", txt, re.MULTILINE
    )
    return float(done.group(1)), int(epochs[-1]) if epochs else None


def comparison_rows() -> list:
    """One row per run, with a cell per action mode (TABLE_MODES; missing if that
    mode was not evaluated): the NeTrainSim driver, each ERL copy's RL policy and
    the best on-time constant target of all copies, on the forward trip."""
    trip = TABLE_TRIP
    driver = {"run": "NeTrainSim driver", "kind": "driver", "color": INK}
    constant = {"run": "Best on-time constant", "kind": "constant", "color": GREY}
    rl, records, newest, driver_cell = {}, [], 0.0, None
    for repo in erl_copies():
        d = os.path.join(repo, "results", trip)
        run = None
        for mode, suffix, _title in TABLE_MODES:
            path = os.path.join(d, f"eval_summary{suffix}.json")
            if os.path.isfile(path):
                with open(path) as f:
                    s = json.load(f)
                run = f"RL policy ({s['policy']}{semantics_label(s)})"
                row = rl.setdefault(
                    run,
                    {
                        "run": run,
                        "kind": "rl",
                        "n_actions": s.get("n_actions"),  # None: continuous
                        "action_space": s.get("action_space"),
                    },
                )
                row[mode] = table_cell(
                    trip,
                    s["trip_time_s"],
                    s["energy_consumed_kwh"],
                    s.get("arrived", True),
                )
                # what the copy calls it: "mean" (continuous), "argmax" (discrete)
                row[mode]["actions"] = s.get("actions", mode)
        if run:
            rl[run]["training"] = training_time(repo, trip)
        # the driver is the same in every copy: the newest compare_driver.py run
        path = os.path.join(d, "compare_driver.json")
        if os.path.isfile(path) and os.path.getmtime(path) > newest:
            with open(path) as f:
                c = json.load(f)
            t = c["runs"].get("NeTrainSim driver")
            if t:
                newest = os.path.getmtime(path)
                driver_cell = table_cell(
                    trip, t["trip_time_s"], t["energy_consumed_kwh"]
                )
                # the driver may run on its own route files (e.g. oct-2026)
                route = c.get("driver_route")
                driver["run"] = "NeTrainSim driver" + (f" ({route})" if route else "")
        path = os.path.join(d, "baselines.json")
        if os.path.isfile(path):
            with open(path) as f:
                payload = json.load(f)
            # copies can differ in target semantics: the note names it
            records += [
                dict(r, target_semantics=semantics_of(payload))
                for r in payload["records"]
                if r.get("arrived", True)
            ]
    best = best_on_time_baseline(trip, records)
    for mode, _suffix, _title in TABLE_MODES:
        if driver_cell:
            driver[mode] = driver_cell
        if best:
            constant[mode] = table_cell(
                trip,
                best["steps"],
                best["energy_kwh"],
                note=f"target {round(100 * baseline_frac(best), 1):g} %"
                + (
                    f", {best['target_semantics']}"
                    if best["target_semantics"] != "target"
                    else ""
                ),
            )
    runs = sorted(
        rl.values(), key=lambda r: (r["n_actions"] is None, r["n_actions"] or 0)
    )
    assign_colors(runs)
    return [driver, *runs, constant]


def fig_comparison_table(rows: list):
    """The table as one figure, laid out in inches from the top left."""
    row_h, top = 0.5, 1.1
    width, height = 6.1 + 2.2 * (len(TABLE_MODES) - 1), top + row_h * len(rows) + 0.91
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def text(x, y, s, ha="right", size=11, color=INK, bold=False):
        ax.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    # right edges of the training column and of the trip time and kWh columns of
    # each action mode
    train_x = 3.85
    cols = {
        mode: (5.2 + 2.2 * k, 6.0 + 2.2 * k)
        for k, (mode, _suffix, _title) in enumerate(TABLE_MODES)
    }
    titles = {mode: title for mode, _suffix, title in TABLE_MODES}
    # bold: per column group, the on-time RL run with the least energy, when it
    # beats the driver
    bold = {}
    for mode in cols:
        on_time = [
            r for r in rows if r["kind"] == "rl" and r.get(mode, {}).get("on_time")
        ]
        if on_time:
            best = min(on_time, key=lambda r: r[mode]["kwh"])
            drv = rows[0].get(mode)
            if drv is None or best[mode]["kwh"] < drv["kwh"]:
                bold[mode] = best

    text(0.1, 0.85, "Run", ha="left", size=10, color=MUTED, bold=True)
    text(train_x, 0.85, "Training", size=10, color=MUTED, bold=True)
    for mode, (t_x, e_x) in cols.items():
        mid = (t_x - 1.0 + e_x) / 2
        text(mid, 0.22, titles[mode], ha="center", size=12.5, bold=True)
        text(
            mid,
            0.48,
            f"{TABLE_TRIP} trip, deadline {h_min(DEADLINE_STEPS[TABLE_TRIP])}",
            ha="center",
            size=9.5,
            color=MUTED,
        )
        text(t_x, 0.85, "Trip time", size=10, color=MUTED, bold=True)
        text(e_x, 0.85, "kWh", size=10, color=MUTED, bold=True)
    ax.hlines(top, 0.05, width - 0.05, color="#cfcfca", lw=0.9)

    for i, row in enumerate(rows):
        y = top + row_h * (i + 0.5)
        ax.plot(0.17, y, "o", ms=6, color=row["color"])
        text(0.32, y, row["run"], ha="left")
        trained = row.get("training")
        if trained:
            minutes, epochs = trained
            text(train_x, y - 0.09, f"{minutes:.0f} min")
            if epochs:
                text(train_x, y + 0.13, f"{epochs} epochs", size=9, color=MUTED)
        else:
            text(train_x, y, "–", color=MUTED)
        for mode, (t_x, e_x) in cols.items():
            cell = row.get(mode)
            if cell is None:
                text(t_x, y, "–", color=MUTED)
                text(e_x, y, "–", color=MUTED)
                continue
            color, note = INK, cell["note"]
            if not cell["arrived"]:
                color, note = RED, "did not arrive"
            elif not cell["on_time"]:
                late = cell["late_s"]
                color = RED
                note = f"{late} s late" if late < 60 else f"{h_min(late)} late"
            y_main = y - 0.09 if note else y
            text(t_x, y_main, h_min(cell["time_s"]), color=color)
            if note:
                text(t_x, y + 0.13, note, size=9, color=RED if color == RED else MUTED)
            text(e_x, y_main, f"{cell['kwh']:,.0f}", bold=bold.get(mode) is row)
        ax.hlines(top + row_h * (i + 1), 0.05, width - 0.05, color="#e4e3df", lw=0.6)

    notes = [
        (
            "RL policies: best checkpoint of each ERL copy, driven deterministically "
            "(mean or argmax) and with sampled actions. kWh: energy consumed."
        ),
        (
            f"Deadline: timetable minus {ARRIVAL_MARGIN_S // 60} min. Bold: least "
            "energy among on-time RL runs in a column, when below the NeTrainSim driver."
        ),
        (
            "Training: wall-clock minutes and epochs of each copy's newest forward "
            "training (its rl/train.py log)."
        ),
        (
            f"Updated {time.strftime('%Y-%m-%d %H:%M')} by rl/make_plots.py "
            f"({os.path.basename(_REPO)})."
        ),
    ]
    y = top + row_h * len(rows) + 0.25
    for k, line in enumerate(notes):
        text(0.1, y + 0.16 * k, line, ha="left", size=8, color=MUTED)
    return fig


def write_comparison_table():
    """Write comparison_table.png, .pdf and .csv into ../comparison/; return the
    PNG path, or None if no copy has an evaluated run yet."""
    rows = comparison_rows()
    if not any(r.get(mode) for r in rows[1:-1] for mode, *_ in TABLE_MODES):
        return None
    os.makedirs(COMPARISON_DIR, exist_ok=True)
    base = os.path.join(COMPARISON_DIR, "comparison_table")
    fig = fig_comparison_table(rows)
    fig.savefig(base + ".png")
    fig.savefig(base + ".pdf")
    plt.close(fig)
    with open(base + ".csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "trip",
                "actions",
                "run",
                "trip_time_s",
                "trip_time",
                "deadline_s",
                "arrived",
                "on_time",
                "late_s",
                "energy_consumed_kwh",
                "note",
                "training_min",
                "training_epochs",
            ]
        )
        for row in rows:
            # the driver and the constant target are the same in every mode
            modes = [m for m, *_ in TABLE_MODES] if row["kind"] == "rl" else ["-"]
            trained = row.get("training") or ("", "")
            for mode in modes:
                c = row.get(TABLE_MODES[0][0] if mode == "-" else mode)
                if c:
                    out.writerow(
                        [
                            TABLE_TRIP,
                            c.get("actions", mode) if row["kind"] == "rl" else mode,
                            row["run"],
                            c["time_s"],
                            h_min(c["time_s"]),
                            DEADLINE_STEPS[TABLE_TRIP],
                            c["arrived"],
                            c["on_time"],
                            c["late_s"],
                            round(c["kwh"], 2),
                            c["note"] or "",
                            *trained,
                        ]
                    )
    return base + ".png"


# ── main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log",
        default=None,
        help="forward training log (default: newest logs/train_run_*.log)",
    )
    parser.add_argument(
        "--return-log",
        default=None,
        help="return training log (default: newest logs/train_return_*.log)",
    )
    args = parser.parse_args()

    print("writing charts to results/<trip>/plots/\n")
    made = total = 0
    for trip in ("forward", "return"):
        flag = " --return-trip" if trip == "return" else ""
        train_cmd = (
            "python rl/train_return.py 2>&1 | tee logs/train_return_<time>.log"
            if trip == "return"
            else "python rl/train.py 2>&1 | tee logs/train_run_<time>.log"
        )
        eval_cmd = f"python rl/evaluate.py --stochastic{flag}"
        train = load_training(trip, args.return_log if trip == "return" else args.log)
        baselines = load_baselines(trip)
        profile = load_profile(trip)
        if profile and profile[1] and semantics_of(profile[1]) != TARGET_SEMANTICS:
            print(
                f"    the evaluated trip ran under '{semantics_of(profile[1])}' target "
                f"semantics, this copy runs '{TARGET_SEMANTICS}': no constant-target "
                f"frontier drawn; re-run {eval_cmd}"
            )
            baselines = None  # never one semantics' RL point on the other's frontier
        # (chart name, function, its inputs, the command that makes the inputs)
        charts = [
            ("training_reward", fig_training_reward, (train,), train_cmd),
            ("training_energy", fig_training_energy, (train, baselines), train_cmd),
            ("training_time", fig_training_time, (train,), train_cmd),
            ("training_arrivals", fig_training_arrivals, (train,), train_cmd),
            (
                "energy_vs_time",
                fig_energy_vs_time,
                (baselines, profile),
                f"python rl/run_baselines.py{flag}",
            ),
            ("speed", fig_speed, (profile,), eval_cmd),
            ("actions", fig_actions, (profile,), eval_cmd),
            ("action_share", fig_action_share, (profile,), eval_cmd),
            ("notch", fig_notch, (profile,), eval_cmd),
            ("elevation", fig_elevation, (profile,), eval_cmd),
            ("energy_cumulative", fig_energy_cumulative, (profile,), eval_cmd),
            ("energy_per_km", fig_energy_per_km, (profile,), eval_cmd),
        ]
        print(f"{TRIP_NAMES[trip]}" + (f"  (log: {train['log']})" if train else ""))
        for name, make, inputs, howto in charts:
            total += 1
            out = make(trip, *inputs)
            if out:
                made += 1
                print(f"  ✓ {trip}/plots/{name}.png (+ .pdf)")
            else:
                print(f"  – {trip}/plots/{name}: no data, run: {howto}")
        print()
    print(f"{made}/{total} charts written.")

    table = write_comparison_table()
    if table:
        print(
            f"comparison table of every ERL copy: {os.path.relpath(table, _REPO)} "
            "(+ .pdf, .csv)"
        )
    else:
        print(
            "comparison table: no ERL copy has an evaluated run yet, run: "
            "python rl/evaluate.py --stochastic"
        )


if __name__ == "__main__":
    main()
