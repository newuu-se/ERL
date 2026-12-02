"""
Compare NeTrainSim's own driver with the trained RL policies on one trip.

NeTrainSim's normal mode (no -I) drives the train by itself: full power up to the
speed limit, hold it, brake for the next lower limit or the stop. This script runs
that mode once and puts its trip next to the RL policy of this repo and of every
other ERL copy found next to it (../ERL-*; in continuous-action/ this copy is the
only one), each read from that copy's results/<trip>/ (rl/evaluate.py).

Driver route: on the FORWARD trip the driver runs on its own route files,
DRIVER_NODE_FILE, DRIVER_LINK_FILE and DRIVER_TRAIN_FILE in .env (the oct-2026
recording); unset, it uses the RL route. The return trip always uses the RL route.
The RL never uses these files, so on the forward trip the driver's grades, speed
limits and route length can differ from the RL runs'.

Real-life speed: the recorded speed of the real train on the forward trip, read from
REAL_SPEED_LINK_FILE (.env; its speed column), drawn against that file's own
distances as they are. It is a forward-direction recording, so the return chart
leaves it out. Reference only: never used by the simulator or the training.

Energy: the trajectory gives the NET energy of each second. Seconds with positive
energy are consumption and negative ones are regeneration, the same split that
NeTrainSim's summary file reports. The comparison uses energy CONSUMED, like the RL.

Inputs:  the simulator and the driver's route files from .env
         results/<trip>/action_profile[_stochastic].csv + eval_summary of each ERL copy
Outputs: $NETRAINSIM_OUTPUT_DIR/driver_<trip>_trajectory.csv and _summary.txt
         results/<trip>/plots/compare_speed.png    speed (km/h) vs distance (km)
         results/<trip>/plots/compare_energy.png   energy consumed (kWh) vs time (h)
         results/<trip>/compare_driver.json        trip totals of every run

Usage:
    source .venv/bin/activate
    python rl/compare_driver.py                 # forward trip, sampled RL actions
    python rl/compare_driver.py --mean          # the RL policy's mean actions
    python rl/compare_driver.py --return-trip
"""

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
from rl.make_plots import (
    GREY,
    INK,
    RED,
    TRIP_NAMES,
    assign_colors,
    erl_copies,
    hr_min,
    new_chart,
    results_dir,
    save,
    semantics_label,
    thousands,
)
from rl.train_env import (
    DEADLINE_STEPS,
    LINKS_FILE,
    NODES_FILE,
    SIMULATOR_BIN,
    SIMULATOR_OUTPUT_DIR,
    TRAINS_FILE,
    TRAINS_FILE_RETURN,
)
from rl.utils import read_links_file

REAL_SPEED_LINK_FILE = os.environ.get("REAL_SPEED_LINK_FILE", "")
# The driver's route files per trip (see the module docstring): its own on the
# forward trip, the RL route on the return trip and for any file left unset.
DRIVER_FILES = {
    "forward": {
        "nodes": os.environ.get("DRIVER_NODE_FILE") or NODES_FILE,
        "links": os.environ.get("DRIVER_LINK_FILE") or LINKS_FILE,
        "trains": os.environ.get("DRIVER_TRAIN_FILE") or TRAINS_FILE,
    },
    "return": {"nodes": NODES_FILE, "links": LINKS_FILE, "trains": TRAINS_FILE_RETURN},
}


def driver_route(trip: str):
    """The folder name of the driver's links file on this trip, or None when the
    driver runs on the RL route."""
    links = DRIVER_FILES[trip]["links"]
    if os.path.realpath(links) == os.path.realpath(LINKS_FILE):
        return None
    return os.path.basename(os.path.dirname(links))


def driver_label(trip: str) -> str:
    route = driver_route(trip)
    return "NeTrainSim driver" + (f" ({route})" if route else "")


def run_driver(trip: str) -> str:
    """Run NeTrainSim's normal mode once; return the trajectory file path."""
    outdir = SIMULATOR_OUTPUT_DIR or os.path.join(results_dir(trip), "netrainsim")
    os.makedirs(outdir, exist_ok=True)
    trajectory = f"driver_{trip}_trajectory.csv"
    files = DRIVER_FILES[trip]
    subprocess.run(
        [
            SIMULATOR_BIN,
            "-n",
            files["nodes"],
            "-l",
            files["links"],
            "-t",
            files["trains"],
            "-o",
            outdir,
            "-s",
            f"driver_{trip}_summary.txt",
            "-e",
            "true",
            "-i",
            trajectory,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return os.path.join(outdir, trajectory)


def load_driver(path: str) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    energy = np.array([float(r["EnergyConsumption_KWH"]) for r in rows])
    return {
        "time_s": np.array([float(r["TStep_s"]) + 1 for r in rows]),
        "km": np.array([float(r["TravelledDistance_m"]) for r in rows]) / 1000.0,
        "speed": np.array([float(r["Speed_mps"]) for r in rows]),
        "consumed": np.cumsum(np.clip(energy, 0, None)),
        "regenerated": -np.clip(energy, None, 0).sum(),
    }


def load_run(repo: str, trip: str, mean: bool):
    """One ERL copy's evaluated trip, or None if it has none for this trip."""
    suffix = "" if mean else "_stochastic"
    d = os.path.join(repo, "results", trip)
    profile = os.path.join(d, f"action_profile{suffix}.csv")
    summary = os.path.join(d, f"eval_summary{suffix}.json")
    if not (os.path.isfile(profile) and os.path.isfile(summary)):
        return None
    with open(summary) as f:
        s = json.load(f)
    with open(profile) as f:
        rows = list(csv.DictReader(f))
    return {
        "n_actions": s.get("n_actions"),  # None: continuous
        "action_space": s.get("action_space"),
        "label": f"RL policy ({s.get('policy', os.path.basename(repo))}"
        # the target semantics when not the simulator's own (rl/train_env.py)
        + semantics_label(s)
        + (f", {s.get('actions', 'mean')})" if mean else ")"),
        "time_s": np.array([float(r["time_s"]) for r in rows]),
        "km": np.array([float(r["position_m"]) for r in rows]) / 1000.0,
        "speed": np.array([float(r["speed_mps"]) for r in rows]),
        "consumed": np.array([float(r["energy_consumed_kwh_cum"]) for r in rows]),
        "regenerated": float(rows[-1]["energy_regenerated_kwh_cum"]),
        "arrived": bool(s.get("arrived", True)),
    }


def load_runs(trip: str, mean: bool) -> list:
    """This repo's run plus every other ERL copy next to it, fewest actions first,
    continuous last."""
    runs = [r for r in (load_run(p, trip, mean) for p in erl_copies()) if r]
    runs.sort(key=lambda r: (r["n_actions"] is None, r["n_actions"] or 0))
    assign_colors(runs)
    return runs


def real_life_speed(trip: str):
    """Recorded speed (km/h) per link as a step profile, forward trip only, at the
    file's own distances (no alignment to the simulated route)."""
    if trip != "forward" or not os.path.isfile(REAL_SPEED_LINK_FILE):
        return None
    links = read_links_file(REAL_SPEED_LINK_FILE)
    km = np.concatenate([[0.0], np.cumsum([lk["length_m"] for lk in links])]) / 1000.0
    kmh = np.array([lk["speed_limit_mps"] * 3.6 for lk in links])
    return km, np.append(kmh, kmh[-1])


def totals(d: dict, deadline: int) -> dict:
    trip_time = int(d["time_s"][-1])
    consumed = float(d["consumed"][-1])
    return {
        "trip_time_s": trip_time,
        "on_time": bool(d.get("arrived", True)) and trip_time <= deadline,
        "energy_consumed_kwh": round(consumed, 2),
        "energy_regenerated_kwh": round(float(d["regenerated"]), 2),  # reported only
        "energy_net_kwh": round(consumed - float(d["regenerated"]), 2),  # reported only
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--return-trip", action="store_true")
    parser.add_argument(
        "--mean",
        "--argmax",  # the discrete copies' name for the deterministic run
        dest="mean",
        action="store_true",
        help="use the RL runs with the policy's mean action instead of sampled",
    )
    args = parser.parse_args()
    trip = "return" if args.return_trip else "forward"
    deadline = DEADLINE_STEPS[trip]

    runs = load_runs(trip, args.mean)
    if not runs:
        flags = ("" if args.mean else " --stochastic") + (
            " --return-trip" if args.return_trip else ""
        )
        sys.exit(f"No RL profile for this trip; run: python rl/evaluate.py{flags}")
    driver = load_driver(run_driver(trip))

    table = {"NeTrainSim driver": totals(driver, deadline)}
    for r in runs:
        table[r["label"]] = totals(r, deadline)
    os.makedirs(results_dir(trip), exist_ok=True)
    with open(os.path.join(results_dir(trip), "compare_driver.json"), "w") as f:
        json.dump(
            {
                "trip": trip,
                "deadline_s": deadline,
                # the driver's route when it is not the RL's (None: the same route)
                "driver_route": driver_route(trip),
                "driver_links_file": DRIVER_FILES[trip]["links"],
                "runs": table,
            },
            f,
            indent=2,
        )
        f.write("\n")

    print(f"{TRIP_NAMES[trip]}, deadline {deadline:,} s")
    print(f"NeTrainSim driver route: {DRIVER_FILES[trip]['links']}")
    print(f"{'':<34}{'trip time':>12}{'consumed':>14}{'regen*':>9}{'net*':>9}")
    for name, t in table.items():
        print(
            f"{name:<34}{t['trip_time_s']:>10,} s{t['energy_consumed_kwh']:>10,.1f} kWh"
            f"{t['energy_regenerated_kwh']:>9.1f}{t['energy_net_kwh']:>9.1f}"
        )
    print("* reported only, not used by the RL")

    # chart 1: speed (km/h) along the trip, every run on one chart, no title
    kmh = 3.6
    fig, ax = new_chart("", "distance from departure (km)", "speed (km/h)")
    real = real_life_speed(trip)
    if real is not None:
        ax.step(
            *real, where="post", color=GREY, lw=1.0, alpha=0.8, label="Real-life speed"
        )
    ax.plot(
        driver["km"],
        driver["speed"] * kmh,
        color=INK,
        lw=1.0,
        ls=(0, (4, 2)),
        label=driver_label(trip),
    )
    for r in runs:
        ax.plot(r["km"], r["speed"] * kmh, color=r["color"], lw=0.9, label=r["label"])
    ends = [driver["km"][-1]] + [r["km"][-1] for r in runs]
    if real is not None:
        ends.append(real[0][-1])  # the recording keeps its own length
    ax.set_xlim(0, max(ends))
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3)
    speed_png = save(fig, "compare_speed", trip)

    # chart 2: energy consumed (kWh) over time (h), with the deadline
    fig, ax = new_chart(
        f"Energy consumed over the {TRIP_NAMES[trip]}",
        "time since departure (h)",
        "energy consumed (kWh)",
    )
    t = table["NeTrainSim driver"]
    ax.plot(
        driver["time_s"] / 3600,
        driver["consumed"],
        color=INK,
        lw=1.4,
        ls=(0, (4, 2)),
        label=f"{driver_label(trip)}: {t['energy_consumed_kwh']:,.0f} kWh, "
        f"{hr_min(t['trip_time_s'])}",
    )
    for r in runs:
        t = table[r["label"]]
        late = (
            "" if t["on_time"] else (", late" if r["arrived"] else ", did not arrive")
        )
        ax.plot(
            r["time_s"] / 3600,
            r["consumed"],
            color=r["color"],
            lw=1.4,
            label=f"{r['label']}: {t['energy_consumed_kwh']:,.0f} kWh, "
            f"{hr_min(t['trip_time_s'])}{late}",
        )
    ax.axvline(
        deadline / 3600,
        color=RED,
        ls="--",
        lw=1.2,
        label=f"deadline {hr_min(deadline)}",
    )
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1)
    energy_png = save(fig, "compare_energy", trip)

    print(
        f"\ncharts: {os.path.relpath(speed_png, _REPO)}, "
        f"{os.path.relpath(energy_png, _REPO)} (+ .pdf)"
    )


if __name__ == "__main__":
    main()
