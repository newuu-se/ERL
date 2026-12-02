"""
Gymnasium environment wrapping NeTrainSim for train energy optimization.

Phase 2 (interactive, speed control):
  reset() starts the simulator in interactive mode, then sends {"coast": true}
  once to get the first timestep state (the train is still standing).
  step(action) sends one speed command per simulator second to stdin —
  {"target_frac": f} or {"coast": true} — and reads the next state JSON from
  stdout (prefixed by "NTS_JSON ").

The agent chooses a target speed, not a notch: NeTrainSim's own driver model
picks the throttle needed to reach and hold min(speed limit, target). Coasting
cuts traction to zero and lets the train roll on resistance and grade.

Observation space (19 floats):
  [speed, position, grade, curvature, energy, speed_limit,
   time_frac, behind_frac, acceleration,
   notch (the notch the simulator chose last step, / notch_max),
   grade_ahead x3 (mean over the next 0.5/1/2 km),
   speed_limit_min_ahead x3 (lowest limit over the next 0.5/1/2 km),
   next_stop (distance to the next station or the end of the trip, / 10 km, at most 1),
   previous target (fraction of the limit, 0 for coast), previous action was coast]

time_frac and behind_frac make the schedule visible: the pace-penalty reward
depends on the step counter, so without a time feature the reward would be a
function of state the agent cannot observe (non-Markov) — the value function
could never predict the pace cost and the policy could never modulate with
schedule slack. behind_frac is measured against the pace schedule: the
full-speed trip stretched to arrive exactly at the deadline (see _PACE_SCHEDULE).
The previous action is observed for the same reason: the smoothness penalty
depends on it.

Energy: everything the RL uses — the reward, the energy observation and the
episode total — is energy CONSUMED. Regenerated energy is never credited; it is
only reported at the end of a trip, together with net = consumed - regenerated.

Action space: Box(0, 1), one number a — the target speed as a fraction of the
current speed limit; a < 0.1 coasts (COAST_BELOW, see effective_target), so the
targets are 10-100 %. Any value in that range is allowed, e.g. a = 0.734 holds
73.4 % of the limit. What the simulator does with the target is set by
RL_TARGET_SEMANTICS (TARGET_SEMANTICS): "target" drives to a × limit and brakes
down to it; "floor" drives up to a × limit but coasts instead of braking whenever
the train is faster.

Optional training trace: set RL_TRACE_DIR and every training/test episode of
rl/train.py writes one CSV row per 15-s decision, with each reward term (see
NeTrainSimEnv.step). Off by default.
"""

import csv
import json
import os
import platform as _platform
import queue
import subprocess
import threading
import time
from typing import Any

import gymnasium as gym
import numpy as np
from dotenv import load_dotenv
from gymnasium.spaces import Box

from rl.utils import read_links_file


load_dotenv()

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── External dependencies ───────────────────────────────────────────────────
# This repo holds ONLY the RL layer. The simulator and the route data are
# separate repositories, referenced here rather than vendored:
#
#   simulator   https://github.com/newuu-se/NeTrainSim      (build it first)
#   route data  https://github.com/newuu-se/train-routes    (private)
#
# Point the env vars at those checkouts

_BUILD = "linux" if _platform.system() == "Linux" else "mac"
# The simulator directory is NOT validated at import: only training/eval need the
# binary, so plotting must keep working without a built simulator. _start_sim()
# raises with build instructions if it is missing.
SIMULATOR_BIN = os.environ.get("NETRAINSIM_BIN", "")
# Folder for the simulator's own files (one trainSummary_*.txt per trip). Unset →
# NeTrainSim's default, ~/Documents/NeTrainSim.
SIMULATOR_OUTPUT_DIR = os.environ.get("NETRAINSIM_OUTPUT_DIR", "")

# ACTIVE DATASET: real_data/ — 1503 nodes / 1502 links, 75,064 m.
# Speed limits here are a near-continuous per-segment profile (960 distinct
# values, 1.42-21.16 m/s), NOT the four regulatory zones of the older v2 data.
NODES_FILE = os.getenv("NODE_FILE", "")
LINKS_FILE = os.getenv("LINK_FILE", "")
TRAINS_FILE = os.getenv("TRAIN_FILE", "")
# Return trip: identical consist, path reversed (1503→1). Forward net elevation
# on real_data is +181.4 m, so the return is DOWNHILL by the same amount and its
# constant-target frontier differs — measure it with
# `python rl/run_baselines.py --return-trip` (→ results/baselines_return.json).

TRAINS_FILE_RETURN = os.getenv("TRAIN_RETURN_FILE", "")

links = read_links_file(LINKS_FILE)
TOTAL_ROUTE_LENGTH_M = sum(link["length_m"] for link in links)
STATE_PREFIX = "NTS_JSON "
# The schedule (per-trip deadline and episode ceiling) is set further down, in
# the reward section: SCHEDULE_S, ARRIVAL_MARGIN_S, DEADLINE_STEPS, MAX_STEPS.
CONTROL_INTERVAL = (
    15  # action repeat: hold each chosen action this many simulator seconds, so the
)
# agent makes ~470 decisions per trip instead of ~7,000. Shortening the
# decision horizon ~15x makes the long-horizon credit assignment tractable —
# the prerequisite for learning terrain-aware speed modulation (1-second
# control kept collapsing to a single near-constant notch).

# Continuous action: one number a in [0, 1], the target speed as a fraction of
# the current speed limit, re-read every simulator second so the target follows
# the limit along the route. a < COAST_BELOW coasts (zero traction), sent as
# {"coast": true}: the simulator service-brakes toward any target below the current
# speed (cap = max(target, v - decel·dt), simulator.cpp), so 0 < a < 0.1 would
# brake toward a crawl, which the discrete copies (lowest target 10 %) never did.
# The action set is therefore coast plus 10-100 % of the limit. The policy's
# Gaussian output is clipped to [0, 1] (train.py); at its starting noise
# (SIGMA_INIT_A) sampling almost never reaches coast from a mean above it: the
# mean has to move there.
ACTION_LOW, ACTION_HIGH = 0.0, 1.0
COAST_BELOW = 0.1  # the discrete copies' lowest target; 0.10 itself is a target

# What a target a >= COAST_BELOW makes the simulator do (RL_TARGET_SEMANTICS in .env):
#   "target" — hold a × limit: drive up to it, and SERVICE-BRAKE down to it whenever
#              the train is faster (simulator.cpp, cap = max(target, v - decel·dt)).
#              The first continuous run (2026-11-28) trained with this.
#   "floor"  — a × limit is a floor, not a hold: drive up to it, but whenever the
#              train is faster than it by more than FLOOR_BAND_MPS, send coast
#              instead, so the train rolls on downhill instead of braking its energy
#              away. Also coast for one second after the simulator braked under a
#              target. See NeTrainSimEnv._command.
# Either way the simulator still brakes for a lower speed limit ahead and for every
# station (its critical points apply in coast too), so the train never exceeds a
# limit. The agent's own a is what the smoothness penalty and the observation use.
# Measured (reward rethink 2026-11-28, constant targets, one trip each, 1 % grid):
# cheapest on-time constant forward 0.73 = 804.6 kWh (target) vs 0.72 = 768.3 kWh
# (floor); return 0.72 = 316.4 kWh vs 0.47 = 133.2 kWh. Sampling noise at
# sigma_a 0.02 costs 50-70 kWh per trip under "target" (every sample below the
# current speed brakes) and, under "floor", 1-15 kWh for constant targets below
# 1.00 and 8-17 kWh for the reference profiles (rl/reward_theory.py, 10 seeds).
TARGET_SEMANTICS = os.environ.get("RL_TARGET_SEMANTICS") or "target"
if TARGET_SEMANTICS not in ("target", "floor"):
    raise ValueError(
        f"RL_TARGET_SEMANTICS={TARGET_SEMANTICS!r} (environment or .env) must be "
        "'target' or 'floor'"
    )
# Measured: 0.01 m/s keeps the cheapest constants on time; 0.05 made forward 0.72
# late (7,684 s) and 0.10 stretched return 0.47 to 9,180 s.
FLOOR_BAND_MPS = 0.01


def action_value(action) -> float:
    """The action as a plain float: accepts a float or the policy's 1-element array.
    Rejects anything outside [0, 1] instead of silently clipping it, so a scaling
    mistake upstream shows up at once."""
    arr = np.asarray(action, dtype=np.float64)
    if arr.size != 1:
        raise ValueError(f"Expected one action value, got shape {arr.shape}")
    a = float(arr.reshape(-1)[0])
    if not np.isfinite(a) or a < ACTION_LOW or a > ACTION_HIGH:
        raise ValueError(f"Action must be in [{ACTION_LOW}, {ACTION_HIGH}], got {a}")
    return a


def effective_target(action) -> float:
    """The target the train actually gets: 0.0 (coast) for a < COAST_BELOW, else a.
    Idempotent, so applying it twice is harmless."""
    a = action_value(action)
    return 0.0 if a < COAST_BELOW else a


def action_command(action) -> dict:
    """The simulator command for an action: coast below 0.1, otherwise hold a × limit."""
    a = effective_target(action)
    return {"coast": True} if a == 0.0 else {"target_frac": a}


def action_label(action) -> str:
    """Short label for logs and plots: 'coast' or e.g. '73.4%'."""
    a = effective_target(action)
    return "coast" if a == 0.0 else f"{100 * a:.1f}%"


def action_for_percent(percent: float) -> float:
    """The action for a target given in % of the limit, e.g. 70 → 0.7 (0 → coast).
    Accepts 0 or 10-100: anything in between would coast (COAST_BELOW)."""
    if not (percent == 0 or 100 * COAST_BELOW <= percent <= 100):
        raise ValueError(
            f"Target must be 0 (coast) or 10-100 % of the limit, got {percent}"
        )
    return percent / 100


def target_change(a, b) -> float:
    """How far apart two actions are, in 10-point steps of the limit, after the
    coast dead zone (effective_target). Coast is a = 0, so coast → 75 % counts as
    7.5 steps."""
    return abs(effective_target(a) - effective_target(b)) / 0.1


# ── Reward weights ──────────────────────────────────────────────────────────
# Goal: minimize trip energy SUBJECT TO arriving by the deadline. The schedule is
# enforced PER-STEP via a pace penalty (not a terminal lump sum): with a strong
# per-step energy reward, a distant terminal late-penalty can't override the
# immediate per-step gain of running the lowest notch over a ~6k-step episode, so
# the deterministic policy crawls (observed: greedy mode = notch 1, 820 kWh but
# 10,700 steps). A per-step pace penalty makes lagging costly immediately.
# Since the reward rethink of 2026-11-28 .env sets RL_W_PACE=0 for this copy: under
# the continuous target the pace term never fired (every trip was ahead of the pace
# schedule) but it charged the cheapest on-time profiles (slow middle, fast 40 km/h
# end), so the deadline is now kept by the late terms alone (LATE_PENALTY + W_LATE,
# about 7,000 between 1 s early and 1 s late, ON_TIME_BONUS included).
#   r_t = -W_ENERGY*energy_t                 (the objective — kWh consumed this step)
#         -W_PACE*max(0, behind_fraction)    (per-step: lagging the pace schedule → penalty)
#         -W_OVERSPEED*overspeed_t           (speed cap; rarely active, sim caps speed)
#         -W_LATE                            (every second past the deadline)
#         -LATE_PENALTY                      (once, the second the train becomes late)
#   terminal(arrived):  +ARRIVAL_BONUS, plus ON_TIME_BONUS if by the deadline
#   terminal(timeout at MAX_STEPS): -TIMEOUT_PENALTY
# The deadline is the trip's own (DEADLINE_STEPS[trip], 5 min before the timetable).
# behind_fraction = max(0, schedule(step) - position) / route_len, where schedule is
# the pace schedule (_PACE_SCHEDULE: the full-speed trip stretched to arrive exactly
# at the deadline), so the penalty is ZERO when on/ahead of schedule — the agent
# coasts freely where it has slack and is pushed to keep pace only when lagging.
# The constant-target frontier for real_data has NOT been measured yet — run
# `python rl/run_baselines.py` before reading anything into absolute energy
# numbers, and re-check DEADLINE_STEPS against it. (For reference, the previous
# v2 dataset gave n8=862 kWh/5602 s … n3=789/6442, eco target n3; real_data is a
# different route profile and those numbers do not carry over.)
# Every reward weight and the time-feature ablation read an optional environment
# override (RL_W_PACE, RL_W_ENERGY, RL_W_SMOOTH, RL_W_OVERSPEED, RL_ABLATE_TIME),
# so the sensitivity sweep and ablation study set configurations WITHOUT editing
# source — the single source of truth for every run is the env it launches with.
# Unset or empty → the default; anything else must be a number, so a typo or a
# trailing note in .env stops the run instead of silently using the default.
def _envf(name: str, default: float) -> float:
    v = os.environ.get(name)
    if not v:
        return default
    try:
        return float(v)
    except ValueError:
        raise ValueError(
            f"{name}={v!r} (environment or .env) is not a number"
        ) from None


W_ENERGY = _envf(
    "RL_W_ENERGY", 3.0
)  # per kWh — amplified so the fast→eco energy gap is a
# strong, learnable gradient (at W_ENERGY=1 the eco gain was ~5% of reward)
W_PACE = _envf("RL_W_PACE", 2.0)  # per-step penalty per (fraction-of-route) BEHIND the
# deadline pace; zero when on/ahead → coast freely; lagging → keep pace.
# The sweep variable: too low → mode settles one level below feasible.
W_OVERSPEED = _envf(
    "RL_W_OVERSPEED", 1.0
)  # per (m/s) over the link limit (sim hard-caps speed)
W_SMOOTH = _envf("RL_W_SMOOTH", 0.15)  # penalty per 10 points of target change between
# consecutive 15-s decisions (see target_change): 80→90 % costs W_SMOOTH,
# 80→81 % a tenth of it, coast (a = 0) → 50 % five times it.
# Tuned on notch control: 0.5 (+low entropy) collapsed to a constant notch; 0.15
# was the middle ground. Re-tune for speed control.
ARRIVAL_BONUS = _envf("RL_W_ARRIVAL_BONUS", 200.0)  # one-shot reward at terminus
TIMEOUT_PENALTY = _envf(
    "RL_W_TIMEOUT_PENALTY", 1500.0
)  # large enough that giving up is never the best option
# Arriving by the deadline earns ON_TIME_BONUS; arriving after it is penalised
# hard, on top of the pace penalty: LATE_PENALTY once, the second the train
# becomes late, then W_LATE for every further second until it arrives. So 1 s
# early vs 1 s late differs by ON_TIME_BONUS + LATE_PENALTY = 7,000, about 9x
# W_ENERGY times the whole energy spread between constant targets (about 260 kWh
# on oct-2026, i.e. 780): no energy saving can pay for arriving late.
# The bonus is the same however early the train arrives. A bonus that grew with
# earliness would pay the agent to burn energy arriving sooner; a fixed one makes
# it arrive just before the deadline on the least energy.
ON_TIME_BONUS = _envf("RL_ON_TIME_BONUS", 2000.0)
LATE_PENALTY = _envf("RL_LATE_PENALTY", 5000.0)
W_LATE = _envf("RL_W_LATE", 5.0)  # per second late: one minute late adds 300

# ── Schedule ────────────────────────────────────────────────────────────────
# Each trip has its own timetable running time (s from departure), and the train
# must arrive at least ARRIVAL_MARGIN_S before it. The deadline the reward and the
# observation use is therefore SCHEDULE_S - ARRIVAL_MARGIN_S. Set them in .env.
SCHEDULE_S = {
    "forward": int(_envf("RL_SCHEDULE_FORWARD_S", 7_980)),  # 2 h 13 min
    "return": int(_envf("RL_SCHEDULE_RETURN_S", 7_860)),  # 2 h 11 min
}
ARRIVAL_MARGIN_S = int(_envf("RL_ARRIVAL_MARGIN_S", 300))  # 5 min before the timetable
DEADLINE_STEPS = {trip: s - ARRIVAL_MARGIN_S for trip, s in SCHEDULE_S.items()}
# Episode ceiling per trip: twice the deadline. A trip still running then ends as
# a timeout, and time_frac (step / deadline) stays within its 0-2 range.
# >>> RE-CHECK with `python rl/run_baselines.py` (and --return-trip): at least one
# constant target must arrive by the deadline, else every episode is late.
MAX_STEPS = {trip: 2 * d for trip, d in DEADLINE_STEPS.items()}

# Pace schedule: where the train should be after each second of the trip. A straight
# line from 0 m at departure to the end of the route at the deadline assumes the same
# average speed everywhere. On a trip that starts slow (the return: 20 km of 40 km/h
# limits and 6 stations) every on-time plan falls kilometres behind that line, so the
# pace penalty pushed the policy to drive faster than it needs to (constant-target
# analysis, 2026-11-19: the reward preferred 95 % on the return instead of the
# cheapest on-time 74 %). The schedule therefore has the route's own shape: the
# full-speed trip (100 % of every speed limit, stopping at every station), slowed
# down evenly so it arrives exactly at the deadline. It is measured once per trip in
# each process, at the first reset(), from the route files in use, so it always
# matches them. Trip -> schedule position (m) after each second 0..deadline.
_PACE_SCHEDULE: dict[str, np.ndarray] = {}


def trip_of(trains_file: str) -> str:
    """'forward' or 'return', from the trains file the trip runs on."""
    return "return" if trains_file == TRAINS_FILE_RETURN else "forward"

# Ablation: when set, zero the two schedule features (time_frac, behind_frac) in
# the observation, recreating the non-Markovian-reward failure mode for study.
ABLATE_TIME_FEATURES = os.environ.get("RL_ABLATE_TIME", "0") == "1"

# No progress-shaping term. With near-undiscounted DISCOUNT (0.9999 in train.py)
# the arrival bonus / timeout penalty propagate back across the full ~6k-step
# episode, so completion is incentivized directly and the reward stays a clean,
# interpretable proxy for the objective (minimize total energy + time). Earlier
# designs added a progress reward to force completion, but under heavier
# discounting it biased the policy toward finishing fast (high notch, high energy);
# a potential-based variant removed that bias but corrupted the logged/selection
# reward via its (1-γ)·Φ accumulation over the long episode.

# Normalisation denominators for _state_to_obs
_SPEED_MAX = max(link["speed_limit_mps"] for link in links) / 0.95
# this is slightly conservative (obs tops out at 0.95 rather than 1.0) — harmless, kept for continuity.
_GRADE_MAX = max(
    abs(link["grade"]) for link in links
)  # real_data grade range is [-3.49, +8.49] %.
# WAS 4.5 (from linksFile_v2_clean.dat): the four links above 4.5%
# — including the +8.49% climb at link 853 — would all clip to obs 1.0,
# hiding the steepest terrain on the route from the policy at exactly
# the point where the speed choice matters most.
_ENERGY_MAX = (
    1.5  # per-step energy cap in kWh. Measured max on clean data = 1.393 kWh/s
)
# (constant notch 8, acceleration transient; steady full power ≈ 1.1).
# WAS 0.25 (stale) — clipped any heavy power draw to the same obs value.
_MAXSPEED_MAX = 22.22  # route speed-limit max in m/s (80 km/h)
_TIME_MAX = 2.0  # time_frac cap: MAX_STEPS = 2 x DEADLINE_STEPS for each trip
_ACC_MAX = 2.0  # m/s². NeTrainSim's jerk limit keeps |acceleration| <= 2 per step
# Farther than this, the next station only needs to read as "far": coasting before a
# stop pays off over the last few km (the gaps between stations are 1.5-6.2 km)
_NEXT_STOP_MAX = 10_000.0  # m

# simulator stderr logs go here, one file per worker process
_LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")

# Optional training trace (off unless RL_TRACE_DIR is set): one CSV per episode of
# an env with a trace_tag (rl/train.py tags its train and test envs; evaluate.py,
# run_baselines.py and reward_theory.py set none, so they never write one), one row
# per 15-s decision, the RL step the advantages are computed on, with each reward
# term in its own column, so the rows sum to the episode reward. Measured: about
# 72 kB per on-time forward episode (420 rows); a per-second layout was 2.5-3.7 MB.
# Files: <RL_TRACE_DIR>/<trip>/<tag>_<stamp>_pid<pid>_ep<n>_<outcome>_<kWh>kWh.csv
TRACE_ROOT = os.environ.get("RL_TRACE_DIR", "")
# at import, so per process: each vector-env worker imports this module itself
_TRACE_STAMP = time.strftime("%Y%m%d-%H%M%S")
_TRACE_TERMS = (
    "energy_kwh",
    "r_energy",
    "r_pace",
    "r_overspeed",
    "r_late",
    "r_terminal",
)
_TRACE_FIELDS = [
    "decision",
    "time_s",
    "position_m",
    "speed_mps",
    "speed_limit_mps",
    "a_policy",  # the action as the policy sent it
    "target",  # the effective target (effective_target), 0 = coast
    "coasting",  # the simulator's coasting flag in the decision's last second, 0/1
    "coast_s",  # seconds of the decision the simulator coasted (the floor rule mixes)
    "behind_frac",
    *_TRACE_TERMS,
    "r_smooth",
    "reward",  # the decision's reward: r_energy + ... + r_terminal + r_smooth
]


class NeTrainSimEnv(gym.Env):
    metadata = {"render_modes": []}

    # All 19 features are normalized to roughly [-1, 1] or [0, 1] by _state_to_obs.
    # [speed, position, grade, curvature, energy, speed_limit, time_frac,
    #  behind_frac, acceleration, notch, grade_ahead x3, speed_limit_min_ahead x3,
    #  next_stop,
    #  previous target, previous action was coast]
    # energy is the energy consumed in the last step (never negative).
    observation_space = Box(
        low=np.array(
            [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]
            + [-1.0] * 3 + [0.0] * 3 + [0.0] + [0.0] * 2,
            dtype=np.float32,
        ),
        high=np.array(
            [2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0]
            + [1.0] * 3 + [2.0] * 3 + [1.0] + [1.0] * 2,
            dtype=np.float32,
        ),
    )
    # one number: the target as a fraction of the limit, 0 = coast
    action_space = Box(low=ACTION_LOW, high=ACTION_HIGH, shape=(1,), dtype=np.float32)

    def __init__(self, trains_file: str = TRAINS_FILE):
        super().__init__()
        # trains_file selects the trip: TRAINS_FILE (A→B) or TRAINS_FILE_RETURN
        # (B→A, path 1503→1). Route length/links are identical either way.
        self._trains_file = trains_file
        self.trip = trip_of(trains_file)
        self._deadline = DEADLINE_STEPS[self.trip]  # s; late after this
        self._max_steps = MAX_STEPS[self.trip]
        self._proc: subprocess.Popen | None = None
        self._out_queue: queue.Queue | None = None  # lines from the reader thread
        self._stderr_log = None  # file handle for simulator stderr
        self._last_state: dict | None = None
        self._cum_energy_kwh: float = 0.0  # energy consumed so far (no regeneration)
        self._last_step_energy_kwh: float = 0.0  # consumed in the last simulator second
        self._step_count: int = 0
        self._episode_count: int = 0
        self._episode_start: float = 0.0
        self._episode_reward: float = 0.0
        self._prev_action: float | None = None  # for the smoothness penalty and the obs
        # Floor semantics (see _command): the regenerated-energy running total, the
        # energy regenerated in the last simulator second, and whether the last
        # command was coast.
        self._regen_cum_kwh: float = 0.0
        self._last_step_regen_kwh: float = 0.0
        self._last_cmd_coast: bool = True
        # True once the train has reached the end of the route. An episode also ends
        # (terminated) at the MAX_STEPS timeout, so terminated alone does not mean
        # arrived: evaluate.py and run_baselines.py read this.
        self.arrived: bool = False
        # Evaluation only: when True, every simulator second is kept in self.trace
        # (rl/evaluate.py turns it into a per-second profile). Off during training.
        self.record_trace: bool = False
        self.trace: list[dict] = []
        # Training trace (see TRACE_ROOT): written only when RL_TRACE_DIR is set AND
        # this tag is ('train' / 'test', set by rl/train.py). _dec_terms holds the
        # reward terms of the current decision, _dec_rows the episode's rows.
        self.trace_tag: str | None = None
        self._dec_terms: dict[str, float] = dict.fromkeys(_TRACE_TERMS, 0.0)
        self._dec_rows: list[dict] = []
        self._dec_coast_s: int = 0  # seconds of the current decision sent as coast
        # the policy's own a summed over the episode's decisions, and their number
        # (the end-of-trip line)
        self._a_sum: float = 0.0
        self._n_dec: int = 0

        if not os.path.isfile(SIMULATOR_BIN):
            raise FileNotFoundError(
                f"Simulator binary not found: {SIMULATOR_BIN}\n"
                f"The simulator lives in its own repo, not this one:\n"
                f"    git clone https://github.com/newuu-se/NeTrainSim\n"
                f"    cd NeTrainSim && make {_BUILD}\n"
                f"or point NETRAINSIM_BIN at an existing checkout."
            )
        for path in (NODES_FILE, LINKS_FILE, self._trains_file):
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"NeTrainSim input file not found: {path}\n"
                    f"The route data lives in its own repo, not this one. Set "
                    f"NODE_FILE, LINK_FILE, TRAIN_FILE, and TRAIN_RETURN_FILE "
                    f"to point to the appropriate files."
                )

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.close()
        self._pace_schedule()  # once per trip and process, before the episode starts
        self._step_count = 0
        self._episode_reward = 0.0
        self._cum_energy_kwh = 0.0
        self._prev_action = None
        self.arrived = False
        self.trace = []
        self._dec_terms = dict.fromkeys(_TRACE_TERMS, 0.0)
        self._dec_rows = []
        self._a_sum = 0.0
        self._n_dec = 0
        self._episode_start = time.time()
        self._episode_count += 1
        self._start_interactive_simulator()
        state = self._send_command_and_read_state({"coast": True})
        self._last_state = state
        self._regen_cum_kwh = float(state["energy_regenerated_kwh_cum"])
        self._last_step_regen_kwh = 0.0
        self._last_cmd_coast = True  # the bootstrap second coasted
        # energy consumed in the bootstrap step (the simulator's running total)
        step_energy = float(state["energy_consumed_kwh_cum"])
        self._cum_energy_kwh = step_energy  # include bootstrap step-0 energy
        self._last_step_energy_kwh = step_energy
        # Bootstrap consumed one simulator timestep (coast sent to get initial
        # state). Start _step_count at 1 so it tracks actual simulator steps.
        self._step_count = 1
        obs = self._state_to_obs(state, step_energy)
        # Return empty info dict — tianshou 0.5.1 Batch cannot create new keys
        # via index assignment, so any non-empty info dict causes a ValueError.
        return obs, {}

    def step(self, action):
        a_policy = action_value(action)  # a float in [0, 1]; raises if out of range
        self._a_sum += a_policy
        self._n_dec += 1
        # The coast dead zone, applied once here: everything below (smoothness
        # penalty, observed previous action, simulator command, evaluation trace)
        # sees the effective target, 0.0 for any a < COAST_BELOW.
        action = effective_target(a_policy)

        # Action-change (smoothness) penalty, once per decision: discourages erratic
        # target jumping so the speed profile stays smooth/realistic. Skipped on the
        # first decision of an episode (no previous action to compare against).
        change_penalty = (
            W_SMOOTH * target_change(action, self._prev_action)
            if self._prev_action is not None
            else 0.0
        )
        self._prev_action = action
        self._episode_reward -= change_penalty

        # Coarse control (action repeat): hold the chosen action for CONTROL_INTERVAL
        # simulator seconds, summing reward, then decide again. Fewer, longer
        # decisions → tractable credit assignment → terrain-aware speed modulation.
        total_reward = -change_penalty
        terminated = truncated = False
        step_energy_kwh = 0.0
        self._dec_terms = dict.fromkeys(_TRACE_TERMS, 0.0)
        self._dec_coast_s = 0
        for _ in range(CONTROL_INTERVAL):
            r, terminated, truncated, step_energy_kwh = self._sim_step(action)
            total_reward += r
            if terminated or truncated:
                break

        if TRACE_ROOT and self.trace_tag:
            self._trace_decision(a_policy, action, change_penalty, total_reward)
            if terminated or truncated:
                self._write_decision_trace(self.arrived)

        obs = self._state_to_obs(self._last_state, step_energy_kwh)
        # Empty info dict — tianshou 0.5.1 Batch rejects new keys via index assignment.
        return obs, float(total_reward), terminated, truncated, {}

    def _trace_decision(
        self, a_policy: float, target: float, change_penalty: float, reward: float
    ) -> None:
        """Keep one training-trace row for the decision just made (see TRACE_ROOT)."""
        state = self._last_state
        position_m = float(state["position_m"])
        self._dec_rows.append(
            {
                "decision": len(self._dec_rows) + 1,
                "time_s": self._step_count,
                "position_m": round(position_m, 2),
                "speed_mps": round(float(state["speed_mps"]), 4),
                "speed_limit_mps": round(float(state["speed_limit_mps"]), 4),
                "a_policy": a_policy,
                "target": target,
                "coasting": int(bool(state["coasting"])),
                "coast_s": self._dec_coast_s,
                "behind_frac": round(self._behind_frac(position_m), 6),
                **self._dec_terms,
                "r_smooth": -change_penalty,
                "reward": reward,
            }
        )

    def _write_decision_trace(self, arrived: bool) -> None:
        """Write the episode's training-trace rows to one CSV. A disk problem only
        prints a warning, so it can never stop training."""
        if not arrived:
            outcome = "timeout"
        elif self._step_count > self._deadline:
            outcome = "late"
        else:
            outcome = "arrived"
        name = (
            f"{self.trace_tag}_{_TRACE_STAMP}_pid{os.getpid()}"
            f"_ep{self._episode_count:05d}_{outcome}_{self._cum_energy_kwh:.0f}kWh.csv"
        )
        folder = os.path.join(TRACE_ROOT, self.trip)
        try:
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, name), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=_TRACE_FIELDS)
                writer.writeheader()
                writer.writerows(self._dec_rows)
        except OSError as exc:
            print(f"warning: training trace not written ({exc})", flush=True)

    def _command(self, action: float) -> dict:
        """The simulator command for the next second under TARGET_SEMANTICS, for the
        effective target `action` (0.0 = coast). "target": action_command(action).
        "floor": coast instead of the target when, in the state the simulator last
        reported, the train is faster than action × limit + FLOOR_BAND_MPS, or when
        the simulator braked in the last second (energy regenerated, none consumed)
        while it had a target (a lower target from a limit change, or the band edge)."""
        action = effective_target(action)  # idempotent; step() already applied it
        if TARGET_SEMANTICS == "target" or action == 0.0:
            return action_command(action)
        state = self._last_state
        faster = (
            float(state["speed_mps"])
            > action * float(state["speed_limit_mps"]) + FLOOR_BAND_MPS
        )
        braked = (
            not self._last_cmd_coast
            and self._last_step_regen_kwh > 1e-9
            and self._last_step_energy_kwh <= 1e-9
        )
        return {"coast": True} if faster or braked else {"target_frac": action}

    def _sim_step(self, action: float):
        """Advance the simulator one second under the given action; return
        (reward, terminated, truncated, step_energy_kwh). truncated is always
        False: the timeout is a termination (see below)."""
        command = self._command(action)
        state = self._send_command_and_read_state(command)
        self._last_state = state
        self._step_count += 1
        if self.record_trace:
            # state["coasting"] is the command actually sent (coast or a target)
            self.trace.append({"time_s": self._step_count, "action": action, **state})

        # Energy CONSUMED this second: the change in the simulator's running
        # consumed total. Its energy_kwh field is net of regeneration, so it is
        # not used — regenerated energy is never credited to the agent.
        consumed_cum = float(state["energy_consumed_kwh_cum"])
        step_energy_kwh = consumed_cum - self._cum_energy_kwh
        self._cum_energy_kwh = consumed_cum
        self._last_step_energy_kwh = step_energy_kwh
        # regenerated this second and the command: only the floor rule reads them
        regen_cum = float(state["energy_regenerated_kwh_cum"])
        self._last_step_regen_kwh = regen_cum - self._regen_cum_kwh
        self._regen_cum_kwh = regen_cum
        self._last_cmd_coast = "coast" in command
        self._dec_coast_s += self._last_cmd_coast
        speed_mps = float(state["speed_mps"])
        max_speed = float(state["speed_limit_mps"])
        position_m = float(state["position_m"])

        # Episode boundaries: arrival, or the timeout at MAX_STEPS (twice the
        # deadline). Both are terminations, not truncation: the timeout is a rule
        # of the task and the clock is in the observation, so PPO must not add a
        # value estimate for states after it.
        self.arrived = (
            bool(state["terminated"]) or position_m >= TOTAL_ROUTE_LENGTH_M
        )
        timeout = self._step_count >= self._max_steps and not self.arrived
        terminated = self.arrived or timeout
        truncated = False

        # Per-step pace penalty: penalize lagging the pace schedule (the full-speed
        # trip stretched to arrive exactly at the deadline, see _PACE_SCHEDULE).
        # Zero when on/ahead of schedule, so the agent coasts freely where it has
        # slack; lagging is penalized immediately.
        pace_penalty = W_PACE * self._behind_frac(position_m)

        # Over-speed penalty: safety net only (sim hard-caps speed at the limit).
        speed_over_penalty = W_OVERSPEED * max(0.0, speed_mps - max_speed)

        # Lateness: LATE_PENALTY the second the train becomes late, then W_LATE
        # for every second until it arrives (this second included).
        late_s = self._step_count - self._deadline
        late_penalty = 0.0
        if late_s > 0:
            late_penalty = W_LATE + (LATE_PENALTY if late_s == 1 else 0.0)

        reward = (
            -W_ENERGY * step_energy_kwh
            - pace_penalty
            - speed_over_penalty
            - late_penalty
        )
        terminal = 0.0
        if self.arrived:
            terminal = ARRIVAL_BONUS + (ON_TIME_BONUS if late_s <= 0 else 0.0)
            reward += terminal
        elif timeout:
            terminal = -TIMEOUT_PENALTY
            reward -= TIMEOUT_PENALTY

        # this second's terms, per decision, for the optional training trace
        terms = self._dec_terms
        terms["energy_kwh"] += step_energy_kwh
        terms["r_energy"] -= W_ENERGY * step_energy_kwh
        terms["r_pace"] -= pace_penalty
        terms["r_overspeed"] -= speed_over_penalty
        terms["r_late"] -= late_penalty
        terms["r_terminal"] += terminal

        self._episode_reward += reward

        if terminated or truncated:
            elapsed = time.time() - self._episode_start
            pct = 100.0 * position_m / TOTAL_ROUTE_LENGTH_M
            status = "✓ ARRIVED" if self.arrived else "✗ TIMEOUT"
            # energy= is the energy consumed (what the reward uses). Regenerated and
            # net energy are reported only, at the end: make_plots.py parses
            # "energy=... kWh  reward=...", so they must not go in between.
            print(
                f"[{status}]  ep={self._episode_count:>4d}"
                f"  {self._step_count:>5,} steps"
                f"  {position_m:>7,.0f}m ({pct:4.1f}%)"
                f"  energy={self._cum_energy_kwh:>7.1f} kWh"
                f"  reward={self._episode_reward:>+8.1f}"
                f"  {elapsed:.1f}s"
                f"  (not used: regenerated="
                f"{float(state['energy_regenerated_kwh_cum']):.1f} kWh"
                f"  net={float(state['energy_net_kwh_cum']):.1f} kWh)"
                + (f"  LATE {late_s:,} s" if late_s > 0 else "")
                # the policy's mean a over the trip's decisions: on test trips, the
                # mean action, so its drift shows epoch by epoch
                + (f"  mean a={self._a_sum / self._n_dec:.3f}" if self._n_dec else ""),
                flush=True,
            )
        return reward, terminated, truncated, step_energy_kwh

    def close(self):
        if self._proc is None:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            # EOF (or arrival) ends the simulator loop, after which it writes its
            # trainSummary file. Let it exit on its own; terminate() is only the
            # fallback for a hung process — calling it at once killed the
            # simulator before the summary was written.
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        finally:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None
        if self._stderr_log is not None:
            try:
                self._stderr_log.close()
            except Exception:
                pass
            self._stderr_log = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ── Internal helpers ────────────────────────────────────────────────────

    def _start_interactive_simulator(self) -> None:
        os.makedirs(_LOGS_DIR, exist_ok=True)
        # One log file per worker process (8 parallel envs would otherwise clobber
        # a shared file), truncated each reset so it holds only the current
        # episode's stderr instead of growing unbounded across runs.
        stderr_path = os.path.join(_LOGS_DIR, f"netrainsim_stderr_{os.getpid()}.log")
        self._stderr_log = open(stderr_path, "w")
        command = [
            SIMULATOR_BIN,
            "-n",
            NODES_FILE,
            "-l",
            LINKS_FILE,
            "-t",
            self._trains_file,
            "-p",
            "1.0",
            "-I",
        ]
        if SIMULATOR_OUTPUT_DIR:
            # NeTrainSim refuses an -o folder that does not exist yet
            os.makedirs(SIMULATOR_OUTPUT_DIR, exist_ok=True)
            command += ["-o", SIMULATOR_OUTPUT_DIR]
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_log,
            text=True,
            bufsize=1,
        )
        # Dedicated reader thread → queue. A select()-on-fd + buffered readline()
        # combo can deadlock: one OS read may pull several lines into Python's
        # buffer, then the next select() blocks on an empty fd while the wanted
        # line sits in the buffer, and the 30 s watchdog kills a healthy episode.
        # The thread does blocking readlines (immune to that race); EOF → None.
        self._out_queue = queue.Queue()
        threading.Thread(
            target=self._drain_stdout,
            args=(self._proc, self._out_queue),
            daemon=True,
        ).start()

    @staticmethod
    def _drain_stdout(proc: subprocess.Popen, out_queue: queue.Queue) -> None:
        try:
            for line in proc.stdout:
                out_queue.put(line)
        except ValueError, OSError:
            pass  # stream closed during shutdown
        out_queue.put(None)  # EOF sentinel

    def _send_command_and_read_state(self, command: dict) -> dict:
        if self._proc is None or self._proc.stdin is None or self._out_queue is None:
            raise RuntimeError("Interactive simulator process is not running.")

        payload = json.dumps(command)
        try:
            self._proc.stdin.write(payload + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("Simulator stdin pipe is closed.") from exc

        _READ_TIMEOUT = 30.0
        while True:
            try:
                line = self._out_queue.get(timeout=_READ_TIMEOUT)
            except queue.Empty:
                rc = self._proc.poll()
                raise RuntimeError(
                    f"Simulator stalled: no output for {_READ_TIMEOUT}s "
                    f"(returncode={rc}). Check logs/netrainsim_stderr_<pid>.log"
                ) from None
            if line is None:
                rc = self._proc.poll()
                raise RuntimeError(
                    f"Simulator terminated before returning state "
                    f"(returncode={rc}). Check logs/netrainsim_stderr_<pid>.log"
                )
            line = line.strip()
            if not line.startswith(STATE_PREFIX):
                continue
            raw_json = line[len(STATE_PREFIX) :]
            try:
                state = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid simulator state JSON: {raw_json}") from exc
            return state

    def _pace_schedule(self) -> np.ndarray:
        """Schedule position (m) after each second 0..deadline of this trip: the
        full-speed trip stretched to arrive exactly at the deadline (see
        _PACE_SCHEDULE). Measured on first use, then cached for the process."""
        if self.trip not in _PACE_SCHEDULE:
            # One full-speed trip, driven like an episode: the same coast bootstrap
            # as reset(), then 100 % of the speed limit every second, always as
            # {"target_frac": 1.0} ("target" semantics, whatever TARGET_SEMANTICS
            # is). Under "floor" an a = 1 episode coasts whenever it is above the
            # limit + FLOOR_BAND_MPS and took 6,095 s forward against this 6,073 s
            # (2026-11-28). With RL_W_PACE=0 the schedule only feeds behind_frac in
            # the observation.
            self._start_interactive_simulator()
            try:
                state = self._send_command_and_read_state({"coast": True})
                positions = [0.0, float(state["position_m"])]
                while not (
                    bool(state["terminated"]) or positions[-1] >= TOTAL_ROUTE_LENGTH_M
                ):
                    if len(positions) > self._max_steps:
                        raise RuntimeError(
                            f"Pace schedule: the full-speed {self.trip} trip did not "
                            f"arrive within {self._max_steps:,} s."
                        )
                    state = self._send_command_and_read_state({"target_frac": 1.0})
                    positions.append(float(state["position_m"]))
            finally:
                self.close()
            full_s = len(positions) - 1  # seconds the full-speed trip takes
            stretched = np.arange(self._deadline + 1) * full_s / self._deadline
            _PACE_SCHEDULE[self.trip] = np.interp(
                stretched, np.arange(full_s + 1), positions
            )
            print(
                f"pace schedule ({self.trip}): the {full_s:,} s full-speed trip "
                f"stretched to the {self._deadline:,} s deadline",
                flush=True,
            )
        return _PACE_SCHEDULE[self.trip]

    def _behind_frac(self, position_m: float) -> float:
        """How far the train is behind the pace schedule now, as a fraction of the
        route (0 when on or ahead of it). Past the deadline the schedule is at the
        end of the route."""
        schedule = self._pace_schedule()
        if self._step_count < len(schedule):
            target_m = float(schedule[self._step_count])
        else:
            target_m = TOTAL_ROUTE_LENGTH_M
        return max(0.0, target_m - position_m) / TOTAL_ROUTE_LENGTH_M

    def _state_to_obs(self, state: dict, step_energy_kwh: float) -> np.ndarray:
        position = float(state["position_m"])
        # Schedule features — the pace penalty is a function of the step counter,
        # so the agent must SEE the clock or the reward is non-Markov in its obs:
        # time_frac   = elapsed time as a fraction of this trip's deadline (> 1 = late,
        #               the quantity the lateness penalty charges)
        # behind_frac = how far (fraction of route) the train lags the pace
        #               schedule; exactly the quantity the pace penalty charges.
        time_frac = self._step_count / self._deadline
        behind_frac = self._behind_frac(position)
        if ABLATE_TIME_FEATURES:
            # Non-Markov ablation: hide the clock from the policy (the reward still
            # depends on it). Keeps the 19-dim shape so the network is unchanged.
            time_frac = behind_frac = 0.0
        # Look-ahead along the path (the simulator reports 0.5/1/2 km windows):
        # what is coming decides whether coasting or holding speed pays off.
        grade_ahead = [float(g) / _GRADE_MAX for g in state["grade_ahead_perc"]]
        limit_ahead = [
            float(v) / _MAXSPEED_MAX for v in state["speed_limit_min_ahead_mps"]
        ]
        # Distance to the next station (or the end of the trip). The simulator stops
        # the train there whatever the action, so seeing it coming lets the policy
        # coast into a stop instead of braking from full speed.
        next_stop = [min(float(state["next_stop_m"]), _NEXT_STOP_MAX) / _NEXT_STOP_MAX]
        # The previous action as two numbers: its target a (0 for coast and before
        # the first decision) and a coast flag (so "coast" and "no decision yet"
        # differ).
        prev_action = [0.0, 0.0]
        if self._prev_action is not None:
            prev_action = [self._prev_action, float(self._prev_action == 0.0)]
        obs = np.concatenate(
            [
                [
                    float(state["speed_mps"]) / _SPEED_MAX,
                    position / TOTAL_ROUTE_LENGTH_M,
                    float(state["grade_perc"]) / _GRADE_MAX,
                    float(state["curvature_perc"]),
                    step_energy_kwh / _ENERGY_MAX,
                    float(state["speed_limit_mps"]) / _MAXSPEED_MAX,
                    min(time_frac, _TIME_MAX),
                    behind_frac,
                    float(state["acceleration_mps2"]) / _ACC_MAX,
                    # the notch the simulator picked for this speed (not chosen
                    # by the agent): shows how hard the train is pulling
                    float(state["notch"]) / max(1.0, float(state["notch_max"])),
                ],
                grade_ahead,
                limit_ahead,
                next_stop,
                prev_action,
            ]
        ).astype(np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)
