# ERL — Efficient railway reinforcement learning

> **This copy: continuous action space** (`china-grant-folder/continuous-action/ERL-continuous-action`,
> branch `continuous-action-space`, made 2026-11-28 from the 87-action discrete copy).
> The action is **one number a in [0, 1]: the target speed as a fraction of the current
> speed limit; a < 0.1 coasts** (`rl/train_env.py`: `COAST_BELOW`, `effective_target`), so
> the action set is coast plus 10–100 % of the limit, a superset of the 87-action table.
> Why: the simulator service-brakes toward any target below the current speed, so
> 0 < a < 0.1 would brake toward a crawl, which the discrete copies never did. The policy
> is PPO with a Gaussian (`rl/train.py`: `build_algorithm`), its raw output clipped to
> [-1, 1] and mapped to a = (raw + 1) / 2, so raw < -0.8 coasts. Test trips use the mean.
>
> **What the target means** (`RL_TARGET_SEMANTICS`, `rl/train_env.py` `TARGET_SEMANTICS`):
> `target` drives to a × limit and service-brakes down to it whenever the train is faster
> (the first run, 2026-11-28); **`floor`** (the setting since the reward rethink of
> 2026-11-28) drives up to a × limit but coasts instead of braking whenever the train is
> faster by more than 0.01 m/s. Both still brake for lower limits ahead and stations.
> Cheapest on-time constant target: forward 804.6 kWh (target) vs 768.3 kWh (floor),
> return 316.4 vs 133.2 kWh; sampling noise costs 50–70 kWh per trip under `target`
> and 1–15 kWh (constant targets below 100 %; 8–17 kWh for the reference profiles) under
> `floor`. Baselines and evaluations follow the setting, so compare
> only results measured under the same one. Since the same rethink the pace penalty is
> off (`RL_W_PACE=0`: at 20 it made the reward prefer profiles 17–19 kWh above the
> cheapest on-time one) and the 2× deadline timeout ends the episode as terminated, not
> truncated. `rl/reward_theory.py` checks the reward against the cheapest on-time
> constants and the reference profiles in `rl/reference_profiles.json`, for mean-action
> and sampled trips.
>
> **Advantage** (`RL_ADVANTAGE`, `rl/train.py` `ADVANTAGE`): **`batch`** (in `.env` since
> 2026-11-29) scores each decision by its return-to-go minus the mean return-to-go of
> the update's other 7 trips at the same decision number (0 past the shortest trip);
> the critic still trains (same targets and loss, and it still shares the actor's
> gradient clip) but is no longer in the advantage. `gae` is Tianshou's PPO (GAE
> λ 0.95 from the critic), used by every earlier run. Under `gae` the first floor run's
> return mean drifted up from 0.75 to 0.83. Measured on 64 sampled trips per checkpoint,
> the critic-based advantage pointed the wrong way at 3 of 4 checkpoints (return epoch
> 30, forward 60, and forward 260, where every trip was late and it pointed toward
> slower); `batch` pointed the right way at all 4.
> Scripts and results: `../diagnostics/`.
>
> **Starting point** (`SIGMA_INIT_A`, `MU_INIT_A`; `RL_SIGMA_INIT_A`,
> `RL_MU_INIT_A_FORWARD`, `RL_MU_INIT_A_RETURN`): sampling std **0.02 in a** (raw 0.04),
> the largest measured value at which all 8 sampled forward trips at the cheapest on-time
> constant target (73 %, `target` semantics) arrived by the deadline; Tianshou's default
> (raw 1, i.e. 0.5 in a) made every sampled trip late whatever the mean. The mean starts
> at the same value in every state (mean-head weights × 0.01, Andrychowicz et al. 2021):
> **0.85 forward, 0.75 return** (the first run: 0.95 on both), above the cheapest on-time
> constants under `floor` (0.72, 0.47), with about 900 s (forward) and 1,180 s (return)
> of slack. The discrete copies start
> from a uniform policy instead; with small noise the policy is a local search, so it
> starts on the on-time side and the energy gradient pulls it down. Sigma is printed
> every epoch (`sigma_a=`).
>
> Optional training trace: set `RL_TRACE_DIR` and every training and test episode writes
> one CSV, one row per 15 s decision with each reward term (off by default).
>
> `.venv` is a symlink to `../../discrete-actions/ERL-7-actions/.venv`, so rebuilding or
> deleting that copy's environment breaks this one; `uv sync` from this copy's `uv.lock`
> creates its own.
>
> Everything else (reward, observation, 15 s action repeat, deadlines) is as in the
> discrete copies. Parts of this README below still describe the older notch 0–8 version.

Reinforcement learning for energy-optimal train driving. A **Tianshou PPO** agent sets the
locomotive throttle (notch 0–8) along a real 75.1 km Uzbek rail route to minimise total
trip energy while arriving inside the scheduled time window.

The agent drives a modified build of **NeTrainSim**, a C++/Qt6 train simulator, one
simulated second at a time over a JSON pipe. The physics is real: GOST resistance, true
grades and speed limits, no regenerative braking.

---

## How the pieces fit

```
  rl/train.py            rl/train_env.py               NeTrainSim (C++)
 ┌──────────────┐       ┌──────────────────┐        ┌───────────────────┐
 │ PPO: choose  │──────>│ Gymnasium env:   │─stdin─>│ one train,        │
 │ notch 0–8    │       │ JSON bridge +    │  JSON  │ one second of     │
 │ from 9 obs   │<──────│ reward           │<stdout─│ physics per call  │
 └──────────────┘       └──────────────────┘  JSON  └───────────────────┘
```

The simulator is a **separate process**. Python launches it, sends `{"notch": 6}`, and reads
back a state line prefixed `NTS_JSON `. Training runs 8 such subprocesses in parallel.

This repository is **only the RL layer**. The simulator and the route data live in their
own repositories and are *referenced*, not vendored:

| Component                                          | Where                                                                         |
|----------------------------------------------------|-------------------------------------------------------------------------------|
| Gymnasium environment + reward                     | `rl/train_env.py` — this repo                                                 |
| PPO training, evaluation, baselines, plots         | `rl/` — this repo                                                             |
| C++ simulator (forked, with `-I` interactive mode) | [`newuu-se/NeTrainSim`](https://github.com/newuu-se/NeTrainSim)               |
| Route data, nodes/links, train consists            | [`newuu-se/train-routes`](https://github.com/newuu-se/train-routes) (private) |

`rl/train_env.py` locates them through environment variables, each falling back to a
sibling checkout of this repo:
`NETRAINSIM_BIN` - path to the simulator binary
`NODE_FILE` - path to the nodes file
`LINK_FILE` - path to the links file
`TRAIN_FILE` - path to the trains file
`TRAIN_RETURN_FILE` - path to the train return file

If any is missing, importing `rl.train_env` fails immediately with the path it looked
for and how to set it — the failure is never silent.

---

# Running the project from scratch

Follow these in order. Steps 1–5 are setup and take about 20 minutes; step 6 is a
decision point; step 7 is the long training run.

## 0. Get the two companion repositories

This repo contains only the RL code. The simulator and the route data are separate
checkouts — clone them **beside** this repo, which is the layout the code expects by
default:

```bash
git clone https://github.com/newuu-se/NeTrainSim
git clone https://github.com/newuu-se/train-routes data
```


The data checkout must supply `nodesFile_real_data.dat`, `linksFile_real_data.dat`,
`trainsFile_rl.dat` (forward path `1→1503`) and `train_return.dat` (reverse path
`1503→1`). The env tolerates them being at the checkout root or under `real_data/` and
`netrainsim_v2/`, but it cannot fix a stale file — a trains file still carrying a `1→1500`
path belongs to the superseded route and will not work against `real_data`.

## 1. Install prerequisites

macOS:

```bash
brew install cmake qt python@3.12
```

You need **Python 3.10 or newer**. macOS ships 3.9 as `python3`, and the code uses PEP 604
unions (`int | None`) that raise `TypeError` on import under 3.9 — so always call the
interpreter explicitly (`python3.14`), never bare `python3`. 

Linux: install `cmake`, `qt6-base-dev`, and a Python ≥ 3.10 through your package manager.

## 2. Build the C++ simulator

```bash
cd "-../NeTrainSim"
make mac    # macOS
# make linux  # Linux
cd -
```

Confirm the binary exists before going on — nothing else works without it:

```bash
ls ../NeTrainSim/build-mac/src/NeTrainSimConsole/NeTrainSim
```

> **Build in place.** The binary embeds an absolute `rpath` to
> `libNeTrainSimCore.dylib` at build time, so moving a build tree — or cloning one — makes
> it abort at startup with `Library not loaded`. If you relocate the checkout, delete the
> build directory and rebuild.

## 3. Create the Python environment

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
or use uv (recommended):
```bash
uv venv -p 3.14
source .venv/bin/activate
uv sync
```

`requirements.txt`, `pyproject.toml` and `uv.lock` at the repo root are the dependency files.

## 4. Verify the environment

```bash
python -c "
import sys; sys.path.insert(0,'.')
from rl.train_env import NeTrainSimEnv
from gymnasium.utils.env_checker import check_env
check_env(NeTrainSimEnv()); print('OK')
"
```

This launches the simulator, runs a few steps, and checks the Gymnasium contract. It must
print `OK`. If it fails here, the problem is the build or the data paths — not the RL code.

## 5. Measure the constant-notch baseline

```bash
python rl/run_baselines.py                  # → results/baselines_forward.json
python rl/run_baselines.py --return-trip    # → results/baselines_return.json
```

This drives the train at each fixed notch 1–8 and records trip time and energy.
It is the frontier the learned policy has to beat, and every later figure references it.

## 6. ⏸️ Set the deadline from those numbers — do not skip

Open `rl/train_env.py` and set two constants from the baseline output:

- **`DEADLINE_STEPS`** — currently `9_200`, and **provisional**. It was derived from
  physics alone (the speed limits forbid arriving before ~7,100 s), not from a
  measurement. It **must** sit above the fastest constant notch's trip time. If it does
  not, every episode is late by construction, the pace penalty is permanently active, and
  the agent gets no learnable schedule signal — training will appear to run and teach
  nothing.
  *(Measured on `real_data`: fastest constant notch is 8,015 s forward / 8,064 s return,
  so `9_200` clears the check — see the frontier table in `AGENTS.md`. It is loose, not
  tuned; lowering it toward the ~7,100 s floor is a real choice, and the harder deadline
  you set the closer the task comes to the physical limit.)*
- **`_ENERGY_MAX`** — set to a little above the largest `maxE/step` the baseline reports.
  Too low and every heavy-power moment saturates to the same observation value.
  *(Measured: 1.431 forward n8, 1.386 return n8 — so the current `1.5` stands.)*

## 7. Train

```bash
mkdir -p logs
python rl/train.py 2>&1 | tee logs/train_run_$(date +%Y%m%d_%H%M%S).log
```

Takes hours. Run it inside `tmux` (or `nohup`) so it survives closing the terminal.

**Keep the `| tee`.** `logs/train_run_*.log` is the only source for the training-progress
figure; without it that figure cannot be drawn.

Return trip, if wanted:

```bash
python rl/train_return.py 2>&1 | tee logs/train_return_$(date +%Y%m%d_%H%M%S).log
```

## 8. Evaluate and plot

```bash
python rl/evaluate.py --stochastic                  # → results/notch_profile_stochastic.csv
python rl/evaluate.py --stochastic --return-trip    # → results/return/…
python rl/make_plots.py                             # → results/plots/*.png + *.pdf
python rl/speed_plan.py                             # → results/forward/speed_plan_50m.csv
python rl/speed_plan.py --return-trip               # → results/return/speed_plan_50m.csv
python rl/speed_plan.py --xlsx                      # both trips → results/speed_plan_50m.xlsx (needs openpyxl)
```

**Use `--stochastic`.** The deterministic argmax policy is degenerate across seeds; the
sampled policy is the deployable artifact (see *Known limitations*).

`make_plots.py` skips any figure whose inputs are missing and prints the command that
produces them, so running it early is safe and tells you what is left to do.

---

## Scripts

| File                  | Purpose                                                                          |
|-----------------------|----------------------------------------------------------------------------------|
| `rl/train_env.py`     | Gymnasium env: subprocess bridge, 9-feature observation, reward                  |
| `rl/train.py`         | PPO training. `build_policy()` is shared with evaluation so the two cannot drift |
| `rl/train_return.py`  | Same trainer, reverse trip                                                       |
| `rl/evaluate.py`      | Load a checkpoint, run one episode, export position/speed/notch/energy           |
| `rl/run_baselines.py` | Measure the constant-notch energy/time frontier → JSON                           |
| `rl/make_plots.py`    | The four figures below. Reads every number from a file — no pasted constants     |
| `rl/speed_plan.py`    | An evaluated trip as a speed plan per 50 m (target, drive/coast, speed in/out, clock, grade, curvature) for a driver |
| `rl/reward_theory.py` | Checks the reward's best trip is the cheapest on-time one, mean-action and sampled (not in the default flow) |

Nothing under `results/`, `checkpoints/` or `logs/` is committed — all three are produced
by the commands above.

### Figures

Each answers one question, in the order you would ask them:

| Figure                         | Question it answers                                                                 |
|--------------------------------|-------------------------------------------------------------------------------------|
| `fig_training_progress_<trip>` | **Did training work?** Reward, trip energy, trip time and arrival rate over the run |
| `fig_energy_time_tradeoff`     | **Is the policy good?** The constant-notch frontier with the policy on it           |
| `fig_speed_profile_<trip>`     | **What does it do?** Speed vs limit, chosen notch, and the terrain driving it       |
| `fig_energy_usage_<trip>`      | **Where does the energy go?** Cumulative energy and kWh/km against grade            |

If panel (b) of the training figure does not fall and panel (d) does not rise toward
100 %, the run failed — read that before anything else.

---

## The route and the train

Active dataset: **`real_data/`** in the route-data checkout (`train-routes` repo)

- **Route:** 75.064 km, 1503 nodes / 1502 links (34–66 m per segment)
- **Speed limits:** 1.42 – 21.16 m/s (5 – 76 km/h), **960 distinct values** — a
  near-continuous per-segment profile, not regulatory zones
- **Grades:** −3.49 % … +8.49 %, net elevation **+181.4 m**
- **Curvature:** 0 – 0.40
- **Train:** ER9E electric multiple unit — 3 × 1213 kW motor cars + 3 trailers, 295 t
- **Electrification:** catenary on every link

```
train-routes/
  nodesFile_real_data.dat     1503 nodes (x, y in metres), terminals at 1 and 1503
  linksFile_real_data.dat     1502 links  ← training reads this

  trainsFile_rl.dat           consist + forward path (node 1 → 1503)
  train_return.dat            consist + return path  (node 1503 → 1)
```

> The two trains files are often kept under a `netrainsim_v2/` folder for historical
> reasons; the env looks in both places. Their paths were updated to `1→1503`, so they
> belong to the **active** dataset despite the folder name.

There is no data-generation step — the `.dat` files are the inputs, used as-is.

### Timing floor

The speed limits alone forbid completing the route faster than **~7,100 s**
(`Σ length/limit`; a kinematic pass with EMU acceleration and braking limits agrees at
~7,050 s). Any deadline below that is unreachable. This is why step 6 exists.

---

## Reward, in one block

Per simulated second, summed over each 15-second decision:

```
r = −3.0 · energy_kwh                        # the objective
  − 2.0 · behind_schedule_fraction           # zero when on or ahead of pace
  − 1.0 · overspeed_mps                      # safety net; the sim also caps speed
  + 200   on arrival
  − 1500  on timeout
  − 0.15 · |Δnotch|                          # once per decision, smoothness
```

Three design choices carry most of the weight, each learned the hard way:

- **The observation includes the clock** (`time_frac`, `behind_frac`). The pace penalty
  depends on the step counter, so without it the reward is not Markov in the observation.
- **`discount_factor = 0.9999`.** Episodes are thousands of steps of summed energy. At
  0.99 the agent optimises the next ~100 seconds and learns "finish fast", which burns
  energy.
- **Entropy is annealed to zero.** Held constant, the policy never stopped being uniform
  (entropy pinned at ln 9 for 100 epochs) because the entropy gradient exceeded the
  per-decision advantage gradient.

Actions repeat for **15 simulated seconds**, cutting decisions per episode roughly 15-fold
and making credit assignment tractable.

`rl/reward_theory.py` checks the reward before training rather than by trial. It drives
constant targets (1 % grid), the reference profiles in `rl/reference_profiles.json` and
optionally a checkpoint through the env, as mean-action trips and as PPO-sampled trips
(10 paired seeds at `SIGMA_INIT_A`), stores each trip's reward terms so any weights can be
rescored, and reports tests T1–T7: the reward's best mean-action and sampled trips are on
time and within 1 / 2 kWh of the cheapest on-time trip, the noise cost does not depend on
the mean, there is no trap between the optimum and a mean of 1.10, both views rank the
constants alike, and at the starting mean the reward points toward the optimum; plus the
reward's picks for `W_PACE` from 0 to 20. Output: `results/<trip>/reward_theory.json`
(`--quick` for a 40 s smoke test). (The notch-era version computed a closed-form `w_P*`
threshold for constant notches: 0.44 forward, 0.57 return.)

---

## Reference results — previous dataset, not this one

⚠️ These numbers come from the **superseded** `netrainsim_v2` route (74.89 km, four speed
zones, +346.6 m climb). The active `real_data` route is slower and differently graded, so
these do **not** transfer. They are kept only as an indication of what the method achieved
before; the real target is whatever step 5 measures.

| policy                       | trip time (s)   | energy (kWh)     |
|------------------------------|-----------------|------------------|
| constant N8                  | 5,602           | 862.4            |
| constant N3 *(eco, on-time)* | 6,442           | 788.6            |
| constant N2                  | 8,492 *(late)*  | 758.4            |
| **RL (w_P = 2, 5 seeds)**    | **6,203 ± 440** | **819.7 ± 26.7** |

On that route the pace weight `w_P` controlled **schedule reliability, not the energy–time
price**: energy was statistically flat across `w_P ∈ {0,1,2,4,8}` (all p > 0.66) while
on-schedule arrivals rose from 60 % to 100 %. The campaign scripts that produced those
statistics have been removed (see git history for `rl/run_campaign.py`,
`rl/run_experiment.py`, `rl/aggregate_campaign.py`).

## Known limitations

- On the previous route the policy **matched but did not beat** the constant-notch
  frontier. Terrain-aware modulation that goes genuinely below it is the open problem.
- The **deterministic (argmax) policy is unreliable** — high-variance and often degenerate
  across seeds. Only the sampled policy is deployable.
- **Curvature units are unverified.** The GOST curve term assumes degrees of arc
  (R = 1746.4/D); the maximum in the data implies a very gentle minimum radius, which is
  worth confirming with the data provider.
- **The `real_data` speed column may be a measured profile rather than legal limits.** It
  has 960 distinct values on 1502 links. NeTrainSim treats it as a hard cap, so if these
  are speeds a real driver actually reached, the agent can only ever go *slower* — which
  closes off run-ahead-then-coast strategies and narrows what it can learn. Worth
  confirming with whoever supplied the file.

---

## Gotchas

1. **Use `python3.14`, not `python3`.** macOS's default 3.9 cannot import this code.
2. **`-e` takes a value.** `-e true` exports the trajectory CSV; a bare `-e` silently
   defaults to false and writes nothing.
3. **Speeds in `.dat` files are m/s**, not km/h (confirmed in `netlink.cpp`).
4. **At standstill the locomotive applies full adhesion regardless of notch** — original
   NeTrainSim behaviour, so the train cannot be parked mid-route.
5. **`DEADLINE_STEPS` must exceed the fastest constant notch.** Otherwise every episode is
   late and the schedule term teaches nothing.

`AGENTS.md` holds the deeper architecture reference.
