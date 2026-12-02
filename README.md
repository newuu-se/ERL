# ERL: discrete action spaces

Reinforcement learning for energy-efficient driving of an electric train. Every 15 seconds
a PPO agent (Tianshou) either coasts or picks a **target speed as a share of the current
speed limit**. The goal is the least energy while still arriving by the deadline on the
74.9 km Tashkent–Khodjikent route. The train is simulated second by second in
**NeTrainSim**, a C++ train simulator that Python drives over a JSON pipe.

This branch holds the three discrete versions side by side. The continuous version, where
the action is one number instead of a table of targets, is on branch
`continuous-action-floor`.

## What is in this branch

| Folder | Actions | Targets (% of the current limit) | Observation | Initial entropy bonus |
|---|---|---|---|---|
| `ERL-7-actions/` | 7 | coast, 50, 60, 70, 80, 90, 100 | 24 numbers | 0.004 |
| `ERL-10-15-20-....-95%-actions/` | 19 | coast, 10–95 in 5 % steps | 19 numbers | 0.00265 |
| `ERL-10-11-....-95%-actions/` | 87 | coast, 10–95 in 1 % steps | 19 numbers | 0.00175 |

`run_all.sh` runs the baselines, training and evaluations of all three folders, one after
another.

Each folder is a complete copy of the RL code (`rl/`, dependency files, `.envexample`) and
runs on its own. The copies differ only in the action table and the parts that depend on
it: the previous-action part of the observation, the smoothness penalty and the entropy
bonus. Each folder's own README gives its details and results.

**History.** The commit "All three discrete action spaces … speed-target rule" holds the
earlier versions, in which the train also braked down to its target. The latest commit
switches all three to the floor rule described below.

---

## How it works

```
  rl/train.py               rl/train_env.py                 NeTrainSim (C++)
 ┌─────────────────┐      ┌────────────────────┐         ┌────────────────────┐
 │ PPO: coast or a │─────>│ Gymnasium env:     │─stdin──>│ one train,         │
 │ target % of the │      │ JSON bridge, floor │  JSON   │ one second of      │
 │ limit, every 15s│<─────│ rule, reward       │<─stdout─│ physics per call   │
 └─────────────────┘      └────────────────────┘  JSON   └────────────────────┘
```

- **Decisions.** The env repeats each action for 15 one-second simulator steps, so a trip
  takes about 500 decisions. Training runs 8 simulators in parallel.
- **Floor rule** (`RL_TARGET_SEMANTICS=floor`). The target, as a share of the current
  limit, is a *minimum* speed. Below it the train drives up to it. When the train is
  faster than the target by more than 0.01 m/s, it coasts instead of braking, so it rolls
  on downhill. The simulator still brakes for lower limits ahead and for stations. The
  target follows the limit, re-read every second.
  - The other setting, `target`, also service-brakes down to the target. It is the code
    default and was used by the earlier versions.
- **Observation.** 17 numbers about the train and the route, plus the previous action:
  - speed, position, grade, curvature, energy used in the last second, and the speed
    limit;
  - time used and distance behind the pace line, then acceleration and notch;
  - the grade ahead (3 values), the lowest limit ahead (3 values) and the distance to the
    next stop.
- **Reward.** Counted per simulated second and summed over each decision. The values are
  from `.envexample`:

  ```
  r = − 3.0 × energy consumed this second (kWh)    regenerated energy is not credited
      − 1.0 × speed over the limit (m/s)            safety net; the simulator caps speed
      − 5000 once when the train becomes late, then − 5 per late second
      − 0   × distance behind the pace line         pace penalty, off (RL_W_PACE=0)
    + 200 on arrival, and + 2000 more if by the deadline
    − 1500 if the trip times out at 2 × the deadline (this ends the episode)
    − 0.15 × change of target between decisions    smoothness; see each folder's README
  ```

  The on-time bonus is the same however early the train arrives, so the agent gains
  nothing by burning energy to arrive sooner.
- **Deadline.** The timetable allows 7,980 s forward (2 h 13 min) and 7,860 s for the
  return (2 h 11 min). The train must arrive 300 s before that, so the deadlines are
  **7,680 s** and **7,560 s**.
- **Training:**
  - **PPO setup:** an update after every 8 whole trips, each batch reused 4 times,
    discount 0.9999.
  - **Entropy bonus:** falls linearly to 0 at epoch 140.
  - **Advantage** (`RL_ADVANTAGE=batch`): each decision's return-to-go minus the mean
    return-to-go of the other 7 trips at the same decision number. The critic is still
    trained, but it is not used for the advantage.
  - **Stopping:** at least 140 epochs, then stop after 50 epochs without a better test
    reward; at most 500.
  - **Checkpoints:** each epoch ends with one argmax test trip, and the best is saved as
    `checkpoints/policy_best.pth` (`checkpoints/return/` for the return trip).

---

## Setup

### 1. Get the simulator, the route data and this branch

```bash
git clone -b interactive-mode-speed https://github.com/newuu-se/NeTrainSim
git clone https://github.com/newuu-se/train-routes
git clone -b discrete-action-space https://github.com/newuu-se/ERL
```

The simulator must be the `interactive-mode-speed` branch: it understands the target-speed
and coast commands. The route files are in `train-routes/tash-khodji/netrainsim_v2/`:

| File | Contents |
|---|---|
| `nodesFile_24_stations.dat` | 1,500 nodes, 24 of them stations |
| `linksFile_v2_clean.dat` | 50 m links: speed limit, grade, curvature |
| `trainsFile.dat` | the train and the forward path (node 1 → 1499) |
| `trainsFile_return.dat` | the same train, return path (node 1499 → 1) |

### 2. Build the simulator (macOS)

```bash
brew install cmake qt uv
cmake -S NeTrainSim -B NeTrainSim/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(brew --prefix qt)"
cmake --build NeTrainSim/build -j
ls NeTrainSim/build/src/NeTrainSimConsole/NeTrainSim
```

The last line checks the binary that `NETRAINSIM_BIN` must point to.

- **Linux:** install cmake, qt6-base-dev and uv, then run the same two cmake commands.
- **Build in place:** the binary stores an absolute path to its library. A moved or copied
  build stops at startup with `Library not loaded`; rebuild it instead.

### 3. Python environment (Python 3.14)

In each folder:

```bash
cd ERL/ERL-7-actions
uv sync          # creates .venv from uv.lock
```

To share one environment, run `uv sync` in `ERL-7-actions` only, then run
`ln -s ../ERL-7-actions/.venv .venv` in each of the other two folders.

Without uv, use `python3.14 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
macOS's own `python3` is too old.

### 4. Settings: a `.env` in each folder

```bash
cp .envexample .env
```

- **Paths:** set the six at the top (`NETRAINSIM_BIN`, `NETRAINSIM_OUTPUT_DIR`,
  `NODE_FILE`, `LINK_FILE`, `TRAIN_FILE`, `TRAIN_RETURN_FILE`) to the files above.
- **Comparison only:** `DRIVER_*` and `REAL_SPEED_LINK_FILE` are used by
  `compare_driver.py` and nothing else.
- **Keep the `RL_*` lines.** Without them the code falls back to older defaults: the
  `target` rule, a pace penalty of 2 and the critic-based GAE advantage. Those are not the
  settings of the runs reported here.

### 5. Check it

```bash
source .venv/bin/activate
python -c "from rl.train_env import NeTrainSimEnv; from gymnasium.utils.env_checker import check_env; check_env(NeTrainSimEnv()); print('OK')"
```

It must print `OK`. If it fails, the problem is the simulator build or a path in `.env`.

---

## Running

### All three folders at once

From the branch root:

```bash
caffeinate -i bash run_all.sh 2>&1 | tee run_all.log
```

`caffeinate` keeps a Mac awake. To only print the steps:

```bash
DRY_RUN=1 bash run_all.sh
```

For each folder in turn it runs the forward and return baselines, the forward and return
training, then four evaluations.
- **Restarting:** steps already done are skipped (`baselines.json` or `policy_final.pth`
  present), so it can be started again after an interruption.
- **Running training:** if a `python rl/train.py` is already running, it waits for it
  first.

### One folder by hand

Run these inside the folder, with `.venv` active:

```bash
python rl/run_baselines.py                    # constant targets, forward → results/forward/baselines.json
python rl/run_baselines.py --return-trip      #                    return → results/return/baselines.json
mkdir -p logs
python rl/train.py 2>&1 | tee logs/train_run_$(date +%Y%m%d_%H%M%S).log
python rl/train_return.py 2>&1 | tee logs/train_return_$(date +%Y%m%d_%H%M%S).log
python rl/evaluate.py                         # argmax trip → results/forward/action_profile.csv + eval_summary.json
python rl/evaluate.py --stochastic --seed 0   # one sampled trip → *_stochastic.csv / .json
python rl/evaluate.py --return-trip           # the same for the return (and --return-trip --stochastic --seed 0)
python rl/make_plots.py                       # charts → results/<trip>/plots/*.png + .pdf
python rl/compare_driver.py                   # against NeTrainSim's own driver and the other folders (--return-trip too)
```

- **Keep the `| tee`:** `make_plots.py` reads the training curves from `logs/`.
- **Old checkpoints:** a training run refuses a `checkpoints/` folder that still holds
  `.pth` files, so move old ones away first.
- **Run settings:** each run writes its settings to `run_config.json` next to its
  checkpoints.
- **Not committed:** `results/`, `checkpoints/` and `logs/`.
- **Changed route, train or timetable:** re-run the baselines first. At least one constant
  target must arrive by the deadline; otherwise every trip is late and the agent learns
  nothing useful.

## Scripts (the same in each folder)

| File | Purpose |
|---|---|
| `rl/train_env.py` | Gymnasium env: simulator bridge, action table, floor rule, observation, reward |
| `rl/train.py` | PPO training for the forward trip, including the batch advantage |
| `rl/train_return.py` | The same for the return trip |
| `rl/evaluate.py` | Runs one trip with a checkpoint and writes the per-second profile and a summary |
| `rl/run_baselines.py` | Constant-target trips: the energy/time frontier to beat |
| `rl/make_plots.py` | Training curves and trip charts, one chart per image |
| `rl/compare_driver.py` | Speed and energy against NeTrainSim's driver, the other folders and, forward only, the recorded real speed |
| `rl/reward_theory.py` | Checks the reward against constant targets (not needed for a normal run) |

`AGENTS.md` in each folder is a longer technical reference written for coding agents.
Parts of it still describe older versions; where it disagrees with the code or these
READMEs, the code is right.

---

## The route and the train

- **Route:** Tashkent–Khodjikent, 74.89 km, 1,498 links of 50 m, 24 stations including
  both ends.
- **Speed limits:** 40, 60, 70 or 80 km/h.
- **Grade:** −2.70 % to +4.09 % in the forward direction.
  - The forward trip climbs a net 346.5 m, so the return runs mostly downhill and needs
    far less energy.
- **Curvature:** 0 to 0.54 %. This is 100 ÷ radius in m, so the tightest curve is about
  185 m.
- **Train:** ER9E electric multiple unit, 295 t.
  - 3 motor cars of 1,213 kW and 60 t each.
  - 3 trailers: 2 of 39 t and 1 of 37 t.

## Results (floor rule, runs of 29 Nov 2026)

- **Energy:** energy consumed; regenerated energy is not subtracted.
- **Deadlines:** 7,680 s forward and 7,560 s for the return.
- **Test trip:** the argmax trip each checkpoint is judged by. For the continuous model it
  is the mean-action trip.
- **Sampled:** one trip drawn from the policy (`--seed 0`).

| Model | Forward test trip | Forward sampled | Return test trip | Return sampled |
|---|---|---|---|---|
| 7 actions | 7,637 s · 757.2 kWh | 7,314 s · 848.1 kWh | 7,380 s · 141.4 kWh | 6,317 s · 355.5 kWh |
| 19 actions | 7,057 s · 777.7 kWh | 7,435 s · 822.1 kWh | 7,539 s · 131.0 kWh | 6,595 s · 293.5 kWh |
| 87 actions | 7,660 s · 768.3 kWh | 7,855 s · 817.7 kWh (175 s late) | 7,316 s · 162.5 kWh | 6,626 s · 275.2 kWh |
| Cheapest on-time constant target (1 % steps) | 72 %: 7,660 s · 768.3 kWh | | 47 %: 7,546 s · 133.2 kWh | |
| Continuous, branch `continuous-action-floor` | 7,656 s · 702.7 kWh | 7,650 s · 713.1 kWh | 7,556 s · 131.2 kWh | 7,490 s · 133.0 kWh |

- **Best discrete results:** the best test trips beat the cheapest on-time constant target
  by 11.1 kWh forward (7 actions) and 2.2 kWh on the return (19 actions). The continuous
  model does better forward, at 702.7 kWh.
- **Two test trips are a single constant target:** the 7-action return (50 %) and the
  87-action forward (72 %). Those policies settled on one target for the whole trip.
- **Sampled trips:** these cost 44–214 kWh more than the test trips. The discrete policies
  were still far from certain when their checkpoints were saved.

## Known limitations

- **The checkpoint is chosen on one argmax test trip per epoch.** In these runs that trip
  was often late or timed out while the sampled training trips kept improving. So
  `policy_best.pth` came from early epochs and may not be the best policy.
- **The batch advantage gives no signal when all 8 trips of an update are identical.**
  This happens once a discrete policy settles on one action everywhere.
- **A test trip is not what the policy does when sampled.** Compare both columns before
  quoting a result.
- **One training run per model and trip.** No repeat with other seeds yet.
