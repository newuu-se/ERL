# Rail Energy-Saving RL Model Training

Trains and publishes a reinforcement learning (RL) model that suggests target speeds to the driver of an electric train, so that the train uses less energy and still arrives on time. Training runs on the 74.9 km Tashkent–Khodjikent line in [UzRailSim-Interactive](https://github.com/newuu-se/uzrail-interactive-simulator). The trained policies are published as GitHub Releases; [erl-inference-server](https://github.com/newuu-se/erl-inference-server) serves them, and this repository does not.

## What it does

- **Target speed every 15 seconds**: the model gives one number, the target speed as a share of the current speed limit, or tells the driver to coast.
- **Least energy by the deadline**: the reward charges for energy used and penalizes a late arrival, so the model learns where to drive and where to coast.
- **Both directions**: one policy for Tashkent → Khodjikent and one for the return.
- **Result**: forward, 8.5 % less energy than the best constant target speed that still arrives on time (see [Results](#results-floor-rule-run-of-29-nov-2026)).
- **Speed plan for drivers**: a trained trip can be exported as a speed plan per 50 m of track (CSV or Excel).

Training uses PPO from [Tianshou](https://github.com/thu-ml/tianshou); Python drives the simulator one second at a time over a JSON pipe.

---

## How it works

```
  rl/train.py               rl/train_env.py                 NeTrainSim (C++)
 ┌─────────────────┐      ┌────────────────────┐         ┌────────────────────┐
 │ PPO: one number │─────>│ Gymnasium env:     │─stdin──>│ one train,         │
 │ a in [0, 1],    │      │ JSON bridge, floor │  JSON   │ one second of      │
 │ every 15 s      │<─────│ rule, reward       │<─stdout─│ physics per call   │
 └─────────────────┘      └────────────────────┘  JSON   └────────────────────┘
```

- **Action.** `a` in [0, 1] is the target as a fraction of the current limit.
  - Below 0.1 the train coasts (`COAST_BELOW` in `rl/train_env.py`). So the choice is
    coast, or any target from 10 to 100 % of the limit.
  - The policy is a Gaussian. Its raw output is clipped to [−1, 1] and mapped to
    a = (raw + 1) / 2.
  - Test trips and `evaluate.py` use the policy's mean; `--stochastic` samples instead.
- **Starting point.**
  - **Sampling std:** starts at 0.02 in `a` (`RL_SIGMA_INIT_A`). With Tianshou's default
    (0.5 in `a`), every sampled trip was late whatever the mean.
  - **Mean:** starts at the same value in every state: 0.85 forward and 0.75 on the
    return (`RL_MU_INIT_A_FORWARD`, `RL_MU_INIT_A_RETURN`). That is on the on-time side
    of the cheapest on-time constants (0.72 and 0.47), and training pulls it down from
    there.
- **Decisions.** The env repeats each action for 15 one-second simulator steps, so a trip
  takes about 500 decisions. Training runs 8 simulators in parallel.
- **Floor rule** (`RL_TARGET_SEMANTICS=floor`). The target is a *minimum* speed. Below it
  the train drives up to it. When the train is faster than the target by more than
  0.01 m/s, it coasts instead of braking, so it rolls on downhill. The simulator still
  brakes for lower limits ahead and for stations. The target follows the limit, re-read
  every second.
  - The other setting, `target`, also service-brakes down to the target. It is the code
    default and was used by the first continuous run.
- **Observation.** 19 numbers about the train and the route, plus the previous action:
  - speed, position, grade, curvature, energy used in the last second, and the speed
    limit;
  - time used and distance behind the pace line, then acceleration and notch;
  - the grade ahead (3 values), the lowest limit ahead (3 values) and the distance to the
    next stop;
  - the previous target, and a flag set when the previous action was coast.
- **Reward.** Counted per simulated second and summed over each decision. The values are
  from `.envexample`:

  ```
  r = − 3.0 × energy consumed this second (kWh)    regenerated energy is not credited
      − 1.0 × speed over the limit (m/s)            safety net; the simulator caps speed
      − 5000 once when the train becomes late, then − 5 per late second
      − 0   × distance behind the pace line         pace penalty, off (RL_W_PACE=0)
    + 200 on arrival, and + 2000 more if by the deadline
    − 1500 if the trip times out at 2 × the deadline (this ends the episode)
    − 0.15 per 10 points of target change between decisions    smoothness; coast counts as 0 %
  ```

  The on-time bonus is the same however early the train arrives, so the agent gains
  nothing by burning energy to arrive sooner. With the pace penalty at 20, the reward
  preferred trips 17–19 kWh above the cheapest on-time one, which is why it is now off.
- **Deadline.** The timetable allows 7,980 s forward (2 h 13 min) and 7,860 s for the
  return (2 h 11 min). The train must arrive 300 s before that, so the deadlines are
  **7,680 s** and **7,560 s**.
- **Training:**
  - **PPO setup:** an update after every 8 whole trips, each batch reused 4 times,
    discount 0.9999.
  - **Entropy bonus:** starts at 0.0112 and falls linearly to 0 at epoch 140.
  - **Stopping:** at least 140 epochs, then stop after 50 epochs without a better test
    reward; at most 500.
  - **Checkpoints:** each epoch ends with one mean-action test trip, and the best is saved
    as `checkpoints/policy_best.pth` (`checkpoints/return/` for the return trip).
- **Advantage** (`RL_ADVANTAGE=batch`, `BatchBaselinePPO` in `rl/train.py`):
  - **What it is:** each decision's return-to-go minus the mean return-to-go of the other
    7 trips at the same decision number. The critic is still trained, but it is not used
    for the advantage.
  - **Why:** we measured 64 sampled trips per checkpoint. The critic-based GAE advantage
    (`gae`, Tianshou's default) pointed the wrong way at 3 of 4 checkpoints; `batch`
    pointed the right way at all 4.
- **Training trace** (optional). Set `RL_TRACE_DIR` and every training and test trip
  writes one CSV, with one row per decision and each reward term.

---

## Setup

### 1. Get the simulator, the route data and this branch

```bash
git clone https://github.com/newuu-se/uzrail-interactive-simulator NeTrainSim
git clone https://github.com/newuu-se/uzrail-route-data
git clone https://github.com/newuu-se/uzrail-energy-saving-rl-model
```

The simulator is UzRailSim-Interactive, a modified NeTrainSim that understands the
target-speed and coast commands; the original NeTrainSim does not. The route files are in `uzrail-route-data/tash-khodji/netrainsim_v2/`:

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

- **Linux:** install cmake, qt6-base-dev and uv, then run the same two cmake commands, or
  use the prebuilt binary from the simulator's
  [releases](https://github.com/newuu-se/uzrail-interactive-simulator/releases).
- **Build in place:** the binary stores an absolute path to its library. A moved or copied
  build stops at startup with `Library not loaded`; rebuild it instead.

### 3. Python environment (Python 3.14)

```bash
cd uzrail-energy-saving-rl-model
uv sync          # creates .venv from uv.lock
```

Without uv, use `python3.14 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
macOS's own `python3` is too old.

### 4. Settings: `.env`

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

Run these with `.venv` active:

```bash
python rl/run_baselines.py                    # constant targets 10-100 %, forward → results/forward/baselines.json
python rl/run_baselines.py --return-trip      #                            return → results/return/baselines.json
python rl/run_baselines.py 71 72 73           # any targets, in % of the limit
mkdir -p logs
python rl/train.py 2>&1 | tee logs/train_run_$(date +%Y%m%d_%H%M%S).log
python rl/train_return.py 2>&1 | tee logs/train_return_$(date +%Y%m%d_%H%M%S).log
python rl/evaluate.py                         # mean-action trip → results/forward/action_profile.csv + eval_summary.json
python rl/evaluate.py --stochastic --seed 0   # one sampled trip → *_stochastic.csv / .json
python rl/evaluate.py --return-trip           # the same for the return (and --return-trip --stochastic --seed 0)
python rl/make_plots.py                       # charts → results/<trip>/plots/*.png + .pdf
python rl/compare_driver.py                   # against NeTrainSim's own driver (--return-trip too)
python rl/speed_plan.py                       # the forward trip as a plan per 50 m → results/forward/speed_plan_50m.csv
python rl/speed_plan.py --return-trip         # → results/return/speed_plan_50m.csv
python rl/speed_plan.py --xlsx                # both trips → results/speed_plan_50m.xlsx (needs: pip install openpyxl)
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

### Speed plan for a driver

`rl/speed_plan.py` turns the evaluated mean-action trip (`action_profile.csv`) into one row
per 50 m of track. The mean trip is the plan to follow; `--stochastic` uses the sampled
trip instead. `--bin` changes the 50 m.

- **CSV columns:** `from_m`, `to_m`, `clock_in`, `time_in_s`, `limit_kmh`, `target_pct`,
  `target_kmh`, `mode` (drive or coast), `speed_in_kmh`, `speed_out_kmh`, `stop`,
  `energy_kwh`, `grade_perc`, `curvature_perc`.
- **Excel workbook** (`--xlsx`): sheets Forward and Return, with these columns:
  - Time and Distance;
  - Speed limit, the model's chosen speed, Energy spent, Train speed and Drive / coast;
  - Grade (%) and Curvature (%).

  A Total row sums the energy.
- **Energy:** energy consumed, without regeneration, so the totals equal the evaluation's
  `energy_consumed_kwh`.
- **Grade and curvature:** come from the links file and are length-weighted over each
  50 m. Grade is in the direction of travel (+ uphill); curvature is 100 ÷ radius in m.

## Scripts

| File | Purpose |
|---|---|
| `rl/train_env.py` | Gymnasium env: simulator bridge, continuous action, floor rule, observation, reward |
| `rl/train.py` | PPO training for the forward trip: Gaussian policy, starting point, batch advantage |
| `rl/train_return.py` | The same for the return trip |
| `rl/evaluate.py` | Runs one trip with a checkpoint (mean action, or `--stochastic`) and writes the per-second profile and a summary |
| `rl/run_baselines.py` | Constant-target trips: the energy/time frontier to beat |
| `rl/make_plots.py` | Training curves and trip charts, one chart per image |
| `rl/compare_driver.py` | Speed and energy against NeTrainSim's driver and, forward only, the recorded real speed |
| `rl/speed_plan.py` | An evaluated trip as a speed plan per 50 m for a driver (CSV, or Excel with `--xlsx`) |
| `rl/reward_theory.py` | Checks the reward before training (see below) |
| `rl/reference_profiles.json` | The cheapest on-time speed profiles found by a local search over about 3,000 simulator trips; `reward_theory.py` scores them alongside constant targets |

`rl/reward_theory.py` drives the following through the env, as mean-action trips and as
sampled trips (10 paired seeds):
- constant targets on a 1 % grid;
- the reference profiles;
- optionally a checkpoint.

It then checks that the reward's best trip is on time and within 1–2 kWh of the cheapest
on-time trip. It writes `results/<trip>/reward_theory.json`; `--quick` gives a 40 s smoke
test.

`AGENTS.md` is a longer technical reference written for coding agents. Parts of it still
describe older versions; where it disagrees with the code or this README, the code is
right.

## Published policies

Trained policies are not committed. They are published as assets of GitHub Releases
tagged `policy-vX.Y.Z`, so they stay apart from code releases. The inference server
([newuu-se/erl-inference-server](https://github.com/newuu-se/erl-inference-server))
downloads them when its Docker image is built:

```
https://github.com/newuu-se/uzrail-energy-saving-rl-model/releases/download/policy-v1.0.0/erl-policies.tar.gz
```

The asset `erl-policies.tar.gz` contains these files:

```
policies/
  forward/policy.pth          Tashkent → Khodjikent
  forward/run_config.json
  return/policy.pth           Khodjikent → Tashkent
  return/run_config.json
```

**Loading contract:**
- **`policy.pth`:** the `policy_best.pth` that `rl/train.py` or `rl/train_return.py`
  writes. It is a `torch.save` state dict and loads with `weights_only=True`. The actor
  keys start with `policy.actor.` or `actor.` and include `sigma_param`. The actor is
  Tianshou 2.0.1's
  `ContinuousActorProbabilistic(preprocess_net=Net(state_shape=(19,), hidden_sizes=[256, 128, 64]), action_shape=(1,), unbounded=True)`.
- **Observation:** the 19 normalized features of `NeTrainSimEnv._state_to_obs`
  (`rl/train_env.py`), in that order.
- **Action:** take the Gaussian mean, clip it to [-1, 1] and map it to a = (x + 1) / 2.
  a is the target speed as a fraction of the speed limit, and a < 0.1 means coast.
  Target semantics: `floor`.
- **`run_config.json`:** the training run's settings. The server reads `deadline_s`
  from it (7680 forward, 7560 return in v1.0.0).

**Versioning:** a new or retrained policy gets a new version (`policy-v1.1.0`, …). An
existing release is never edited or replaced, because the server pins its sha256.

**What decides a release:** `policies/manifest.json`. It holds the `version`, the
`candidate` (a pre-release `policy-vX.Y.Z-rc.N` that holds the asset under test), the
asset's `sha256`, and the release `title` and `notes`. The weights themselves are only in
releases, never in git.

**Cutting a release:**

1. Package the two training runs and upload them as a release candidate:
   ```bash
   scripts/package_policies.sh checkpoints checkpoints/return   # prints the sha256
   gh release create policy-v1.1.0-rc.1 erl-policies.tar.gz --prerelease \
     --title "Policies v1.1.0 rc.1" --notes "Release candidate"
   ```
2. On a branch, update `policies/manifest.json` (version, candidate, sha256, title,
   notes) and open a PR into `develop`. The *Check policies* workflow
   (`scripts/fetch_policies.sh` + `scripts/check_policies.py`) downloads the candidate,
   compares its sha256 and checks the layout and the loading contract. The inference
   server can be tested against the candidate's URL meanwhile.
3. Merge `develop` into `main` through a PR, as a merge commit. *Release policies* then
   checks the candidate again and publishes the same file as `policy-v1.1.0`. A push
   whose version is already released publishes nothing.
4. Pin the new tag and sha256 in the inference server.

If a candidate fails, upload a fixed one as `rc.2` and point the manifest at it.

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

## Results (floor rule, run of 29 Nov 2026)

- **Energy:** energy consumed; regenerated energy is not subtracted. On the mean trips the
  regenerated energy was 23.6 kWh forward and 78.5 kWh on the return.
- **Sampled trips:** use `--seed 0`.

| Trip (deadline) | Mean-action trip (the plan) | Sampled trip | Cheapest on-time constant target (1 % steps) |
|---|---|---|---|
| Forward (7,680 s) | 7,656 s · **702.7 kWh** | 7,650 s · 713.1 kWh | 72 %: 7,660 s · 768.3 kWh |
| Return (7,560 s) | 7,556 s · **131.2 kWh** | 7,490 s · 133.0 kWh | 47 %: 7,546 s · 133.2 kWh |

- **Forward:** 65.6 kWh (8.5 %) less than the cheapest on-time constant target, arriving
  24 s before the deadline. The best discrete test trip used 757.2 kWh (7 actions).
- **Return:** 2.0 kWh less, arriving 4 s before the deadline. The train coasts for 6,493
  of the 7,556 s, so a constant target already does well here.
- **Sampled vs mean:** the sampled trips cost only 1.8–10.4 kWh more than the mean trips,
  so the policy is nearly certain.

## Known limitations

- **One training run per trip.** No repeat with other seeds yet.
- **The return gain is small** (2 kWh), because the return is mostly downhill coasting.
- **Compare only like with like.** Baselines and results under the `target` rule are not
  comparable with the `floor` rule used here: the same constant target costs far more
  under `target` (forward 804.6 vs 768.3 kWh, return 316.4 vs 133.2 kWh for the cheapest
  on-time constants).
