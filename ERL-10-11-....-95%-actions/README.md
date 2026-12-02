# ERL-10-11-....-95%-actions: 87 discrete actions

One of the three discrete versions on the `discrete-action-space` branch. Setup, the
reward, how to run, and the comparison with the other versions are in
[`../README.md`](../README.md).

## Action space

| Index | Action |
|---|---|
| 0 | coast (no traction) |
| 1–86 | hold at least 10, 11, 12, …, 95 % of the current speed limit (floor rule) |

`TARGET_FRACTIONS` in `rl/train_env.py` defines the table. The target follows the limit
along the route.

- **Observation:** 19 numbers, the 17 shared features plus the previous target and a flag
  that is set when the previous action was coast.
- **Smoothness penalty:** 0.15 per 10 points of target change between decisions; a coast
  counts as a target of 40 %.
- **Entropy bonus:** starts at 0.00175 and falls to 0 at epoch 140.
- **Baselines:** `python rl/run_baselines.py [--return-trip] [targets in %]`. The default
  is 10, 20, …, 90 and 95. `run_all.sh` also measures 71–75 % forward and 45–49 % on the
  return.

## Results (floor rule, 29 Nov 2026)

Energy consumed; regeneration not subtracted. Sampled trips use `--seed 0`.

| Trip (deadline) | Test trip (argmax) | Sampled trip | Cheapest on-time constant of these targets |
|---|---|---|---|
| Forward (7,680 s) | 7,660 s · 768.3 kWh | 7,855 s · 817.7 kWh (175 s late) | 72 %: 7,660 s · 768.3 kWh |
| Return (7,560 s) | 7,316 s · 162.5 kWh | 6,626 s · 275.2 kWh | 47 %: 7,546 s · 133.2 kWh |

- **Forward:** the test trip is exactly the constant 72 % trip, so the policy settled on
  one target.
- **Return:** the test trip uses 29.3 kWh more than the constant 47 % trip.

Outputs are written to `results/forward/` and `results/return/`, `checkpoints/` and
`checkpoints/return/`, and `logs/`. None of these are committed.
