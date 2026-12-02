# ERL-10-15-20-....-95%-actions: 19 discrete actions

One of the three discrete versions on the `discrete-action-space` branch. Setup, the
reward, how to run, and the comparison with the other versions are in
[`../README.md`](../README.md).

## Action space

| Index | Action |
|---|---|
| 0 | coast (no traction) |
| 1–18 | hold at least 10, 15, 20, …, 95 % of the current speed limit (floor rule) |

`TARGET_FRACTIONS` in `rl/train_env.py` defines the table. The target follows the limit
along the route.

- **Observation:** 19 numbers, the 17 shared features plus the previous target and a flag
  that is set when the previous action was coast.
- **Smoothness penalty:** 0.15 per 10 points of target change between decisions; a coast
  counts as a target of 40 %.
- **Entropy bonus:** starts at 0.00265 and falls to 0 at epoch 140.
- **Baselines:** `python rl/run_baselines.py [--return-trip] [targets in %]`. The default
  is 10, 20, …, 90 and 95. `run_all.sh` also measures 75 % forward and 45 % on the
  return.

## Results (floor rule, 29 Nov 2026)

Energy consumed; regeneration not subtracted. Sampled trips use `--seed 0`.

| Trip (deadline) | Test trip (argmax) | Sampled trip | Cheapest on-time constant of these targets |
|---|---|---|---|
| Forward (7,680 s) | 7,057 s · 777.7 kWh | 7,435 s · 822.1 kWh | 75 %: 7,414 s · 779.8 kWh |
| Return (7,560 s) | 7,539 s · 131.0 kWh | 6,595 s · 293.5 kWh | 50 %: 7,380 s · 141.4 kWh |

- **Forward:** the test trip uses 2.1 kWh less than the 75 % trip and arrives 623 s before
  the deadline. Compared with the cheapest on-time constant on a 1 % grid (72 %,
  768.3 kWh), it uses 9.4 kWh more.
- **Return:** the test trip uses 10.4 kWh less than any on-time constant target of this
  action set. It also uses 2.2 kWh less than the cheapest one on a 1 % grid (47 %,
  133.2 kWh); this is the best discrete return.

Outputs are written to `results/forward/` and `results/return/`, `checkpoints/` and
`checkpoints/return/`, and `logs/`. None of these are committed.
