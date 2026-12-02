# ERL-7-actions: 7 discrete actions

One of the three discrete versions on the `discrete-action-space` branch. Setup, the
reward, how to run, and the comparison with the other versions are in
[`../README.md`](../README.md).

## Action space

| Index | Action |
|---|---|
| 0 | coast (no traction) |
| 1–6 | hold at least 50, 60, 70, 80, 90 or 100 % of the current speed limit (floor rule) |

`TARGET_FRACTIONS` in `rl/train_env.py` defines the table. The target follows the limit
along the route.

- **Observation:** 24 numbers, the 17 shared features plus the previous action as a
  one-hot of 7.
- **Smoothness penalty:** 0.15 per step of the action index between decisions. One step
  is 10 % of the limit, and coast → 50 % counts as one step.
- **Entropy bonus:** starts at 0.004 and falls to 0 at epoch 140.
- **Baselines:** `python rl/run_baselines.py [--return-trip] [action indices]`. The
  default is all six targets (indices 1–6).

## Results (floor rule, 29 Nov 2026)

Energy consumed; regeneration not subtracted. Sampled trips use `--seed 0`.

| Trip (deadline) | Test trip (argmax) | Sampled trip | Cheapest on-time constant of these targets |
|---|---|---|---|
| Forward (7,680 s) | 7,637 s · 757.2 kWh | 7,314 s · 848.1 kWh | 80 %: 7,073 s · 805.2 kWh |
| Return (7,560 s) | 7,380 s · 141.4 kWh | 6,317 s · 355.5 kWh | 50 %: 7,380 s · 141.4 kWh |

- **Forward:** the test trip uses 48 kWh less than any on-time constant target of this
  action set. It also uses 11.1 kWh less than the cheapest on-time constant on a 1 % grid
  (72 %, 768.3 kWh).
- **Return:** the test trip is exactly the constant 50 % trip, so the policy settled on
  one target.

Outputs are written to `results/forward/` and `results/return/`, `checkpoints/` and
`checkpoints/return/`, and `logs/`. None of these are committed.
