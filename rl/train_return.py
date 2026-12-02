"""
PPO training for the RETURN trip — Ho'jakent → Toshkent (path 1503→1,
netrainsim_v2/train_return.dat in the route-data checkout).

Identical pipeline/hyperparameters to rl/train.py (shared run_training); only
the trains file and the checkpoint directory differ:
  checkpoints → checkpoints/return/
  evaluation  → python rl/evaluate.py --return-trip   (→ results/return/)

The return trip is downhill and has its own deadline, DEADLINE_STEPS["return"]
in rl/train_env.py (RL_SCHEDULE_RETURN_S minus RL_ARRIVAL_MARGIN_S in .env).
Measure its constant-target frontier with rl/run_baselines.py --return-trip.

Run:
    source .venv/bin/activate
    python rl/train_return.py 2>&1 | tee logs/train_return_<ts>.log
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl.train_env import NeTrainSimEnv, TRAINS_FILE_RETURN
from rl.train import run_training

CHECKPOINT_DIR_RETURN = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints", "return"
)


def make_return_env():
    return NeTrainSimEnv(trains_file=TRAINS_FILE_RETURN)


def main():
    run_training(
        make_env_fn=make_return_env,
        checkpoint_dir=CHECKPOINT_DIR_RETURN,
        trip_label="B→A return (Ho'jakent→Toshkent, path 1503→1)",
    )


if __name__ == "__main__":
    main()
