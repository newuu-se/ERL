#!/bin/bash
# Runs the discrete-actions-floor baselines, trainings and evaluations one after another:
# 7 actions (return), then 19 and 87 actions (baselines, forward, return), then the
# evaluations of each model. Steps already done are skipped (baselines.json or
# policy_final.pth present), so the script can be started again after an interruption.
# It first waits for a forward training (python rl/train.py) that is already running.
#
#   caffeinate -i bash run_all.sh 2>&1 | tee run_all.log      (from discrete-actions-floor)
#   DRY_RUN=1 bash run_all.sh                                  (print the steps only)

TOP="$(cd "$(dirname "$0")" && pwd)"
DRY="${DRY_RUN:-0}"
stamp() { date +%Y%m%d_%H%M%S; }
say() { echo; echo "=== $(date '+%H:%M') $*"; }
run() { if [ "$DRY" = 1 ]; then echo "    would run: $*"; else "$@"; fi; }

if [ "$DRY" != 1 ]; then
  while pgrep -f "python rl/train.py" >/dev/null; do
    echo "$(date '+%H:%M') waiting for the forward training already running..."
    sleep 60
  done
fi

model() {  # <folder> <forward baseline targets> <return baseline targets>
  local dir="$1" fwd="$2" ret="$3"
  cd "$TOP/$dir" || { echo "missing $TOP/$dir"; return; }
  source .venv/bin/activate
  if [ ! -f results/forward/baselines.json ]; then
    say "$dir: forward baselines"; run python rl/run_baselines.py $fwd
  fi
  if [ ! -f results/return/baselines.json ]; then
    say "$dir: return baselines"; run python rl/run_baselines.py --return-trip $ret
  fi
  if [ ! -f checkpoints/policy_final.pth ]; then
    say "$dir: forward training"
    if [ "$DRY" = 1 ]; then echo "    would run: python rl/train.py | tee logs/train_run_<time>.log"
    else python rl/train.py 2>&1 | tee "logs/train_run_$(stamp).log"; fi
  fi
  if [ ! -f checkpoints/return/policy_final.pth ]; then
    say "$dir: return training"
    if [ "$DRY" = 1 ]; then echo "    would run: python rl/train_return.py | tee logs/train_return_<time>.log"
    else python rl/train_return.py 2>&1 | tee "logs/train_return_$(stamp).log"; fi
  fi
  say "$dir: evaluations"
  run python rl/evaluate.py
  run python rl/evaluate.py --stochastic --seed 0
  run python rl/evaluate.py --return-trip
  run python rl/evaluate.py --return-trip --stochastic --seed 0
  deactivate
}

model "ERL-7-actions" "" ""
model "ERL-10-15-20-....-95%-actions" "10 20 30 40 50 60 70 75 80 90 95" "10 20 30 40 45 50 60 70 80 90 95"
model "ERL-10-11-....-95%-actions" "10 20 30 40 50 60 70 71 72 73 74 75 80 90 95" "10 20 30 40 45 46 47 48 49 50 60 70 80 90 95"
say "all done"
