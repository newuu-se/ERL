"""
PPO training on NeTrainSimEnv using Tianshou 2.x.

Improvements over REINFORCE:
  - PPO clips policy updates (stable learning, no entropy collapse)
  - Critic (value network) reduces gradient variance vs pure REINFORCE. Under
    RL_ADVANTAGE=batch (.env of discrete-actions-floor) the policy's baseline is
    instead the other trips of the same update (see ADVANTAGE); the critic still trains.
  - ent_coef keeps exploration alive throughout training (see ENT_COEF)
  - repeat_per_collect reuses each batch of episodes (more efficient)

Reward (defined in train_env.py): minimize trip energy subject to a schedule
deadline — per-step pace penalty when lagging the deadline pace trades off
against energy. discount=0.9999 (near-undiscounted) so the ~6k-step energy sum
is not distorted and arrival/timeout signals reach the early steps.

Run:
    source venv/bin/activate
    python rl/train.py 2>&1 | tee logs/train_run_$(date +%Y%m%d_%H%M%S).log
"""

import json
import os
import random
import sys
import time

import numpy as np
import torch
from tianshou.algorithm import PPO
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, VectorReplayBuffer, to_torch_as
from tianshou.env import SubprocVectorEnv
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl.train_env import (
    NeTrainSimEnv,
    ARRIVAL_BONUS,
    ARRIVAL_MARGIN_S,
    DEADLINE_STEPS,
    LATE_PENALTY,
    ON_TIME_BONUS,
    W_LATE,
    W_ENERGY,
    W_PACE,
    W_OVERSPEED,
    W_SMOOTH,
    TARGET_SEMANTICS,
    FLOOR_BAND_MPS,
    TIMEOUT_PENALTY,
    _envf,
)

# CPU is faster: network is tiny and inference runs one step at a time,
# so GPU kernel-launch overhead exceeds any compute gain.
DEVICE = "cpu"

NUM_TRAIN_ENVS = 8
NUM_TEST_ENVS = 1

HIDDEN_SIZES = [256, 128, 64]
LR = 3e-4
DISCOUNT = 0.9999  # episodes are ~6k steps (1 step = 1 s); this is a near-undiscounted
# min-energy-to-goal problem. At 0.99 terminal signals vanished; at 0.999
# the discounting still distorted the long energy SUM and biased toward
# finishing sooner (= high notch, high energy — a run plateaued at ~965 kWh).
# 0.9999 (effective horizon ~10k > episode) keeps the energy objective
# ~undistorted and the arrival/timeout terminal signals visible.
ENT_COEF = (
    0.00265  # INITIAL value — linearly annealed to 0 by ENT_ANNEAL_END (see train_fn).
)
# 0.004 with 7 actions, scaled by ln 7 / ln 19 so the bonus for a uniform policy
# is the same size with 19 actions (entropy ln 19 = 2.94 instead of ln 7 = 1.95).
# A starting point, not a tuned value.
# A constant coefficient pinned the policy at uniform (run 2026-06-11_1140:
# loss/ent stayed at 2.190 ≈ ln 9 for all 100 epochs; sampled histogram flat
# 29-58 per notch; argmax parked at notch 0 and timed out). The per-decision
# advantage gradient is smaller than the entropy gradient, so exploration
# must taper for the policy to commit.
ENT_ANNEAL_END = int(_envf("RL_ENT_ANNEAL_END", 140))  # epoch at which the entropy
# bonus reaches 0; the epochs after it converge the now-committed policy on the pure
# objective. A fixed epoch, not a share of MAX_EPOCH, since early stopping decides
# how many epochs a run gets.

# Training length (Tianshou's max_epochs and stop_fn, see run_training): up to
# MAX_EPOCH epochs, stopped early once the test reward has not improved for PATIENCE
# epochs. Never before MIN_EPOCH, so the policy has stopped exploring (entropy bonus
# at 0) before it is judged. Each copy and trip therefore trains as long as it needs.
MAX_EPOCH = int(_envf("RL_MAX_EPOCH", 500))
MIN_EPOCH = int(_envf("RL_MIN_EPOCH", ENT_ANNEAL_END))
PATIENCE = int(_envf("RL_PATIENCE", 50))
MIN_DELTA = _envf("RL_MIN_DELTA", 0.0)  # 0: any rise in the test reward counts

EPISODES_PER_COLLECT = NUM_TRAIN_ENVS  # 8 parallel episodes before each update
EPISODES_PER_TEST = 1  # an argmax trip (deterministic_eval): one trip is exact
REPEAT_PER_COLLECT = 4  # PPO reuses each collected batch 4×
BATCH_SIZE = 2048
STEP_PER_EPOCH = 3_000  # env-steps/epoch. With CONTROL_INTERVAL=15 an episode is ~470
# env-steps (not ~7k), so 3k ≈ one 8-episode collect per epoch

# PPO / network architecture — single source of truth, also imported by evaluate.py
# so the eval-time policy can never drift from the trained one.
OBS_SHAPE = NeTrainSimEnv.observation_space.shape  # (19,), see train_env.py
N_ACTIONS = NeTrainSimEnv.action_space.n  # coast + 18 target speeds (10-95 % in 5 % steps)
EPS_CLIP = 0.2  # clip ratio — prevents large destructive updates
VF_COEF = 0.5  # value-loss weight
GAE_LAMBDA = 0.95  # GAE smoothing: the critic's targets always; the policy's advantage
# only under RL_ADVANTAGE=gae (see ADVANTAGE)
MAX_GRAD_NORM = 0.5
ADV_NORM = True  # advantage normalization
REWARD_NORM = True  # ON — at γ=0.9999 returns are large (~-1000) sums; normalizing the
# returns stabilizes the value fn (the prior run diverged with it off)

# The advantage the policy learns from (RL_ADVANTAGE, .env), as in the continuous copy:
#   "gae"   — Tianshou's PPO: GAE(GAE_LAMBDA) from the critic (discrete-actions/).
#   "batch" — each decision's return-to-go (DISCOUNT, no bootstrap) minus the mean
#             return-to-go of the update's OTHER trips at the same decision number
#             (batch_baseline_advantage). The critic's targets (GAE_LAMBDA) and loss
#             (VF_COEF) are unchanged, but its values no longer enter the advantage. It
#             still shares one Adam and the joint gradient clip (MAX_GRAD_NORM) with
#             the actor, so whenever that clip is active its gradient still scales the
#             policy's step.
# Measured 2026-11-29 on the continuous copy (continuous-action/diagnostics): "gae"
# pointed the wrong way at 3 of 4 checkpoints, with one update's signal-to-noise about
# 0.06 while on time; "batch" pointed the right way at all four, 0.6-1.0 while on time.
ADVANTAGE = (os.environ.get("RL_ADVANTAGE") or "gae").strip().lower()
if ADVANTAGE not in ("gae", "batch"):
    raise ValueError(f"RL_ADVANTAGE must be 'gae' or 'batch', got {ADVANTAGE!r}")

CHECKPOINT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints"
)

_train_start = time.time()


def make_env():
    return NeTrainSimEnv()


def set_global_seed(seed: int) -> None:
    """Seed every RNG that affects a run: Python, NumPy (tianshou minibatch
    shuffling), and Torch (policy weight init + action sampling). The vector
    envs are seeded separately in run_training. Same seed → identical run;
    different seeds → the independent replicates the variance study needs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batch_baseline_advantage(rew, end, gamma: float = DISCOUNT) -> np.ndarray:
    """The advantage of RL_ADVANTAGE=batch (see ADVANTAGE): each decision's discounted
    return-to-go minus the mean return-to-go of the OTHER episodes at the same decision
    number. Leaving the episode out keeps the baseline independent of its own actions.

    rew, end: one update's decisions in buffer order, each episode contiguous and
    closed by an end flag. Decisions past the shortest episode's length get 0. There
    some of the other trips have ended, and comparing with their 0 return-to-go (arriving
    on time alone is worth +2,200) was measured to drown the signal (continuous copy:
    signal-to-noise 0.07-0.12 instead of 0.6-1.0)."""
    rew = np.asarray(rew, dtype=np.float64).reshape(-1)
    end = np.asarray(end, dtype=bool).reshape(-1)
    if len(rew) == 0 or len(end) != len(rew) or not end[-1]:
        raise ValueError(
            "batch baseline: the update's decisions must be whole episodes, the last "
            "one closed by an end flag"
        )
    stops = np.flatnonzero(end) + 1
    starts = np.concatenate([[0], stops[:-1]])
    if len(starts) < 2:
        raise ValueError("batch baseline: needs at least 2 episodes per update")
    returns = []
    for s, e in zip(starts, stops):
        g, acc = np.empty(e - s), 0.0
        for k in range(e - s - 1, -1, -1):
            acc = rew[s + k] + gamma * acc
            g[k] = acc
        returns.append(g)
    t_min = min(len(g) for g in returns)
    total = np.sum([g[:t_min] for g in returns], axis=0)
    adv = np.zeros_like(rew)
    for s, g in zip(starts, returns):
        adv[s : s + t_min] = g[:t_min] - (total - g[:t_min]) / (len(returns) - 1)
    return adv


class BatchBaselinePPO(PPO):
    """Tianshou's PPO with the policy's advantage replaced by batch_baseline_advantage
    (RL_ADVANTAGE=batch). The critic's values and targets, its loss, the ratio clipping
    and the per-minibatch advantage normalization are unchanged."""

    def _add_returns_and_advantages(self, batch, buffer, indices):
        batch = super()._add_returns_and_advantages(batch, buffer, indices)
        # A truncated or unfinished episode would need a bootstrap from the critic.
        # This env never truncates and the trainer collects whole episodes, so either
        # means the setup changed.
        if np.any(batch.truncated) or np.isin(indices, buffer.unfinished_index()).any():
            raise ValueError(
                "batch baseline: the update holds a truncated or unfinished episode; "
                "it needs whole episodes (collection_step_num_episodes)"
            )
        end = np.asarray(batch.terminated, dtype=bool)
        # Every episode must start at the route start, or its decision numbers would not
        # line up with the others'. obs[1] is position / route length
        # (train_env._state_to_obs); the first decision is 0 after the reset's one
        # second from standstill. A trip carried over from an earlier collect fails here.
        starts = np.concatenate([[0], np.flatnonzero(end)[:-1] + 1])
        if np.max(np.asarray(batch.obs)[starts, 1]) > 1e-3:
            raise ValueError("batch baseline: an episode in the update does not start at the route start")
        batch.adv = to_torch_as(batch_baseline_advantage(batch.rew, end, self.gamma), batch.v_s)
        return batch


def build_algorithm(device: str = DEVICE) -> PPO:
    """Construct the PPO algorithm (the policy with its actor, the critic and the
    optimizer) from the shared hyperparameters above. Used by both training and
    evaluation so the two can never diverge. Tianshou 2.x splits 0.5.1's PPOPolicy
    in two: the policy (actor + action distribution) and the PPO algorithm (critic,
    optimizer, losses); the networks and hyperparameters are the same."""
    net_actor = Net(state_shape=OBS_SHAPE, hidden_sizes=HIDDEN_SIZES)
    net_critic = Net(state_shape=OBS_SHAPE, hidden_sizes=HIDDEN_SIZES)
    actor = DiscreteActor(
        preprocess_net=net_actor, action_shape=N_ACTIONS, softmax_output=True
    ).to(device)
    critic = DiscreteCritic(preprocess_net=net_critic).to(device)
    policy = DiscreteActorPolicy(
        actor=actor,
        dist_fn=torch.distributions.Categorical,  # the actor outputs probabilities
        # test trips take the most likely action, so the test reward (best checkpoint,
        # early stopping) has no sampling noise; training trips still sample
        deterministic_eval=True,
        action_space=NeTrainSimEnv.action_space,
        observation_space=NeTrainSimEnv.observation_space,
    )
    algorithm_class = BatchBaselinePPO if ADVANTAGE == "batch" else PPO
    return algorithm_class(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=LR),  # one Adam over actor + critic, as before
        gamma=DISCOUNT,
        eps_clip=EPS_CLIP,
        advantage_normalization=ADV_NORM,
        vf_coef=VF_COEF,
        ent_coef=ENT_COEF,
        gae_lambda=GAE_LAMBDA,
        return_scaling=REWARD_NORM,
        max_grad_norm=MAX_GRAD_NORM,
    )


def run_training(
    make_env_fn=make_env,
    checkpoint_dir: str = CHECKPOINT_DIR,
    trip_label: str = "A→B (Toshkent→Ho'jakent)",
    seed: int | None = None,
    max_epoch: int = MAX_EPOCH,
    ent_anneal_end: int | None = None,
    constant_entropy: bool = False,
    save_every: int = 10,
):
    """Full PPO training loop. Parameterized so every run reuses the exact same
    trainer — only the env factory, checkpoint directory, seed, budget, and
    entropy schedule differ. Used by train.py and train_return.py. (The reward
    sweep and ablation study were driven through the same entry point; their
    launcher scripts are in git history.)

    seed              : reproducibility; also seeds the vector envs (seed+10000 for test).
    max_epoch         : the most epochs a run may take; early stopping usually ends
                        it sooner (MIN_EPOCH, PATIENCE, MIN_DELTA).
    ent_anneal_end    : epoch where the entropy bonus reaches 0 (default ENT_ANNEAL_END).
    constant_entropy  : hold ent_coef fixed (the constant-entropy ABLATION).
    save_every        : per-epoch checkpoint cadence; 0 = only best+final (campaign).
    """
    if ent_anneal_end is None:
        ent_anneal_end = ENT_ANNEAL_END
    if seed is not None:
        set_global_seed(seed)
    trip = make_env_fn().trip  # an env object starts no simulator until reset()

    # What this run trains under, next to its checkpoints (as in the continuous copy).
    # It must describe every .pth in the folder, so a folder that still holds an
    # earlier run's checkpoints is refused: an early-stopped run would otherwise leave
    # the old run's later epochs (and its policy_final.pth) beside the new ones.
    os.makedirs(checkpoint_dir, exist_ok=True)
    old = sorted(f for f in os.listdir(checkpoint_dir) if f.endswith(".pth"))
    if old:
        raise RuntimeError(
            f"{os.path.relpath(checkpoint_dir)} still holds {len(old)} checkpoints "
            f"of an earlier run ({old[0]} ... {old[-1]}). Move the folder aside "
            "first, e.g. mv checkpoints checkpoints-<date>-before-<change> (that "
            "moves checkpoints/return/ too)."
        )
    with open(os.path.join(checkpoint_dir, "run_config.json"), "w") as f:
        json.dump(
            {
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "trip": trip,
                "n_actions": int(N_ACTIONS),
                "target_semantics": TARGET_SEMANTICS,
                "floor_band_mps": FLOOR_BAND_MPS,
                "advantage": ADVANTAGE,
                "gae_lambda": GAE_LAMBDA,
                "weights": {
                    "energy": W_ENERGY,
                    "pace": W_PACE,
                    "overspeed": W_OVERSPEED,
                    "smooth": W_SMOOTH,
                    "arrival": ARRIVAL_BONUS,
                    "on_time": ON_TIME_BONUS,
                    "late_penalty": LATE_PENALTY,
                    "late_per_s": W_LATE,
                    "timeout": TIMEOUT_PENALTY,
                },
                "deadline_s": DEADLINE_STEPS[trip],
                "seed": seed,
            },
            f,
            indent=1,
        )
        f.write("\n")

    print("━" * 65)
    print("  PPO Training — NeTrainSim Energy Optimization")
    print(f"  Trip         : {trip_label}")
    print("━" * 65)
    print(f"  Device       : {DEVICE}")
    print(f"  Seed         : {seed}")
    print(f"  Train envs   : {NUM_TRAIN_ENVS} parallel C++ simulators")
    print(
        f"  Epochs       : up to {max_epoch}  (per-epoch checkpoint every {save_every or '—'})"
    )
    print(
        f"  Early stop   : from epoch {MIN_EPOCH}, after {PATIENCE} epochs without a "
        f"higher test reward (by more than {MIN_DELTA:g})"
    )
    print(f"  Checkpoints  : {os.path.relpath(checkpoint_dir)}")
    _ent_desc = (
        f"ent_coef={ENT_COEF} (CONSTANT — ablation)"
        if constant_entropy
        else f"ent_coef={ENT_COEF}→0 by ep{ent_anneal_end}"
    )
    print(
        f"  Algorithm    : PPO  (eps_clip=0.2, {_ent_desc}, discount={DISCOUNT}, repeat={REPEAT_PER_COLLECT}×)"
    )
    print(
        f"  Reward       : -{W_ENERGY:g}·energy  -{W_PACE:g}·pace  -{W_OVERSPEED:g}·overspeed  -{W_SMOOTH:g}·|Δtarget|/10%  +{ARRIVAL_BONUS:.0f} arrival"
    )
    _sem_desc = (
        f"floor (coast whenever faster than target·limit + {FLOOR_BAND_MPS:g} m/s, "
        "and for 1 s after a brake under a target; no braking down to the target)"
        if TARGET_SEMANTICS == "floor"
        else "target (brake down to target·limit when faster)"
    )
    print(f"  Target       : {_sem_desc}")
    _adv_desc = (
        f"batch (return-to-go minus the other {EPISODES_PER_COLLECT - 1} trips' mean at "
        "the same decision; the critic trains but is not in the advantage)"
        if ADVANTAGE == "batch"
        else f"GAE (lambda={GAE_LAMBDA}) from the critic"
    )
    print(f"  Advantage    : {_adv_desc}")
    print(
        f"  On time/late : +{ON_TIME_BONUS:.0f} on time; late: -{LATE_PENALTY:.0f} once, "
        f"then -{W_LATE:g} per second; timeout (2× deadline): -{TIMEOUT_PENALTY:.0f}"
    )
    print(
        f"  Deadline     : forward {DEADLINE_STEPS['forward']:,} s, return "
        f"{DEADLINE_STEPS['return']:,} s ({ARRIVAL_MARGIN_S // 60} min before the timetable)"
    )
    print("━" * 65 + "\n")

    train_envs = SubprocVectorEnv([make_env_fn] * NUM_TRAIN_ENVS)
    test_envs = SubprocVectorEnv([make_env_fn] * NUM_TEST_ENVS)
    if seed is not None:
        train_envs.seed(seed)
        test_envs.seed(seed + 10_000)

    # Policy, critic and optimizer from the shared factory (see build_algorithm).
    algorithm = build_algorithm(DEVICE)

    def train_fn(epoch: int, env_step: int) -> None:
        # Entropy annealing: linear ENT_COEF → 0 by ent_anneal_end. Tianshou 2.x
        # PPO reads algorithm.ent_coef at every update, so setting it here (epoch
        # start) applies to all of this epoch's gradient steps.
        # constant_entropy=True (ablation) holds the coefficient fixed.
        if not constant_entropy:
            algorithm.ent_coef = ENT_COEF * max(0.0, 1.0 - epoch / ent_anneal_end)
        elapsed = (time.time() - _train_start) / 60
        print(
            f"\n{'━' * 65}\n"
            f"  Epoch {epoch:3d}/{max_epoch}  │  {env_step:>10,} steps  │  {elapsed:.1f} min elapsed"
            f"  │  ent_coef={algorithm.ent_coef:.5f}\n"
            f"{'━' * 65}",
            flush=True,
        )

    # Early stopping. Tianshou calls test_fn just before each test trip and stop_fn
    # right after it, with the best test reward so far; training ends when stop_fn
    # returns True. `progress` remembers when that best last rose.
    progress = {"epoch": 0, "best": -np.inf, "best_epoch": 0, "stop": ""}

    def stop_fn(best_reward: float) -> bool:
        epoch = progress["epoch"]
        if best_reward > progress["best"] + MIN_DELTA:
            progress["best"], progress["best_epoch"] = best_reward, epoch
        if epoch < MIN_EPOCH or epoch - progress["best_epoch"] < PATIENCE:
            return False
        progress["stop"] = (
            f"early stop after epoch {epoch}: the test reward has not risen above "
            f"{progress['best']:.1f} (epoch {progress['best_epoch']}) for {PATIENCE} "
            "epochs"
        )
        print(f"\n  → {progress['stop']}", flush=True)
        return True

    def test_fn(epoch: int, env_step: int) -> None:
        # test_fn fires AFTER the epoch's training updates (tianshou calls it at
        # the start of the end-of-epoch test), so checkpoints saved here
        # genuinely contain `epoch` epochs of training. (train_fn fires at epoch
        # START — saving there labeled checkpoints one epoch ahead.)
        progress["epoch"] = epoch
        print(f"  [test]", flush=True)
        if save_every and epoch % save_every == 0:
            os.makedirs(checkpoint_dir, exist_ok=True)
            path = os.path.join(checkpoint_dir, f"policy_epoch{epoch:03d}.pth")
            torch.save(algorithm.state_dict(), path)
            print(f"  → checkpoint: {path}", flush=True)

    def save_best_fn(algo) -> None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        best_path = os.path.join(checkpoint_dir, "policy_best.pth")
        torch.save(algo.state_dict(), best_path)
        print(f"  → new best saved: {best_path}", flush=True)

    buffer = VectorReplayBuffer(
        total_size=8_000 * NUM_TRAIN_ENVS,
        buffer_num=NUM_TRAIN_ENVS,
    )
    train_collector = Collector(algorithm.policy, train_envs, buffer)
    test_collector = Collector(algorithm.policy, test_envs)

    # Tianshou 2.x names for the same settings as before: max_epoch → max_epochs,
    # step_per_epoch → epoch_num_steps, repeat_per_collect →
    # update_step_num_repetitions, episode_per_test → test_step_num_episodes,
    # episode_per_collect → collection_step_num_episodes, train_fn → training_fn.
    result = algorithm.run_training(
        OnPolicyTrainerParams(
            training_collector=train_collector,
            test_collector=test_collector,
            max_epochs=max_epoch,
            epoch_num_steps=STEP_PER_EPOCH,
            update_step_num_repetitions=REPEAT_PER_COLLECT,
            test_step_num_episodes=EPISODES_PER_TEST,
            batch_size=BATCH_SIZE,
            collection_step_num_episodes=EPISODES_PER_COLLECT,
            collection_step_num_env_steps=None,  # collect whole episodes instead
            training_fn=train_fn,
            test_fn=test_fn,
            stop_fn=stop_fn,
            save_best_fn=save_best_fn,
            verbose=True,
            show_progress=True,
        )
    )

    os.makedirs(checkpoint_dir, exist_ok=True)
    final_path = os.path.join(checkpoint_dir, "policy_final.pth")
    torch.save(algorithm.state_dict(), final_path)

    total_min = (time.time() - _train_start) / 60
    print(f"\n{'━' * 65}")
    print(f"  Training complete in {total_min:.1f} min")
    print(
        f"  Epochs run  : {progress['epoch']} of {max_epoch}  "
        f"({progress['stop'] or 'no early stop'})"
    )
    print(f"  Best reward : {result.best_reward:.3f}")
    print(f"  Final model : {final_path}")
    print(f"{'━' * 65}")
    return result


def main():
    run_training()


if __name__ == "__main__":
    main()
