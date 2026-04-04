"""
PPO Training Pipeline for the RL-Based Compiler Optimization agent.

Implements Generalized Advantage Estimation (GAE) rollout collection
and multi-epoch PPO updates over a dataset of synthetic programs.

Training loop:
  1. Sample a batch of programs from the dataset
  2. Roll out the agent across all functions in the program
  3. Compute GAE advantages and discounted returns
  4. Run n_epochs of PPO updates
  5. Log statistics and save checkpoints
"""

import os
import time
import numpy as np
from pathlib import Path
from collections import deque

from env.compiler_env import CompilerEnv
from models.ppo_agent import PPOAgent


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """Stores transitions collected during environment interaction."""

    def __init__(self):
        self.obs:      list[np.ndarray] = []
        self.actions:  list[int]        = []
        self.rewards:  list[float]      = []
        self.values:   list[float]      = []
        self.log_probs:list[float]      = []
        self.dones:    list[bool]       = []

    def add(self, obs, action, reward, value, log_prob, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.obs)


# ---------------------------------------------------------------------------
# GAE computation
# ---------------------------------------------------------------------------

def compute_gae(
    rewards:      list[float],
    values:       list[float],
    dones:        list[bool],
    last_value:   float = 0.0,
    gamma:        float = 0.99,
    gae_lambda:   float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Generalized Advantage Estimation (GAE).

    Returns:
        advantages : (N,) array
        returns    : (N,) array   (advantages + values)
    """
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    gae = 0.0

    for t in reversed(range(n)):
        next_value = values[t + 1] if t + 1 < n else last_value
        next_done  = dones[t + 1]  if t + 1 < n else True
        delta = rewards[t] + gamma * next_value * (1 - float(next_done)) - values[t]
        gae   = delta + gamma * gae_lambda * (1 - float(next_done)) * gae
        advantages[t] = gae

    returns = advantages + np.array(values, dtype=np.float32)
    return advantages, returns


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Orchestrates PPO training over a dataset of synthetic programs.

    Args:
        dataset      : list of programs; each program is a list of func dicts
        n_episodes   : total number of training episodes
        update_every : collect this many steps before each PPO update
        n_epochs     : PPO inner epochs per update
        gamma        : discount factor
        gae_lambda   : GAE λ
        save_dir     : directory to save checkpoints
        log_interval : print stats every N episodes
    """

    def __init__(
        self,
        dataset: list[list[dict]],
        n_episodes: int = 2000,
        update_every: int = 512,
        n_epochs: int = 4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        save_dir: str = "checkpoints",
        log_interval: int = 100,
        lr: float = 3e-4,
    ):
        self.dataset       = dataset
        self.n_episodes    = n_episodes
        self.update_every  = update_every
        self.n_epochs      = n_epochs
        self.gamma         = gamma
        self.gae_lambda    = gae_lambda
        self.save_dir      = save_dir
        self.log_interval  = log_interval

        # PPO agent
        self.agent = PPOAgent(obs_dim=6, action_dim=2, lr=lr)

        # Logging
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int]   = []
        self.update_losses:   list[dict]  = []

        Path(save_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #

    def train(self) -> list[float]:
        """
        Run the full training loop.

        Returns:
            List of per-episode total rewards (for plotting).
        """
        buffer = RolloutBuffer()
        recent_rewards = deque(maxlen=50)
        total_steps = 0
        start_time  = time.time()

        print(f"\n{'='*60}")
        print(f"  RL Compiler Optimization - PPO Training")
        print(f"  Episodes: {self.n_episodes} | Dataset: {len(self.dataset)} programs")
        print(f"{'='*60}\n")

        for ep in range(self.n_episodes):
            # Sample a program from the dataset
            prog_idx = ep % len(self.dataset)
            program  = self.dataset[prog_idx]

            env  = CompilerEnv(program_functions=program)
            obs, _ = env.reset()

            ep_reward = 0.0
            ep_steps  = 0
            done      = False

            while not done:
                action, log_prob, value = self.agent.select_action(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                buffer.add(obs, action, reward, value, log_prob, done)

                ep_reward   += reward
                ep_steps    += 1
                total_steps += 1
                obs = next_obs

                # PPO update when buffer is full
                if len(buffer) >= self.update_every:
                    losses = self._update(buffer)
                    self.update_losses.append(losses)
                    buffer.clear()

            # Flush remaining transitions at episode end
            if len(buffer) > 0 and ep == self.n_episodes - 1:
                losses = self._update(buffer)
                self.update_losses.append(losses)
                buffer.clear()

            self.episode_rewards.append(ep_reward)
            self.episode_lengths.append(ep_steps)
            recent_rewards.append(ep_reward)

            # Logging
            if (ep + 1) % self.log_interval == 0:
                avg_r  = np.mean(recent_rewards)
                elapsed = time.time() - start_time
                print(
                    f"  Ep {ep+1:5d}/{self.n_episodes} | "
                    f"AvgReward(50): {avg_r:7.2f} | "
                    f"Steps: {total_steps:7d} | "
                    f"Time: {elapsed:.1f}s"
                )

        # Save final model
        model_path = os.path.join(self.save_dir, "ppo_compiler.pt")
        self.agent.save(model_path)

        print(f"\n[DONE] Training complete. Model saved to {model_path}")
        return self.episode_rewards

    # ------------------------------------------------------------------ #

    def _update(self, buffer: RolloutBuffer) -> dict:
        """Run one PPO update from the collected buffer."""
        advantages, returns = compute_gae(
            buffer.rewards,
            buffer.values,
            buffer.dones,
            last_value=0.0,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        return self.agent.update(
            obs_batch          = np.array(buffer.obs),
            action_batch       = np.array(buffer.actions),
            old_log_prob_batch = np.array(buffer.log_probs),
            return_batch       = returns,
            advantage_batch    = advantages,
            n_epochs           = self.n_epochs,
        )
