"""
PPO Agent: Proximal Policy Optimization for compiler inlining decisions.

Architecture:
  - Shared feature extractor (2 hidden layers: 64, 32)
  - Policy head  → action probabilities (softmax over 2 actions)
  - Value head   → scalar state-value estimate

References:
  - Schulman et al., "Proximal Policy Optimization Algorithms" (2017)
  - MLGO: Machine Learning Guided Compiler Optimization (Google, 2022)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np


# ---------------------------------------------------------------------------
# Network definition
# ---------------------------------------------------------------------------

class ActorCriticNetwork(nn.Module):
    """
    Shared-trunk Actor-Critic network.

    Input  : 6-dimensional compiler feature vector
    Output : (action_logits [2], value [1])
    """

    def __init__(self, obs_dim: int = 6, action_dim: int = 2,
                 hidden1: int = 64, hidden2: int = 32):
        super().__init__()

        # Shared feature extraction backbone
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
        )

        # Policy (actor) head
        self.actor_head = nn.Linear(hidden2, action_dim)

        # Value (critic) head
        self.critic_head = nn.Linear(hidden2, 1)

        # Weight initialization for stability
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: Observation tensor of shape (batch, obs_dim) or (obs_dim,)
        Returns:
            action_logits: (batch, action_dim) or (action_dim,)
            value:         (batch, 1) or (1,)
        """
        features = self.shared(x)
        action_logits = self.actor_head(features)
        value = self.critic_head(features)
        return action_logits, value

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        """
        Sample or evaluate an action and compute log-prob + entropy.

        Args:
            obs    : observation tensor
            action : if provided, evaluate log_prob of this action (for PPO updates)

        Returns:
            action      : sampled or provided action
            log_prob    : log probability of action
            entropy     : distribution entropy (for exploration bonus)
            value       : critic estimate
        """
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy  = dist.entropy()
        return action, log_prob, entropy, value


# ---------------------------------------------------------------------------
# PPO Agent wrapper
# ---------------------------------------------------------------------------

class PPOAgent:
    """
    PPO agent wrapping the ActorCriticNetwork with update logic.

    Hyperparameters follow standard PPO conventions:
      clip_eps  : clipping ratio ε  (default 0.2)
      vf_coef   : value function loss coefficient
      ent_coef  : entropy bonus coefficient
      max_grad  : gradient clipping norm
    """

    def __init__(
        self,
        obs_dim: int = 6,
        action_dim: int = 2,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.05,
        max_grad: float = 0.5,
        device: str = "cpu",
    ):
        self.device    = torch.device(device)
        self.clip_eps  = clip_eps
        self.vf_coef   = vf_coef
        self.ent_coef  = ent_coef
        self.max_grad  = max_grad

        self.network = ActorCriticNetwork(obs_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def select_action(self, obs_np):
        """
        Select action given a numpy observation.

        Args:
            obs_np: numpy array of shape (obs_dim,)

        Returns:
            action (int), log_prob (float), value (float)
        """
        # [Normalization] Scale features to [0, 1] range
        obs_scaled = obs_np / (np.array([500, 50, 20, 1, 10, 15], dtype=np.float32) + 1e-8)
        
        obs = torch.tensor(obs_scaled, dtype=torch.float32, device=self.device)
        action, log_prob, _, value = self.network.get_action_and_value(obs)
        return action.item(), log_prob.item(), value.item()

    # ------------------------------------------------------------------ #
    # Training update
    # ------------------------------------------------------------------ #

    def update(
        self,
        obs_batch,
        action_batch,
        old_log_prob_batch,
        return_batch,
        advantage_batch,
        n_epochs: int = 4,
    ) -> dict:
        """
        Run PPO update on a collected rollout batch.

        Args:
            obs_batch         : (N, obs_dim) numpy/tensor
            action_batch      : (N,) numpy/tensor
            old_log_prob_batch: (N,) numpy or tensor
            return_batch      : (N,) numpy or tensor
            advantage_batch   : (N,) numpy or tensor

        Returns:
            dict with losses for logging
        """
        # [Normalization] Scale features to [0, 1] range
        scale = np.array([500, 50, 20, 1, 10, 15], dtype=np.float32) + 1e-8
        obs_scaled = obs_batch / scale

        # Convert to tensors
        obs         = torch.tensor(obs_scaled,         dtype=torch.float32, device=self.device)
        actions     = torch.tensor(action_batch,       dtype=torch.long,    device=self.device)
        old_lp      = torch.tensor(old_log_prob_batch, dtype=torch.float32, device=self.device)
        returns     = torch.tensor(return_batch,       dtype=torch.float32, device=self.device)
        advantages  = torch.tensor(advantage_batch,    dtype=torch.float32, device=self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_policy_loss = 0.0
        total_value_loss  = 0.0
        total_entropy     = 0.0

        for _ in range(n_epochs):
            _, new_lp, entropy, value = self.network.get_action_and_value(obs, actions)
            value = value.squeeze(-1)

            # Ratio for clipping
            ratio = torch.exp(new_lp - old_lp)

            # Clipped surrogate objective
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value function loss (clipped)
            value_loss = F.mse_loss(value, returns)

            # Entropy bonus
            entropy_loss = -entropy.mean()

            loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss  += value_loss.item()
            total_entropy     += (-entropy_loss.item())

        count = n_epochs
        return {
            "policy_loss": total_policy_loss / count,
            "value_loss":  total_value_loss  / count,
            "entropy":     total_entropy     / count,
        }

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, path: str):
        torch.save(self.network.state_dict(), path)
        print(f"[PPOAgent] Model saved to {path}")

    def load(self, path: str):
        self.network.load_state_dict(torch.load(path, map_location=self.device))
        self.network.eval()
        print(f"[PPOAgent] Model loaded from {path}")
