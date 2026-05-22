"""PPO agent — custom PyTorch implementation for multi-intersection control."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .policy_network import TrafficActorCritic


class RolloutBuffer:
    """Stores trajectory data for a single rollout phase."""

    def __init__(self):
        self.observations: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[np.ndarray] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        log_prob: np.ndarray,
        reward: float,
        value: float,
        done: bool,
    ):
        self.observations.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.rewards)


class PPOAgent:
    """Proximal Policy Optimization agent for city traffic control.

    The agent treats each intersection independently through the same
    shared actor-critic network.  During a step the global observation
    is split into per-intersection chunks, each fed through the network
    to produce an action.

    Parameters
    ----------
    obs_dim_per_intersection : int
        Observation vector length for one intersection (default 7).
    num_actions : int
        Number of discrete actions per intersection (default 3).
    n_intersections : int
        Total intersections in the grid.
    lr : float
        Learning rate for Adam optimiser.
    gamma : float
        Discount factor.
    gae_lambda : float
        GAE lambda.
    clip_range : float
        PPO clipping parameter.
    entropy_coef : float
        Entropy bonus coefficient.
    value_coef : float
        Value-loss coefficient.
    max_grad_norm : float
        Gradient clipping norm.
    n_epochs : int
        PPO update epochs per rollout.
    batch_size : int
        Mini-batch size for PPO updates.
    device : str
        ``"cpu"`` or ``"cuda"``.
    """

    def __init__(
        self,
        obs_dim_per_intersection: int = 7,
        num_actions: int = 3,
        n_intersections: int = 9,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 4,
        batch_size: int = 64,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim_per_intersection
        self.num_actions = num_actions
        self.n_intersections = n_intersections
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = torch.device(device)

        # Shared actor-critic — same weights for every intersection
        self.network = TrafficActorCritic(
            obs_dim=obs_dim_per_intersection,
            num_actions=num_actions,
        ).to(self.device)

        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.buffer = RolloutBuffer()

    # ==================================================================
    # Action selection
    # ==================================================================
    def select_action(
        self, global_obs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Select an action for every intersection.

        Parameters
        ----------
        global_obs : ndarray of shape ``(n_intersections * obs_dim,)``

        Returns
        -------
        actions : ndarray ``(n_intersections,)``
        log_probs : ndarray ``(n_intersections,)``
        values : ndarray ``(n_intersections,)``
        """
        self.network.eval()
        # Split global obs into per-intersection observations
        per_ix = global_obs.reshape(self.n_intersections, self.obs_dim)
        obs_t = torch.as_tensor(per_ix, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            actions, log_probs, _, values = self.network.get_action_and_value(obs_t)

        return (
            actions.cpu().numpy(),
            log_probs.cpu().numpy(),
            values.cpu().numpy(),
        )

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        log_prob: np.ndarray,
        reward: float,
        value: np.ndarray,
        done: bool,
    ):
        """Store a single environment transition."""
        self.buffer.add(obs, action, log_prob, reward, value.mean(), done)

    # ==================================================================
    # PPO Update
    # ==================================================================
    def update(self) -> Dict[str, float]:
        """Run PPO update on the collected rollout buffer.

        Returns a dict of training metrics.
        """
        if len(self.buffer) == 0:
            return {}

        self.network.train()

        # Convert buffer to tensors  ──────────────────────────────────
        obs_arr = np.array(self.buffer.observations)           # (T, obs_total)
        act_arr = np.array(self.buffer.actions)                # (T, n_ix)
        old_lp = np.array(self.buffer.log_probs)               # (T, n_ix)
        rewards = np.array(self.buffer.rewards, dtype=np.float32)  # (T,)
        values = np.array(self.buffer.values, dtype=np.float32)    # (T,)
        dones = np.array(self.buffer.dones, dtype=np.float32)      # (T,)

        # GAE advantage estimation  ───────────────────────────────────
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        returns = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            next_val = 0.0 if t == T - 1 else values[t + 1]
            next_done = 1.0 if t == T - 1 else dones[t + 1]
            delta = rewards[t] + self.gamma * next_val * (1 - next_done) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - next_done) * gae
            advantages[t] = gae
            returns[t] = gae + values[t]

        # Normalise advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Flatten per-intersection dimension  ─────────────────────────
        # obs_arr: (T, n_ix * obs_dim) → (T * n_ix, obs_dim)
        obs_flat = obs_arr.reshape(T, self.n_intersections, self.obs_dim)
        obs_flat = obs_flat.reshape(-1, self.obs_dim)
        act_flat = act_arr.reshape(-1)
        old_lp_flat = old_lp.reshape(-1)

        # Repeat advantages / returns for each intersection
        adv_rep = np.repeat(advantages, self.n_intersections)
        ret_rep = np.repeat(returns, self.n_intersections)

        # To torch
        obs_t = torch.as_tensor(obs_flat, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_flat, dtype=torch.long, device=self.device)
        old_lp_t = torch.as_tensor(old_lp_flat, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv_rep, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret_rep, dtype=torch.float32, device=self.device)

        N = len(obs_t)
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        for _ in range(self.n_epochs):
            indices = np.random.permutation(N)
            for start in range(0, N, self.batch_size):
                end = start + self.batch_size
                idx = indices[start:end]

                b_obs = obs_t[idx]
                b_act = act_t[idx]
                b_old_lp = old_lp_t[idx]
                b_adv = adv_t[idx]
                b_ret = ret_t[idx]

                new_lp, entropy, new_val = self.network.evaluate_actions(b_obs, b_act)

                # Policy loss (clipped surrogate)
                ratio = torch.exp(new_lp - b_old_lp)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(new_val, b_ret)

                # Total loss
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy.mean()
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1

        self.buffer.clear()

        return {
            "policy_loss": total_policy_loss / max(n_updates, 1),
            "value_loss": total_value_loss / max(n_updates, 1),
            "entropy": total_entropy / max(n_updates, 1),
        }

    # ==================================================================
    # Save / load
    # ==================================================================
    def save(self, path: str) -> None:
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "network_state_dict": self.network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        """Load model checkpoint."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.network.load_state_dict(ckpt["network_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    def __repr__(self) -> str:
        n_params = sum(p.numel() for p in self.network.parameters())
        return f"PPOAgent(params={n_params:,}, device={self.device})"
