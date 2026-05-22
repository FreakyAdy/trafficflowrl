"""Policy and value networks for PPO traffic control."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class TrafficPolicyNetwork(nn.Module):
    """Shared-backbone policy network.

    Maps a per-intersection observation vector to action logits.

    Architecture
    ------------
    Input  → 256 (ReLU) → 256 (ReLU) → num_actions
    """

    def __init__(self, obs_dim: int = 7, num_actions: int = 3, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape ``(batch, num_actions)``."""
        return self.net(x)

    def get_action(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample an action and return ``(action, log_prob)``."""
        logits = self.forward(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action)

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(log_probs, entropy)`` for given actions."""
        logits = self.forward(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy()


class TrafficActorCritic(nn.Module):
    """Combined actor-critic for PPO.

    Shares no backbone layers between actor and critic to keep things
    simple and orthogonal.  Both have 256-256 hidden layers.

    Parameters
    ----------
    obs_dim : int
        Per-intersection observation dimensionality.
    num_actions : int
        Number of discrete actions per intersection.
    hidden : int
        Hidden layer width.
    """

    def __init__(self, obs_dim: int = 7, num_actions: int = 3, hidden: int = 256):
        super().__init__()

        # Actor (policy)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

        # Critic (value function)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(action_logits, state_value)``."""
        logits = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action, return ``(action, log_prob, entropy, value)``."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate stored actions: ``(log_prob, entropy, value)``."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value
