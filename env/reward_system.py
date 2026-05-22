"""Multi-component reward system for the traffic environment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .intersection import Intersection
from .vehicle import Vehicle


@dataclass
class RewardComponents:
    """Break-down of a single-step reward for logging / debugging."""

    throughput: float = 0.0         # +1 per vehicle cleared
    waiting_penalty: float = 0.0    # -0.5 per waiting vehicle per step
    emergency_bonus: float = 0.0    # +5 for fast emergency clearance
    emergency_penalty: float = 0.0  # -5 if emergency waits too long
    switching_penalty: float = 0.0  # -0.2 per unnecessary switch

    @property
    def total(self) -> float:
        return (
            self.throughput
            + self.waiting_penalty
            + self.emergency_bonus
            + self.emergency_penalty
            + self.switching_penalty
        )


class RewardSystem:
    """Computes per-intersection and global rewards.

    Parameters
    ----------
    throughput_reward : float
        Reward per vehicle that passes through an intersection.
    wait_penalty : float
        Penalty per waiting vehicle per timestep.
    emergency_bonus : float
        Bonus when an emergency vehicle clears quickly (wait < threshold).
    emergency_penalty : float
        Penalty when an emergency vehicle waits too long.
    switch_penalty : float
        Penalty for every phase switch.
    emergency_wait_threshold : int
        Max acceptable wait for an emergency vehicle.
    """

    def __init__(
        self,
        throughput_reward: float = 1.0,
        wait_penalty: float = -0.5,
        emergency_bonus: float = 5.0,
        emergency_penalty: float = -5.0,
        switch_penalty: float = -0.2,
        emergency_wait_threshold: int = 5,
    ):
        self.throughput_reward = throughput_reward
        self.wait_penalty = wait_penalty
        self.emergency_bonus = emergency_bonus
        self.emergency_penalty = emergency_penalty
        self.switch_penalty = switch_penalty
        self.emergency_wait_threshold = emergency_wait_threshold

    # ── per-intersection reward ───────────────────────────────────────
    def compute(
        self,
        intersection: Intersection,
        released_vehicles: List[Vehicle],
        phase_changed: bool,
    ) -> RewardComponents:
        """Compute the reward components for one intersection in one step."""
        rc = RewardComponents()

        # Throughput
        rc.throughput = self.throughput_reward * len(released_vehicles)

        # Waiting penalty — all vehicles still in queues
        total_waiting = intersection.total_queue_length
        rc.waiting_penalty = self.wait_penalty * total_waiting

        # Emergency handling
        for v in released_vehicles:
            if v.is_emergency:
                if v.waiting_time <= self.emergency_wait_threshold:
                    rc.emergency_bonus += self.emergency_bonus
                else:
                    rc.emergency_penalty += self.emergency_penalty

        # Switching penalty
        if phase_changed:
            rc.switching_penalty = self.switch_penalty

        return rc

    # ── global reward ─────────────────────────────────────────────────
    def global_reward(
        self, components: Dict[Tuple[int, int], RewardComponents]
    ) -> float:
        """Average reward across all intersections."""
        if not components:
            return 0.0
        return sum(rc.total for rc in components.values()) / len(components)

    def __repr__(self) -> str:
        return "RewardSystem()"
