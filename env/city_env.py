"""CityTrafficEnv — Gymnasium environment for multi-agent traffic control.

Observation space
    A flat vector that concatenates per-intersection observations:
    [NorthQ, SouthQ, EastQ, WestQ, Phase, PhaseTime, EmergencyFlag] × N

Action space
    MultiDiscrete — one 3-valued action per intersection:
        0 → North-South green
        1 → East-West green
        2 → Keep current phase
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .intersection import Intersection
from .reward_system import RewardComponents, RewardSystem
from .road_network import RoadNetwork
from .state_encoder import StateEncoder
from .traffic_generator import TrafficGenerator
from .vehicle import Vehicle


class CityTrafficEnv(gym.Env):
    """Multi-intersection city traffic Gymnasium environment.

    Parameters
    ----------
    grid_rows, grid_cols : int
        Size of the intersection grid (default 3×3).
    max_steps : int
        Maximum timesteps per episode.
    base_spawn_rate : float
        Vehicle spawn probability per edge per step.
    emergency_prob : float
        Probability a spawned vehicle is an emergency vehicle.
    rush_hour : bool
        Enable sinusoidal rush-hour traffic patterns.
    weather_speed : float
        Speed multiplier for weather effects (1.0 = clear).
    min_phase_time : int
        Minimum green-phase duration before switching is allowed.
    render_mode : str | None
        ``"human"`` for Pygame, ``"rgb_array"`` for pixel output.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        grid_rows: int = 3,
        grid_cols: int = 3,
        max_steps: int = 300,
        base_spawn_rate: float = 0.3,
        emergency_prob: float = 0.05,
        rush_hour: bool = False,
        weather_speed: float = 1.0,
        min_phase_time: int = 3,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Core components
        self.road_network = RoadNetwork(grid_rows, grid_cols, min_phase_time)
        self.traffic_gen = TrafficGenerator(
            self.road_network,
            base_spawn_rate=base_spawn_rate,
            emergency_prob=emergency_prob,
            rush_hour_enabled=rush_hour,
            weather_speed_factor=weather_speed,
        )
        self.reward_system = RewardSystem()
        self.state_encoder = StateEncoder()

        self.n_intersections = grid_rows * grid_cols
        self.obs_dim_per_ix = self.state_encoder.obs_dim  # 7

        # ── Gymnasium spaces ──────────────────────────────────────────
        total_obs_dim = self.n_intersections * self.obs_dim_per_ix
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(total_obs_dim,), dtype=np.float32
        )
        # One 3-valued action per intersection
        self.action_space = spaces.MultiDiscrete(
            [3] * self.n_intersections
        )

        # ── Episode bookkeeping ──────────────────────────────────────
        self.current_step: int = 0
        self.vehicles: List[Vehicle] = []
        self.cleared_vehicles: List[Vehicle] = []
        self.episode_reward: float = 0.0
        self._last_reward_components: Dict[Tuple[int, int], RewardComponents] = {}

    # ==================================================================
    # Gymnasium API
    # ==================================================================
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.road_network.reset()
        self.current_step = 0
        self.vehicles.clear()
        self.cleared_vehicles.clear()
        self.episode_reward = 0.0
        self._last_reward_components = {}

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one environment step.

        Parameters
        ----------
        action : array-like of shape ``(n_intersections,)``
            Discrete action per intersection (0, 1, or 2).
        """
        self.current_step += 1
        action = np.asarray(action, dtype=int)

        reward_components: Dict[Tuple[int, int], RewardComponents] = {}
        all_released: List[Vehicle] = []

        # 1. Apply actions and release vehicles at each intersection
        for idx, ix in enumerate(self.road_network.all_intersections()):
            phase_changed = ix.apply_action(int(action[idx]))
            released = ix.release_vehicles(max_release=2)
            rc = self.reward_system.compute(ix, released, phase_changed)
            reward_components[ix.pos] = rc
            all_released.extend(released)

        # 2. Advance released vehicles along their paths
        for v in all_released:
            reached = v.advance()
            if reached:
                v.cleared = True
                self.cleared_vehicles.append(v)
            else:
                # Re-queue at next intersection
                next_pos = v.current_intersection()
                if next_pos in self.road_network.intersections:
                    self.road_network.get(next_pos).add_vehicle(v)

        # 3. Increment waiting time for vehicles still in queues
        for ix in self.road_network.all_intersections():
            for q in ix.queues.values():
                for v in q:
                    v.wait()

        # 4. Spawn new vehicles
        new_vehicles = self.traffic_gen.generate(self.current_step)
        for v in new_vehicles:
            start_pos = v.position
            if start_pos in self.road_network.intersections:
                self.road_network.get(start_pos).add_vehicle(v)
            self.vehicles.append(v)

        # 5. Remove cleared vehicles from master list
        self.vehicles = [v for v in self.vehicles if not v.cleared]

        # 6. Compute reward
        reward = self.reward_system.global_reward(reward_components)
        self.episode_reward += reward
        self._last_reward_components = reward_components

        # 7. Check termination
        terminated = False
        truncated = self.current_step >= self.max_steps

        obs = self._get_obs()
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    def render(self):
        """Rendering is handled externally by ``CityVisualizer``."""
        pass

    def close(self):
        pass

    # ==================================================================
    # Helpers
    # ==================================================================
    def _get_obs(self) -> np.ndarray:
        """Concatenate per-intersection observations into one flat vector."""
        parts = []
        for ix in self.road_network.all_intersections():
            parts.append(self.state_encoder.encode(ix))
        return np.concatenate(parts)

    def _get_info(self) -> Dict[str, Any]:
        total_waiting = sum(v.waiting_time for v in self.vehicles)
        avg_wait = total_waiting / max(len(self.vehicles), 1)
        return {
            "step": self.current_step,
            "active_vehicles": len(self.vehicles),
            "cleared_vehicles": len(self.cleared_vehicles),
            "total_waiting_time": total_waiting,
            "avg_waiting_time": avg_wait,
            "episode_reward": self.episode_reward,
        }

    # ==================================================================
    # Convenience
    # ==================================================================
    def get_intersection_info(self) -> List[Dict[str, Any]]:
        """Detailed per-intersection state for visualisation."""
        result = []
        for ix in self.road_network.all_intersections():
            result.append({
                "pos": ix.pos,
                "phase": ix.phase,
                "phase_timer": ix.phase_timer,
                "queue_lengths": ix.queue_lengths(),
                "has_emergency": ix.has_emergency,
                "total_queue": ix.total_queue_length,
            })
        return result
