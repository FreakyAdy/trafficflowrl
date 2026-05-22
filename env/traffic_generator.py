"""Traffic generator — spawns vehicles at city edges with configurable patterns."""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np

from .road_network import RoadNetwork
from .vehicle import Vehicle


class TrafficGenerator:
    """Generates vehicle traffic for the city simulation.

    Parameters
    ----------
    road_network : RoadNetwork
        The grid on which to spawn vehicles.
    base_spawn_rate : float
        Probability per edge-intersection per step of spawning a vehicle.
    emergency_prob : float
        Probability that a spawned vehicle is an emergency vehicle.
    rush_hour_enabled : bool
        If ``True``, spawn rate varies over time to simulate rush hours.
    weather_speed_factor : float
        Multiplier applied to new-vehicle speed (1.0 = clear, 0.5 = rain).
    """

    def __init__(
        self,
        road_network: RoadNetwork,
        base_spawn_rate: float = 0.3,
        emergency_prob: float = 0.05,
        rush_hour_enabled: bool = False,
        weather_speed_factor: float = 1.0,
    ):
        self.network = road_network
        self.base_spawn_rate = base_spawn_rate
        self.emergency_prob = emergency_prob
        self.rush_hour_enabled = rush_hour_enabled
        self.weather_speed_factor = weather_speed_factor

        self._edges = road_network.edge_positions()

    # ── public API ────────────────────────────────────────────────────
    def generate(self, timestep: int = 0) -> List[Vehicle]:
        """Spawn a batch of new vehicles for the current timestep.

        Returns a list of Vehicle objects with pre-computed paths.
        """
        rate = self._effective_rate(timestep)
        vehicles: List[Vehicle] = []

        for edge in self._edges:
            if random.random() > rate:
                continue

            # Pick a random destination that isn't the origin
            dest = self._random_destination(exclude=edge)
            if dest is None:
                continue

            path = self.network.shortest_path(edge, dest)
            if len(path) < 2:
                continue

            is_emergency = random.random() < self.emergency_prob
            speed = self.weather_speed_factor * (1.0 if not is_emergency else 1.3)

            v = Vehicle(
                origin=edge,
                destination=dest,
                speed=speed,
                is_emergency=is_emergency,
            )
            v.position = edge
            v.path = path
            v.path_index = 0
            vehicles.append(v)

        return vehicles

    # ── configuration setters ─────────────────────────────────────────
    def set_weather(self, factor: float) -> None:
        """Update weather speed factor (0.0–1.0)."""
        self.weather_speed_factor = max(0.1, min(1.0, factor))

    def set_rush_hour(self, enabled: bool) -> None:
        self.rush_hour_enabled = enabled

    # ── internals ─────────────────────────────────────────────────────
    def _effective_rate(self, timestep: int) -> float:
        """Compute the spawn rate, optionally modulated by rush-hour pattern."""
        if not self.rush_hour_enabled:
            return self.base_spawn_rate
        # Sinusoidal rush-hour: peak at t ≈ 75 and t ≈ 225
        cycle = np.sin(2 * np.pi * timestep / 150)
        factor = 1.0 + 0.6 * max(cycle, 0)  # 1.0 – 1.6×
        return min(self.base_spawn_rate * factor, 0.9)

    def _random_destination(
        self, exclude: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        candidates = [e for e in self._edges if e != exclude]
        return random.choice(candidates) if candidates else None

    def __repr__(self) -> str:
        return (
            f"TrafficGenerator(rate={self.base_spawn_rate}, "
            f"emergency={self.emergency_prob}, "
            f"rush_hour={self.rush_hour_enabled})"
        )
