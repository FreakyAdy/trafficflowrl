"""Vehicle entity for the city traffic simulation."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Vehicle:
    """Represents a single vehicle moving through the road network.

    Attributes
    ----------
    origin : Tuple[int, int]
        Grid coordinates where the vehicle entered the city.
    destination : Tuple[int, int]
        Grid coordinates the vehicle is trying to reach.
    speed : float
        Base movement speed (cells per step).  Reduced by weather, etc.
    is_emergency : bool
        If ``True`` the vehicle is an ambulance / fire-truck and must
        receive priority treatment.
    """

    origin: Tuple[int, int]
    destination: Tuple[int, int]
    speed: float = 1.0
    is_emergency: bool = False

    # ── runtime state ──────────────────────────────────────────────────
    uid: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    position: Tuple[int, int] = (0, 0)          # current intersection
    direction: str = "south"                      # N/S/E/W heading
    path: List[Tuple[int, int]] = field(default_factory=list)
    path_index: int = 0
    waiting_time: int = 0                         # timesteps spent waiting
    total_travel_time: int = 0                    # timesteps alive
    cleared: bool = False                         # reached destination?

    # ── helpers ────────────────────────────────────────────────────────
    def current_intersection(self) -> Tuple[int, int]:
        """Return the intersection the vehicle is currently at or heading to."""
        if self.path_index < len(self.path):
            return self.path[self.path_index]
        return self.destination

    def next_intersection(self) -> Tuple[int, int] | None:
        """Return the next intersection on the path, or ``None``."""
        nxt = self.path_index + 1
        if nxt < len(self.path):
            return self.path[nxt]
        return None

    def advance(self) -> bool:
        """Move the vehicle one step along its path.

        Returns ``True`` when the vehicle has reached its destination.
        """
        self.total_travel_time += 1
        self.path_index += 1
        if self.path_index < len(self.path):
            self.position = self.path[self.path_index]
            return False
        # Reached destination
        self.cleared = True
        self.position = self.destination
        return True

    def wait(self) -> None:
        """Record one timestep of waiting (red-light / congestion)."""
        self.waiting_time += 1
        self.total_travel_time += 1

    def heading_direction(self) -> str:
        """Compute the cardinal direction the vehicle is heading *into*
        the current intersection, based on where it came from."""
        nxt = self.next_intersection()
        cur = self.current_intersection()
        if nxt is None:
            return self.direction
        dr = nxt[0] - cur[0]
        dc = nxt[1] - cur[1]
        if dr == -1:
            return "north"
        if dr == 1:
            return "south"
        if dc == 1:
            return "east"
        if dc == -1:
            return "west"
        return self.direction

    def incoming_direction(self) -> str:
        """The direction the vehicle is arriving *from* at the current
        intersection.  E.g. a vehicle moving south arrives from the north."""
        prev_idx = self.path_index - 1
        if prev_idx < 0 or prev_idx >= len(self.path):
            return self.direction
        prev = self.path[prev_idx]
        cur = self.current_intersection()
        dr = cur[0] - prev[0]
        dc = cur[1] - prev[1]
        if dr == 1:
            return "north"   # came from north
        if dr == -1:
            return "south"
        if dc == 1:
            return "west"
        if dc == -1:
            return "east"
        return self.direction

    def __repr__(self) -> str:
        tag = "🚑" if self.is_emergency else "🚗"
        return (
            f"{tag} Vehicle({self.uid}, pos={self.position}, "
            f"dest={self.destination}, wait={self.waiting_time})"
        )
