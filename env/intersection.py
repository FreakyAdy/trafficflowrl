"""Intersection model — traffic light phases, queues, and vehicle management."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .vehicle import Vehicle


# Traffic-light phases
PHASE_NS_GREEN = 0   # North-South green  (East-West red)
PHASE_EW_GREEN = 1   # East-West green    (North-South red)
PHASE_KEEP     = 2   # Keep current phase (no-op action)

PHASE_NAMES = {
    PHASE_NS_GREEN: "NS-Green",
    PHASE_EW_GREEN: "EW-Green",
}


@dataclass
class Intersection:
    """A single intersection in the city grid.

    Parameters
    ----------
    row, col : int
        Grid position of this intersection.
    min_phase_time : int
        Minimum timesteps a phase must be active before switching.
    """

    row: int
    col: int
    min_phase_time: int = 3

    # ── state ──────────────────────────────────────────────────────────
    phase: int = PHASE_NS_GREEN
    phase_timer: int = 0          # timesteps since last phase change
    switch_count: int = 0         # total phase switches (for penalty)

    # Queues keyed by incoming direction
    queues: Dict[str, List[Vehicle]] = field(default_factory=lambda: {
        "north": [],
        "south": [],
        "east": [],
        "west": [],
    })

    # ── properties ────────────────────────────────────────────────────
    @property
    def pos(self) -> Tuple[int, int]:
        return (self.row, self.col)

    @property
    def total_queue_length(self) -> int:
        return sum(len(q) for q in self.queues.values())

    @property
    def has_emergency(self) -> bool:
        """Return ``True`` if *any* queue contains an emergency vehicle."""
        return any(
            v.is_emergency for q in self.queues.values() for v in q
        )

    # ── queue helpers ─────────────────────────────────────────────────
    def queue_lengths(self) -> Dict[str, int]:
        return {d: len(q) for d, q in self.queues.items()}

    def add_vehicle(self, vehicle: Vehicle) -> None:
        """Add *vehicle* to the appropriate directional queue."""
        direction = vehicle.incoming_direction()
        if direction in self.queues:
            self.queues[direction].append(vehicle)

    def green_directions(self) -> List[str]:
        """Return the list of directions that currently have a green light."""
        if self.phase == PHASE_NS_GREEN:
            return ["north", "south"]
        return ["east", "west"]

    # ── phase management ──────────────────────────────────────────────
    def apply_action(self, action: int) -> bool:
        """Apply a discrete traffic-light action.

        Returns ``True`` if the phase actually changed.
        """
        if action == PHASE_KEEP or action == self.phase:
            self.phase_timer += 1
            return False

        # Only allow switch if minimum phase time has elapsed
        if self.phase_timer < self.min_phase_time:
            self.phase_timer += 1
            return False

        self.phase = action
        self.phase_timer = 0
        self.switch_count += 1
        return True

    def tick(self) -> None:
        """Advance the phase timer by one timestep."""
        self.phase_timer += 1

    # ── release vehicles ──────────────────────────────────────────────
    def release_vehicles(self, max_release: int = 2) -> List[Vehicle]:
        """Release up to *max_release* vehicles from green-direction queues.

        Emergency vehicles in *any* queue are always released first
        regardless of the current phase.

        Returns the list of released vehicles.
        """
        released: List[Vehicle] = []

        # Priority pass — emergency vehicles in ANY direction
        for direction in list(self.queues.keys()):
            queue = self.queues[direction]
            emergency_indices = [
                i for i, v in enumerate(queue) if v.is_emergency
            ]
            for idx in reversed(emergency_indices):
                if len(released) >= max_release:
                    break
                released.append(queue.pop(idx))

        if len(released) >= max_release:
            return released

        # Normal pass — release from green directions
        for direction in self.green_directions():
            queue = self.queues[direction]
            while queue and len(released) < max_release:
                released.append(queue.pop(0))

        return released

    def reset(self) -> None:
        """Clear all state for a new episode."""
        self.phase = PHASE_NS_GREEN
        self.phase_timer = 0
        self.switch_count = 0
        for q in self.queues.values():
            q.clear()

    def __repr__(self) -> str:
        ql = self.queue_lengths()
        return (
            f"Intersection({self.row},{self.col}) "
            f"phase={PHASE_NAMES.get(self.phase, '?')} "
            f"timer={self.phase_timer} queues={ql}"
        )
