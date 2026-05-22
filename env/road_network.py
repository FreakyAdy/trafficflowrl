"""Road network — grid graph with shortest-path routing."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx

from .intersection import Intersection


class RoadNetwork:
    """A rectangular grid of intersections connected by bidirectional roads.

    Parameters
    ----------
    rows, cols : int
        Dimensions of the city grid.
    min_phase_time : int
        Minimum green-phase duration for each intersection.
    """

    def __init__(self, rows: int = 3, cols: int = 3, min_phase_time: int = 3):
        self.rows = rows
        self.cols = cols
        self.min_phase_time = min_phase_time

        # Build intersection objects
        self.intersections: Dict[Tuple[int, int], Intersection] = {}
        for r in range(rows):
            for c in range(cols):
                self.intersections[(r, c)] = Intersection(
                    row=r, col=c, min_phase_time=min_phase_time
                )

        # Build NetworkX graph for shortest-path queries
        self.graph = nx.grid_2d_graph(rows, cols)

    # ── accessors ─────────────────────────────────────────────────────
    def get(self, pos: Tuple[int, int]) -> Intersection:
        return self.intersections[pos]

    def all_intersections(self) -> List[Intersection]:
        return list(self.intersections.values())

    def edge_positions(self) -> List[Tuple[int, int]]:
        """Return intersection positions on the border of the grid."""
        edges: List[Tuple[int, int]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                if r == 0 or r == self.rows - 1 or c == 0 or c == self.cols - 1:
                    edges.append((r, c))
        return edges

    # ── routing ───────────────────────────────────────────────────────
    def shortest_path(
        self,
        origin: Tuple[int, int],
        destination: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """Return a list of intersection positions from *origin* to
        *destination* (inclusive) using BFS shortest path."""
        try:
            return nx.shortest_path(self.graph, origin, destination)
        except nx.NetworkXNoPath:
            return [origin]

    def neighbours(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        return list(self.graph.neighbors(pos))

    # ── reset ─────────────────────────────────────────────────────────
    def reset(self) -> None:
        for ix in self.intersections.values():
            ix.reset()

    def __repr__(self) -> str:
        return f"RoadNetwork({self.rows}x{self.cols}, {len(self.intersections)} intersections)"
