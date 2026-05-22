"""State encoder — converts intersection state into flat observation vectors."""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .intersection import Intersection, PHASE_NS_GREEN, PHASE_EW_GREEN


# Observation vector layout:
# [NorthQ, SouthQ, EastQ, WestQ, Phase, PhaseTime, EmergencyFlag]
OBS_DIM = 7


class StateEncoder:
    """Encodes an intersection's state into a fixed-length numeric vector.

    Parameters
    ----------
    max_queue : int
        Maximum queue length used for normalisation.
    max_phase_time : int
        Maximum phase timer used for normalisation.
    """

    def __init__(self, max_queue: int = 20, max_phase_time: int = 50):
        self.max_queue = max_queue
        self.max_phase_time = max_phase_time
        self.obs_dim = OBS_DIM

    def encode(self, intersection: Intersection) -> np.ndarray:
        """Return a float32 vector of shape ``(OBS_DIM,)``."""
        ql = intersection.queue_lengths()
        obs = np.array(
            [
                ql["north"] / self.max_queue,
                ql["south"] / self.max_queue,
                ql["east"] / self.max_queue,
                ql["west"] / self.max_queue,
                float(intersection.phase),          # 0 or 1
                intersection.phase_timer / self.max_phase_time,
                float(intersection.has_emergency),  # 0 or 1
            ],
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0)

    def observation_shape(self) -> Tuple[int, ...]:
        return (self.obs_dim,)

    def __repr__(self) -> str:
        return f"StateEncoder(obs_dim={self.obs_dim})"
