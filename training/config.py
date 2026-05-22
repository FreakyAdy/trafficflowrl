"""Training and evaluation configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """Central configuration for all training hyper-parameters."""

    # ── Environment ───────────────────────────────────────────────────
    grid_rows: int = 3
    grid_cols: int = 3
    max_steps_per_episode: int = 300
    base_spawn_rate: float = 0.3
    emergency_prob: float = 0.05
    rush_hour: bool = False
    weather_speed: float = 1.0
    min_phase_time: int = 3

    # ── Training ──────────────────────────────────────────────────────
    total_episodes: int = 1000
    gamma: float = 0.99
    learning_rate: float = 3e-4
    batch_size: int = 64
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    update_every: int = 1  # update after every N episodes

    # ── Logging ───────────────────────────────────────────────────────
    log_interval: int = 10       # print every N episodes
    save_interval: int = 100     # checkpoint every N episodes
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    # ── Device ────────────────────────────────────────────────────────
    device: str = "cpu"  # or "cuda"

    # ── Seed ──────────────────────────────────────────────────────────
    seed: Optional[int] = 42

    # ── Evaluation ────────────────────────────────────────────────────
    eval_episodes: int = 20
    eval_render: bool = False

    # ── Bonus features ────────────────────────────────────────────────
    enable_rush_hour: bool = False
    enable_weather: bool = False
    weather_change_interval: int = 50  # steps between weather changes

    @property
    def n_intersections(self) -> int:
        return self.grid_rows * self.grid_cols

    @property
    def obs_dim_per_intersection(self) -> int:
        return 7

    @property
    def total_obs_dim(self) -> int:
        return self.n_intersections * self.obs_dim_per_intersection
