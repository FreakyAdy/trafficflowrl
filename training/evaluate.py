"""Evaluation script — loads a trained PPO checkpoint and runs test episodes."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from env.city_env import CityTrafficEnv
from agents.ppo_agent import PPOAgent
from training.config import TrainingConfig
from utils.seed import set_global_seed


def evaluate(
    cfg: TrainingConfig | None = None,
    checkpoint_path: str | None = None,
    n_episodes: int = 20,
    render: bool = False,
    verbose: bool = True,
) -> Dict[str, float]:
    """Evaluate a trained PPO agent.

    Parameters
    ----------
    cfg : TrainingConfig, optional
    checkpoint_path : str, optional
        Path to ``.pt`` checkpoint.  Defaults to ``checkpoints/ppo_traffic_best.pt``.
    n_episodes : int
        Number of evaluation episodes.
    render : bool
        If ``True``, render with Pygame (requires display).
    verbose : bool
        Print per-episode stats.

    Returns
    -------
    stats : dict
        Aggregated evaluation statistics.
    """
    if cfg is None:
        cfg = TrainingConfig()

    if checkpoint_path is None:
        checkpoint_path = os.path.join(cfg.checkpoint_dir, "ppo_traffic_best.pt")

    set_global_seed(cfg.seed)

    env = CityTrafficEnv(
        grid_rows=cfg.grid_rows,
        grid_cols=cfg.grid_cols,
        max_steps=cfg.max_steps_per_episode,
        base_spawn_rate=cfg.base_spawn_rate,
        emergency_prob=cfg.emergency_prob,
        rush_hour=cfg.enable_rush_hour,
        weather_speed=cfg.weather_speed,
        min_phase_time=cfg.min_phase_time,
        render_mode="human" if render else None,
    )

    agent = PPOAgent(
        obs_dim_per_intersection=cfg.obs_dim_per_intersection,
        num_actions=3,
        n_intersections=cfg.n_intersections,
        device=cfg.device,
    )

    if os.path.exists(checkpoint_path):
        agent.load(checkpoint_path)
        if verbose:
            print(f"[OK] Loaded checkpoint: {checkpoint_path}")
    else:
        if verbose:
            print(f"[WARN] No checkpoint found at {checkpoint_path} -- using random policy")

    rewards: List[float] = []
    wait_times: List[float] = []
    cleared: List[int] = []

    for ep in range(1, n_episodes + 1):
        obs, info = env.reset(seed=cfg.seed + ep if cfg.seed else None)
        ep_reward = 0.0
        done = False

        while not done:
            actions, _, _ = agent.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(actions)
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)
        wait_times.append(info.get("avg_waiting_time", 0))
        cleared.append(info.get("cleared_vehicles", 0))

        if verbose:
            print(
                f"  Episode {ep:>3}/{n_episodes}  "
                f"R={ep_reward:>8.2f}  "
                f"Wait={info.get('avg_waiting_time', 0):>6.2f}  "
                f"Cleared={info.get('cleared_vehicles', 0)}"
            )

    stats = {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_wait_time": float(np.mean(wait_times)),
        "mean_cleared": float(np.mean(cleared)),
        "max_reward": float(np.max(rewards)),
        "min_reward": float(np.min(rewards)),
    }

    if verbose:
        print("\n" + "=" * 55)
        print("  Evaluation Summary")
        print("=" * 55)
        for k, v in stats.items():
            print(f"  {k:<20s}: {v:>10.2f}")
        print("=" * 55)

    env.close()
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate TrafficFlowRL PPO agent")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--grid", type=int, default=3)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    config = TrainingConfig(
        grid_rows=args.grid,
        grid_cols=args.grid,
        device=args.device,
    )
    evaluate(config, checkpoint_path=args.checkpoint, n_episodes=args.episodes, render=args.render)
