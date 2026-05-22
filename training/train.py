"""Training loop for TrafficFlowRL with PPO."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

# ── Ensure the project root is importable when run as a script ────────
_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from env.city_env import CityTrafficEnv
from agents.ppo_agent import PPOAgent
from training.config import TrainingConfig
from utils.logger import TrainingLogger
from utils.seed import set_global_seed


def train(cfg: TrainingConfig | None = None) -> Dict[str, List[float]]:
    """Run the full PPO training loop.

    Parameters
    ----------
    cfg : TrainingConfig, optional
        If ``None``, uses default hyper-parameters.

    Returns
    -------
    history : dict
        Keys: ``episode_rewards``, ``avg_wait_times``, ``vehicles_cleared``,
        ``policy_losses``, ``value_losses``.
    """
    if cfg is None:
        cfg = TrainingConfig()

    set_global_seed(cfg.seed)

    # ── Environment ───────────────────────────────────────────────────
    env = CityTrafficEnv(
        grid_rows=cfg.grid_rows,
        grid_cols=cfg.grid_cols,
        max_steps=cfg.max_steps_per_episode,
        base_spawn_rate=cfg.base_spawn_rate,
        emergency_prob=cfg.emergency_prob,
        rush_hour=cfg.enable_rush_hour,
        weather_speed=cfg.weather_speed,
        min_phase_time=cfg.min_phase_time,
    )

    # ── Agent ─────────────────────────────────────────────────────────
    agent = PPOAgent(
        obs_dim_per_intersection=cfg.obs_dim_per_intersection,
        num_actions=3,
        n_intersections=cfg.n_intersections,
        lr=cfg.learning_rate,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        entropy_coef=cfg.entropy_coef,
        value_coef=cfg.value_coef,
        max_grad_norm=cfg.max_grad_norm,
        n_epochs=cfg.n_epochs,
        batch_size=cfg.batch_size,
        device=cfg.device,
    )

    logger = TrainingLogger(log_dir=cfg.log_dir)

    # ── History ───────────────────────────────────────────────────────
    history: Dict[str, List[float]] = {
        "episode_rewards": [],
        "avg_wait_times": [],
        "vehicles_cleared": [],
        "policy_losses": [],
        "value_losses": [],
    }

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    best_reward = -float("inf")

    print("=" * 70)
    print("  TrafficFlowRL — PPO Training")
    print(f"  Grid: {cfg.grid_rows}×{cfg.grid_cols}  |  "
          f"Episodes: {cfg.total_episodes}  |  "
          f"Max steps: {cfg.max_steps_per_episode}")
    print(f"  Device: {cfg.device}  |  LR: {cfg.learning_rate}")
    print("=" * 70)

    t_start = time.time()

    for episode in range(1, cfg.total_episodes + 1):
        obs, info = env.reset(seed=cfg.seed + episode if cfg.seed else None)
        episode_reward = 0.0
        done = False

        while not done:
            # Weather variation
            if cfg.enable_weather and env.current_step % cfg.weather_change_interval == 0:
                new_weather = np.random.uniform(0.5, 1.0)
                env.traffic_gen.set_weather(new_weather)

            actions, log_probs, values = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(actions)
            done = terminated or truncated

            agent.store_transition(obs, actions, log_probs, reward, values, done)
            obs = next_obs
            episode_reward += reward

        # ── PPO Update ────────────────────────────────────────────────
        if episode % cfg.update_every == 0:
            metrics = agent.update()
        else:
            metrics = {}

        # ── Record history ────────────────────────────────────────────
        history["episode_rewards"].append(episode_reward)
        history["avg_wait_times"].append(info.get("avg_waiting_time", 0))
        history["vehicles_cleared"].append(info.get("cleared_vehicles", 0))
        history["policy_losses"].append(metrics.get("policy_loss", 0))
        history["value_losses"].append(metrics.get("value_loss", 0))

        logger.log_episode(
            episode=episode,
            reward=episode_reward,
            avg_wait=info.get("avg_waiting_time", 0),
            cleared=info.get("cleared_vehicles", 0),
            metrics=metrics,
        )

        # ── Console output ────────────────────────────────────────────
        if episode % cfg.log_interval == 0:
            elapsed = time.time() - t_start
            avg_r = np.mean(history["episode_rewards"][-cfg.log_interval:])
            avg_w = np.mean(history["avg_wait_times"][-cfg.log_interval:])
            avg_c = np.mean(history["vehicles_cleared"][-cfg.log_interval:])
            print(
                f"[Ep {episode:>5}/{cfg.total_episodes}]  "
                f"R={avg_r:>8.2f}  "
                f"Wait={avg_w:>6.2f}  "
                f"Cleared={avg_c:>6.1f}  "
                f"PL={metrics.get('policy_loss', 0):.4f}  "
                f"VL={metrics.get('value_loss', 0):.4f}  "
                f"({elapsed:.0f}s)"
            )

        # ── Checkpoints ───────────────────────────────────────────────
        if episode % cfg.save_interval == 0:
            ckpt_path = os.path.join(
                cfg.checkpoint_dir, f"ppo_traffic_ep{episode}.pt"
            )
            agent.save(ckpt_path)
            print(f"  [SAVE] Checkpoint -> {ckpt_path}")

        if episode_reward > best_reward:
            best_reward = episode_reward
            best_path = os.path.join(cfg.checkpoint_dir, "ppo_traffic_best.pt")
            agent.save(best_path)

    total_time = time.time() - t_start
    print("=" * 70)
    print(f"  Training complete in {total_time:.1f}s")
    print(f"  Best episode reward: {best_reward:.2f}")
    print("=" * 70)

    # Save final model
    final_path = os.path.join(cfg.checkpoint_dir, "ppo_traffic_final.pt")
    agent.save(final_path)

    logger.save_history(history)
    return history


# ── CLI entry-point ───────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train TrafficFlowRL PPO agent")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--grid", type=int, default=3, help="Grid size (NxN)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--rush-hour", action="store_true")
    parser.add_argument("--weather", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = TrainingConfig(
        grid_rows=args.grid,
        grid_cols=args.grid,
        total_episodes=args.episodes,
        learning_rate=args.lr,
        max_steps_per_episode=args.max_steps,
        enable_rush_hour=args.rush_hour,
        enable_weather=args.weather,
        device=args.device,
        seed=args.seed,
    )
    train(config)
