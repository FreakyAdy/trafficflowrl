"""Pygame-based real-time city traffic visualizer.

Usage
-----
Run directly::

    python visualization/city_visualizer.py [--checkpoint path] [--grid 3]

Or import and use programmatically::

    from visualization.city_visualizer import CityVisualizer
    vis = CityVisualizer(env)
    vis.run()
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

from env.city_env import CityTrafficEnv
from env.intersection import PHASE_NS_GREEN, PHASE_EW_GREEN
from agents.ppo_agent import PPOAgent
from training.config import TrainingConfig


# ── Color palette ─────────────────────────────────────────────────────
BLACK       = (18, 18, 24)
DARK_GRAY   = (35, 35, 50)
ROAD_COLOR  = (55, 55, 75)
ROAD_MARK   = (80, 80, 100)
GREEN_LIGHT = (0, 230, 118)
RED_LIGHT   = (255, 61, 87)
YELLOW_LIGHT = (255, 214, 10)
CAR_COLOR   = (100, 180, 255)
EMERGENCY   = (255, 56, 56)
EMERG_GLOW  = (255, 56, 56, 80)
TEXT_COLOR   = (220, 220, 240)
PANEL_BG    = (28, 28, 40)
ACCENT      = (110, 90, 255)
QUEUE_BAR   = (0, 200, 180)
BORDER      = (60, 60, 85)


class CityVisualizer:
    """Renders the CityTrafficEnv in real-time using Pygame.

    Parameters
    ----------
    env : CityTrafficEnv
        The environment instance to visualise.
    agent : PPOAgent or None
        If provided, the agent selects actions; otherwise random.
    cell_size : int
        Pixel size of each intersection cell.
    fps : int
        Target frames per second.
    """

    def __init__(
        self,
        env: CityTrafficEnv,
        agent: Optional[PPOAgent] = None,
        cell_size: int = 180,
        fps: int = 8,
    ):
        if not PYGAME_AVAILABLE:
            raise ImportError("Pygame is required for visualisation: pip install pygame")

        self.env = env
        self.agent = agent
        self.cell_size = cell_size
        self.fps = fps

        self.rows = env.grid_rows
        self.cols = env.grid_cols

        # Layout
        self.grid_w = self.cols * cell_size
        self.grid_h = self.rows * cell_size
        self.panel_w = 300
        self.width = self.grid_w + self.panel_w
        self.height = max(self.grid_h, 600)

        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None
        self.font: Optional[pygame.font.Font] = None
        self.font_sm: Optional[pygame.font.Font] = None
        self.font_lg: Optional[pygame.font.Font] = None

        self._step = 0
        self._episode_reward = 0.0
        self._running = False

    # ==================================================================
    # Main loop
    # ==================================================================
    def run(self, max_steps: int = 500) -> None:
        """Launch the Pygame window and run the simulation loop."""
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("TrafficFlowRL — City Visualizer")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Consolas", 14)
        self.font_sm = pygame.font.SysFont("Consolas", 12)
        self.font_lg = pygame.font.SysFont("Consolas", 22, bold=True)

        obs, info = self.env.reset()
        self._step = 0
        self._episode_reward = 0.0
        self._running = True

        while self._running and self._step < max_steps:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self._running = False
                    elif event.key == pygame.K_r:
                        obs, info = self.env.reset()
                        self._step = 0
                        self._episode_reward = 0.0

            # Action
            if self.agent is not None:
                actions, _, _ = self.agent.select_action(obs)
            else:
                actions = self.env.action_space.sample()

            obs, reward, terminated, truncated, info = self.env.step(actions)
            self._step += 1
            self._episode_reward += reward

            # Draw
            self._draw(info, actions)
            self.clock.tick(self.fps)

            if terminated or truncated:
                obs, info = self.env.reset()
                self._step = 0
                self._episode_reward = 0.0

        pygame.quit()

    # ==================================================================
    # Drawing
    # ==================================================================
    def _draw(self, info: dict, actions: np.ndarray) -> None:
        self.screen.fill(BLACK)
        self._draw_roads()
        self._draw_intersections(actions)
        self._draw_vehicles()
        self._draw_panel(info)
        pygame.display.flip()

    def _draw_roads(self) -> None:
        cs = self.cell_size
        road_w = cs // 3

        # Horizontal roads
        for r in range(self.rows):
            y = r * cs + cs // 2
            pygame.draw.rect(self.screen, ROAD_COLOR, (0, y - road_w // 2, self.grid_w, road_w))
            # Centre dashes
            for x in range(0, self.grid_w, 30):
                pygame.draw.rect(self.screen, ROAD_MARK, (x, y - 1, 15, 2))

        # Vertical roads
        for c in range(self.cols):
            x = c * cs + cs // 2
            pygame.draw.rect(self.screen, ROAD_COLOR, (x - road_w // 2, 0, road_w, self.grid_h))
            for y in range(0, self.grid_h, 30):
                pygame.draw.rect(self.screen, ROAD_MARK, (x - 1, y, 2, 15))

    def _draw_intersections(self, actions: np.ndarray) -> None:
        cs = self.cell_size
        ix_list = self.env.road_network.all_intersections()

        for idx, ix in enumerate(ix_list):
            cx = ix.col * cs + cs // 2
            cy = ix.row * cs + cs // 2
            radius = cs // 5

            # Intersection circle
            pygame.draw.circle(self.screen, DARK_GRAY, (cx, cy), radius)
            pygame.draw.circle(self.screen, BORDER, (cx, cy), radius, 2)

            # Traffic light indicators
            ns_color = GREEN_LIGHT if ix.phase == PHASE_NS_GREEN else RED_LIGHT
            ew_color = GREEN_LIGHT if ix.phase == PHASE_EW_GREEN else RED_LIGHT

            light_r = 6
            # North-South lights
            pygame.draw.circle(self.screen, ns_color, (cx, cy - radius - 10), light_r)
            pygame.draw.circle(self.screen, ns_color, (cx, cy + radius + 10), light_r)
            # East-West lights
            pygame.draw.circle(self.screen, ew_color, (cx - radius - 10, cy), light_r)
            pygame.draw.circle(self.screen, ew_color, (cx + radius + 10, cy), light_r)

            # Queue bars
            ql = ix.queue_lengths()
            bar_max = 40
            directions = [("north", 0, -1), ("south", 0, 1), ("east", 1, 0), ("west", -1, 0)]
            for dname, dx, dy in directions:
                count = ql.get(dname, 0)
                if count == 0:
                    continue
                bar_len = min(count * 6, bar_max)
                bx = cx + dx * (radius + 18)
                by = cy + dy * (radius + 18)
                if dx != 0:
                    pygame.draw.rect(
                        self.screen, QUEUE_BAR,
                        (bx, by - 3, bar_len * dx, 6),
                    )
                else:
                    pygame.draw.rect(
                        self.screen, QUEUE_BAR,
                        (bx - 3, by, 6, bar_len * dy),
                    )

            # Emergency indicator
            if ix.has_emergency:
                glow_surf = pygame.Surface((radius * 3, radius * 3), pygame.SRCALPHA)
                pygame.draw.circle(glow_surf, (255, 56, 56, 60), (radius * 3 // 2, radius * 3 // 2), radius * 3 // 2)
                self.screen.blit(glow_surf, (cx - radius * 3 // 2, cy - radius * 3 // 2))
                label = self.font_sm.render("🚨", True, EMERGENCY)
                self.screen.blit(label, (cx - 8, cy - 8))

    def _draw_vehicles(self) -> None:
        cs = self.cell_size
        for v in self.env.vehicles:
            if v.cleared:
                continue
            vx = v.position[1] * cs + cs // 2
            vy = v.position[0] * cs + cs // 2

            # Slight offset based on uid to avoid overlap
            offset = hash(v.uid) % 20 - 10
            vx += offset
            vy += offset % 15 - 7

            color = EMERGENCY if v.is_emergency else CAR_COLOR
            size = 7 if v.is_emergency else 5
            pygame.draw.circle(self.screen, color, (vx, vy), size)

            if v.is_emergency:
                # Pulsing glow
                pulse = abs((self._step * 8 + hash(v.uid)) % 20 - 10) + 5
                glow = pygame.Surface((pulse * 2, pulse * 2), pygame.SRCALPHA)
                pygame.draw.circle(glow, (255, 56, 56, 40), (pulse, pulse), pulse)
                self.screen.blit(glow, (vx - pulse, vy - pulse))

    def _draw_panel(self, info: dict) -> None:
        """Draw the stats panel on the right side."""
        px = self.grid_w
        # Panel background
        pygame.draw.rect(self.screen, PANEL_BG, (px, 0, self.panel_w, self.height))
        pygame.draw.line(self.screen, BORDER, (px, 0), (px, self.height), 2)

        y = 20
        title = self.font_lg.render("TrafficFlowRL", True, ACCENT)
        self.screen.blit(title, (px + 20, y))
        y += 40

        # Divider
        pygame.draw.line(self.screen, BORDER, (px + 10, y), (px + self.panel_w - 10, y))
        y += 15

        stats = [
            ("Step", str(self._step)),
            ("Episode Reward", f"{self._episode_reward:.1f}"),
            ("Active Vehicles", str(info.get("active_vehicles", 0))),
            ("Cleared", str(info.get("cleared_vehicles", 0))),
            ("Avg Wait Time", f"{info.get('avg_waiting_time', 0):.2f}"),
            ("Total Waiting", str(info.get("total_waiting_time", 0))),
        ]

        for label, value in stats:
            lbl = self.font.render(label, True, TEXT_COLOR)
            val = self.font.render(value, True, GREEN_LIGHT)
            self.screen.blit(lbl, (px + 20, y))
            self.screen.blit(val, (px + self.panel_w - 80, y))
            y += 24

        y += 10
        pygame.draw.line(self.screen, BORDER, (px + 10, y), (px + self.panel_w - 10, y))
        y += 15

        # Intersection details
        header = self.font.render("Intersections", True, ACCENT)
        self.screen.blit(header, (px + 20, y))
        y += 22

        for ix_info in self.env.get_intersection_info():
            pos = ix_info["pos"]
            ql = ix_info["queue_lengths"]
            phase_str = "NS" if ix_info["phase"] == 0 else "EW"
            emg = " 🚨" if ix_info["has_emergency"] else ""
            total_q = ix_info["total_queue"]

            line = f"({pos[0]},{pos[1]}) {phase_str} Q={total_q}{emg}"
            color = EMERGENCY if ix_info["has_emergency"] else TEXT_COLOR
            txt = self.font_sm.render(line, True, color)
            self.screen.blit(txt, (px + 20, y))
            y += 18
            if y > self.height - 60:
                break

        # Controls hint
        hint = self.font_sm.render("[R] Reset  [ESC] Quit", True, (120, 120, 150))
        self.screen.blit(hint, (px + 20, self.height - 30))


# ── CLI entry-point ───────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualise TrafficFlowRL")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--grid", type=int, default=3)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--cell-size", type=int, default=180)
    args = parser.parse_args()

    cfg = TrainingConfig(grid_rows=args.grid, grid_cols=args.grid)

    env = CityTrafficEnv(
        grid_rows=cfg.grid_rows,
        grid_cols=cfg.grid_cols,
        max_steps=args.steps,
        base_spawn_rate=cfg.base_spawn_rate,
        emergency_prob=cfg.emergency_prob,
    )

    agent = None
    ckpt = args.checkpoint or os.path.join(cfg.checkpoint_dir, "ppo_traffic_best.pt")
    if os.path.exists(ckpt):
        agent = PPOAgent(
            obs_dim_per_intersection=cfg.obs_dim_per_intersection,
            n_intersections=cfg.n_intersections,
        )
        agent.load(ckpt)
        print(f"[OK] Loaded agent from {ckpt}")
    else:
        print("[WARN] No checkpoint found -- running with random actions")

    vis = CityVisualizer(env, agent=agent, cell_size=args.cell_size, fps=args.fps)
    vis.run(max_steps=args.steps)
