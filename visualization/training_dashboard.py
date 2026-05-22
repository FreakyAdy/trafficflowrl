"""Matplotlib training dashboard — plots key metrics from a training run.

Usage
-----
::

    python visualization/training_dashboard.py [--log-dir logs]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

try:
    import matplotlib
    matplotlib.use("TkAgg")  # non-blocking backend
except Exception:
    pass

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def _smooth(values: List[float], window: int = 20) -> np.ndarray:
    """Simple moving-average smoother."""
    if len(values) < window:
        return np.array(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


class TrainingDashboard:
    """Generates a multi-panel training dashboard from logged history.

    Parameters
    ----------
    history : dict
        Keys: ``episode_rewards``, ``avg_wait_times``, ``vehicles_cleared``,
        ``policy_losses``, ``value_losses``.
    smooth_window : int
        Moving-average window for smoothed curves.
    """

    def __init__(
        self,
        history: Optional[Dict[str, List[float]]] = None,
        smooth_window: int = 20,
    ):
        self.history = history or {}
        self.smooth_window = smooth_window

    def load_from_file(self, path: str) -> None:
        """Load history from a JSON file produced by the training loop."""
        with open(path) as f:
            self.history = json.load(f)

    def plot(self, save_path: Optional[str] = None, show: bool = True) -> None:
        """Render the dashboard."""
        fig = plt.figure(figsize=(16, 10), facecolor="#121218")
        fig.suptitle(
            "TrafficFlowRL — Training Dashboard",
            fontsize=18,
            fontweight="bold",
            color="#6e5aff",
            y=0.98,
        )

        gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)
        axes_specs = [
            (gs[0, 0], "Episode Reward", "episode_rewards", "#00e676"),
            (gs[0, 1], "Avg Wait Time", "avg_wait_times", "#ff3d57"),
            (gs[0, 2], "Vehicles Cleared", "vehicles_cleared", "#64b5f6"),
            (gs[1, 0], "Policy Loss", "policy_losses", "#ffab00"),
            (gs[1, 1], "Value Loss", "value_losses", "#e040fb"),
        ]

        for spec, title, key, color in axes_specs:
            ax = fig.add_subplot(spec)
            self._style_ax(ax, title)
            data = self.history.get(key, [])
            if not data:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                        ha="center", va="center", color="#888", fontsize=12)
                continue
            episodes = list(range(1, len(data) + 1))
            ax.plot(episodes, data, alpha=0.25, color=color, linewidth=0.8)
            smoothed = _smooth(data, self.smooth_window)
            sm_x = list(range(self.smooth_window, self.smooth_window + len(smoothed)))
            ax.plot(sm_x, smoothed, color=color, linewidth=2)
            ax.set_xlabel("Episode", color="#aaa", fontsize=9)

        # Summary text panel
        ax_summary = fig.add_subplot(gs[1, 2])
        ax_summary.set_facecolor("#1c1c28")
        ax_summary.set_xticks([])
        ax_summary.set_yticks([])
        for spine in ax_summary.spines.values():
            spine.set_color("#3c3c55")

        rewards = self.history.get("episode_rewards", [])
        waits = self.history.get("avg_wait_times", [])
        cleared = self.history.get("vehicles_cleared", [])

        summary_lines = [
            f"Total Episodes: {len(rewards)}",
            f"Best Reward:    {max(rewards):.2f}" if rewards else "Best Reward: N/A",
            f"Final Reward:   {rewards[-1]:.2f}" if rewards else "Final Reward: N/A",
            f"Avg Wait (last 50): {np.mean(waits[-50:]):.2f}" if waits else "Avg Wait: N/A",
            f"Avg Cleared (last 50): {np.mean(cleared[-50:]):.1f}" if cleared else "Avg Cleared: N/A",
        ]

        ax_summary.set_title("Summary", color="#6e5aff", fontsize=12, fontweight="bold",
                             pad=10)
        for i, line in enumerate(summary_lines):
            ax_summary.text(
                0.1, 0.85 - i * 0.16, line,
                transform=ax_summary.transAxes,
                fontsize=11, color="#ddd", fontfamily="monospace",
            )

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
            print(f"[SAVED] Dashboard -> {save_path}")

        if show:
            plt.show()

    @staticmethod
    def _style_ax(ax, title: str) -> None:
        ax.set_facecolor("#1c1c28")
        ax.set_title(title, color="#ccc", fontsize=12, fontweight="bold", pad=8)
        ax.tick_params(colors="#888", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#3c3c55")
        ax.grid(True, alpha=0.15, color="#555")


# ── CLI entry-point ───────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TrafficFlowRL Training Dashboard")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--save", type=str, default=None, help="Save path for PNG")
    args = parser.parse_args()

    history_path = os.path.join(args.log_dir, "training_history.json")
    if not os.path.exists(history_path):
        print(f"[ERROR] No history file found at {history_path}")
        print("   Run training first: python training/train.py")
        sys.exit(1)

    dashboard = TrainingDashboard()
    dashboard.load_from_file(history_path)
    dashboard.plot(save_path=args.save)
