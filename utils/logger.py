"""Training logger — records episode metrics and exports them."""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional


class TrainingLogger:
    """Simple file-based logger for training metrics.

    Parameters
    ----------
    log_dir : str
        Directory to write log files into.
    """

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self._csv_path = os.path.join(log_dir, "training_log.csv")
        self._csv_file = None
        self._writer = None
        self._header_written = False

    def log_episode(
        self,
        episode: int,
        reward: float,
        avg_wait: float,
        cleared: int,
        metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        """Append one row to the CSV log."""
        row = {
            "episode": episode,
            "reward": reward,
            "avg_wait_time": avg_wait,
            "vehicles_cleared": cleared,
        }
        if metrics:
            row.update(metrics)

        if self._csv_file is None:
            self._csv_file = open(self._csv_path, "w", newline="")
            self._writer = csv.DictWriter(self._csv_file, fieldnames=list(row.keys()))
            self._writer.writeheader()
            self._header_written = True

        self._writer.writerow(row)  # type: ignore[union-attr]
        self._csv_file.flush()

    def save_history(self, history: Dict[str, List[float]]) -> None:
        """Dump the entire training history as JSON."""
        path = os.path.join(self.log_dir, "training_history.json")
        with open(path, "w") as f:
            json.dump(history, f, indent=2)

    def close(self) -> None:
        if self._csv_file:
            self._csv_file.close()

    def __del__(self):
        self.close()
