"""
event_logger.py
----------------
Feature 10 (Event Logging), Feature 11 (Snapshot Saving on HIGH/CRITICAL),
and Feature 12 (Export: CSV / PNG charts / TXT report).

Kept as its own module (separate from the CV pipeline in `crowd_analyzer.py`
and the scoring in `risk_engine.py`) so it can be reused by both `app.py`
and `cli_process_video.py` without pulling in Streamlit as a dependency.
"""

from __future__ import annotations

import csv
import logging
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger("crowdvision.events")

CSV_FIELDS = [
    "timestamp", "frame", "people_count", "density_score", "motion_score",
    "risk_score", "risk_level", "alert", "fps", "inference_time_ms",
]


@dataclass
class AlertRecord:
    timestamp: str
    level: str
    message: str


class EventLogger:
    """Handles risk_log.csv, critical_events/ snapshots, and end-of-session exports."""

    def __init__(self, base_dir: str, csv_path: str = "risk_log.csv",
                 snapshot_dir: str = "critical_events", snapshot_cooldown: float = 4.0):
        self.base_dir = base_dir
        self.csv_path = os.path.join(base_dir, csv_path)
        self.snapshot_dir = os.path.join(base_dir, snapshot_dir)
        os.makedirs(self.snapshot_dir, exist_ok=True)
        self.snapshot_cooldown = snapshot_cooldown

        self._event_count = 0
        self._last_snapshot_time = 0.0
        self.alert_history: List[AlertRecord] = []
        self.saved_events: List[str] = []

        self._csv_initialized = False

    # ------------------------------------------------------------------ #
    # CSV logging
    # ------------------------------------------------------------------ #
    def _ensure_csv(self) -> None:
        if self._csv_initialized:
            return
        write_header = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            if write_header:
                csv.writer(f).writerow(CSV_FIELDS)
        self._csv_initialized = True

    def log_row(self, frame_idx: int, people_count: int, density_score: float,
                motion_score: float, risk_score: float, risk_level: str,
                alert: bool, fps: float, inference_time_ms: float) -> None:
        self._ensure_csv()
        row = [
            time.strftime("%Y-%m-%d %H:%M:%S"), frame_idx, people_count,
            round(density_score, 2), round(motion_score, 2), round(risk_score, 2),
            risk_level, alert, round(fps, 2), round(inference_time_ms, 2),
        ]
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

    # ------------------------------------------------------------------ #
    # Snapshot saving (HIGH / CRITICAL events)
    # ------------------------------------------------------------------ #
    def maybe_save_event(self, annotated_frame: np.ndarray, risk_level: str,
                          risk_score: float, people_count: int) -> Optional[str]:
        """Saves an annotated snapshot when risk_level is HIGH/CRITICAL, respecting a cooldown."""
        if risk_level not in ("HIGH", "CRITICAL"):
            return None
        now = time.time()
        if (now - self._last_snapshot_time) < self.snapshot_cooldown:
            return None

        self._event_count += 1
        fname = f"event{self._event_count:03d}.jpg"
        path = os.path.join(self.snapshot_dir, fname)

        frame_with_banner = self._stamp_alert_banner(annotated_frame, risk_level, risk_score, people_count)
        ok = cv2.imwrite(path, frame_with_banner)
        if not ok:
            logger.warning("Failed to write critical event snapshot to %s", path)
            return None

        self._last_snapshot_time = now
        self.saved_events.append(path)
        self.alert_history.append(AlertRecord(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), level=risk_level,
            message=f"{risk_level} — {people_count} people, risk {risk_score}/100",
        ))
        return path

    @staticmethod
    def _stamp_alert_banner(frame: np.ndarray, risk_level: str, risk_score: float, people_count: int) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        color = (0, 140, 255) if risk_level == "HIGH" else (0, 0, 255)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.rectangle(out, (0, h - 34), (w, h), (20, 20, 20), -1)
        text = f"{risk_level} ALERT  |  {people_count} people  |  risk {risk_score}/100  |  {ts}"
        cv2.putText(out, text, (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        return out

    def record_alert(self, level: str, message: str) -> None:
        self.alert_history.append(AlertRecord(timestamp=time.strftime("%H:%M:%S"), level=level, message=message))
        self.alert_history = self.alert_history[-200:]

    # ------------------------------------------------------------------ #
    # Export: end-of-session TXT report
    # ------------------------------------------------------------------ #
    def write_report(self, report_path: str, stats: dict) -> str:
        """Writes a plain-text summary report. `stats` is a free-form dict of
        session metrics (max risk, avg people, frames processed, runtime, etc.)."""
        lines = [
            "=" * 60,
            "CrowdVision AI -- Session Report",
            "=" * 60,
            f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
        ]
        for key, value in stats.items():
            lines.append(f"{key:<28}: {value}")
        lines.append("")
        lines.append(f"Total alerts logged      : {len(self.alert_history)}")
        lines.append(f"Critical snapshots saved : {len(self.saved_events)}")
        if self.alert_history:
            lines.append("")
            lines.append("Recent alerts:")
            for a in self.alert_history[-20:]:
                lines.append(f"  [{a.timestamp}] {a.level:<8} {a.message}")
        report_text = "\n".join(lines)
        with open(report_path, "w") as f:
            f.write(report_text)
        return report_path
