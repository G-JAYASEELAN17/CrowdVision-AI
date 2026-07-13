"""
risk_engine.py
---------------
Feature 7 (Improved Risk Engine) + Feature 8 (Predictive Warning).

The original hackathon build scored risk as a straight
`0.6 * density + 0.4 * motion` blend. `RiskEngine` below keeps that as its
foundation but adds four more signals that are far better predictors of an
actual crowd crush:

  - Density        how packed the frame is right now
  - Motion         how fast/chaotic the crowd is moving (optical flow)
  - Acceleration   how quickly the risk score itself is rising
  - Growth rate    how quickly the *person count* is rising (people funnelling in)
  - Zone congestion how uneven the crowd distribution is (one packed corner
                     is more dangerous than the same people spread evenly)
  - Direction consistency  many people suddenly moving the same way is a
                     classic surge/stampede precursor

Everything is normalized and combined into a single 0-100 score, exactly as
the original did, so every caller that expects `risk_score` / `risk_level`
keeps working unchanged.

`RiskPredictor` projects that score 5-10 seconds into the future using a
lightweight linear trend fit over the recent rolling window -- deliberately
simple (no heavyweight ML dependency) but still gives a genuinely useful
early warning together with a confidence estimate.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

import numpy as np

LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


@dataclass
class RiskBreakdown:
    """Full explainable breakdown of a single risk-score computation."""
    density: float = 0.0
    motion: float = 0.0
    acceleration: float = 0.0
    growth_rate: float = 0.0
    zone_congestion: float = 0.0
    direction_consistency: float = 0.0
    total: float = 0.0
    level: str = "LOW"

    def as_dict(self) -> Dict[str, float]:
        return {
            "Density": self.density, "Motion": self.motion,
            "Acceleration": self.acceleration, "Growth Rate": self.growth_rate,
            "Zone Congestion": self.zone_congestion,
            "Direction Consistency": self.direction_consistency,
        }


def _level_from_score(score: float) -> str:
    if score < 30:
        return "LOW"
    if score < 55:
        return "MEDIUM"
    if score < 78:
        return "HIGH"
    return "CRITICAL"


class RiskEngine:
    """
    Stateful multi-factor risk engine. Instantiate once per session (like
    `PersonDetector`) and call `update()` every frame; it keeps a short
    rolling history internally to derive acceleration / growth-rate signals.

    Weights sum to 100 and were chosen to keep density+motion (the original,
    validated core signal) dominant while the new factors sharpen the score
    around genuinely dangerous situations rather than just "busy" ones.
    """

    WEIGHTS = {
        "density": 35, "motion": 25, "acceleration": 10,
        "growth_rate": 10, "zone_congestion": 12, "direction_consistency": 8,
    }

    def __init__(self, history_len: int = 60,
                 density_area_threshold: float = 0.00025, flow_threshold: float = 2.0):
        self.history_len = history_len
        self.density_area_threshold = density_area_threshold
        self.flow_threshold = flow_threshold
        self._count_history: Deque[Tuple[float, int]] = deque(maxlen=history_len)
        self._score_history: Deque[Tuple[float, float]] = deque(maxlen=history_len)

    def update(self, person_count: int, frame_area_px: int, flow_magnitude: float,
               direction_consistency: float, zone_counts: np.ndarray) -> RiskBreakdown:
        now = time.time()

        # 1) Density (people per unit area)
        density_per_px = person_count / max(frame_area_px, 1)
        density = min(density_per_px / self.density_area_threshold, 1.0) * self.WEIGHTS["density"]

        # 2) Motion (optical flow chaos/speed)
        motion = min(flow_magnitude / self.flow_threshold, 1.0) * self.WEIGHTS["motion"]

        # 3) Zone congestion (how unevenly people are packed across the 3x3 grid --
        #    coefficient of variation across zones, 0 = perfectly even)
        flat = zone_counts.flatten().astype(float)
        if flat.sum() > 0:
            cv_ratio = float(np.std(flat) / (np.mean(flat) + 1e-6))
            zone_congestion = min(cv_ratio / 1.5, 1.0) * self.WEIGHTS["zone_congestion"]
        else:
            zone_congestion = 0.0

        # 4) Direction consistency (uniform mass movement = surge precursor)
        direction_score = direction_consistency * self.WEIGHTS["direction_consistency"]

        # 5) Growth rate (how fast the person count itself is rising, people/sec)
        growth_rate = 0.0
        if self._count_history:
            t0, c0 = self._count_history[0]
            dt = max(now - t0, 1e-3)
            rate = (person_count - c0) / dt  # people per second over the window
            growth_rate = float(np.clip(rate / 1.5, 0, 1)) * self.WEIGHTS["growth_rate"]

        # Provisional total (without acceleration, which depends on total score history)
        provisional = density + motion + zone_congestion + direction_score + growth_rate

        # 6) Acceleration (how fast the *risk score* itself is climbing)
        acceleration = 0.0
        if self._score_history:
            t0, s0 = self._score_history[0]
            dt = max(now - t0, 1e-3)
            slope = (provisional - s0) / dt  # score points per second
            acceleration = float(np.clip(slope / 15.0, 0, 1)) * self.WEIGHTS["acceleration"]

        total = round(min(provisional + acceleration, 100.0), 1)
        level = _level_from_score(total)

        self._count_history.append((now, person_count))
        self._score_history.append((now, provisional))

        return RiskBreakdown(
            density=round(density, 1), motion=round(motion, 1),
            acceleration=round(acceleration, 1), growth_rate=round(growth_rate, 1),
            zone_congestion=round(zone_congestion, 1), direction_consistency=round(direction_score, 1),
            total=total, level=level,
        )


@dataclass
class Prediction:
    current_risk: float
    predicted_risk: float
    confidence: float          # 0-100
    horizon_seconds: float
    message: str


class RiskPredictor:
    """
    Projects the risk score `horizon_seconds` ahead using an ordinary
    least-squares linear fit over the last `window_seconds` of history.
    Confidence is derived from how well that line actually fits the recent
    samples (tighter fit + more samples => higher confidence).
    """

    def __init__(self, window_seconds: float = 12.0, horizon_seconds: float = 7.0, min_samples: int = 6):
        self.window_seconds = window_seconds
        self.horizon_seconds = horizon_seconds
        self.min_samples = min_samples
        self._samples: Deque[Tuple[float, float]] = deque(maxlen=300)

    def update(self, risk_score: float) -> Prediction:
        now = time.time()
        self._samples.append((now, risk_score))
        cutoff = now - self.window_seconds
        recent = [(t, s) for t, s in self._samples if t >= cutoff]

        if len(recent) < self.min_samples:
            return Prediction(current_risk=risk_score, predicted_risk=risk_score,
                               confidence=0.0, horizon_seconds=self.horizon_seconds,
                               message="Gathering data for a reliable prediction...")

        t = np.array([r[0] - recent[0][0] for r in recent])
        s = np.array([r[1] for r in recent])
        slope, intercept = np.polyfit(t, s, 1)

        predicted = float(np.clip(slope * (t[-1] + self.horizon_seconds) + intercept, 0, 100))

        # R^2 of the linear fit as a simple confidence proxy
        fitted = slope * t + intercept
        ss_res = float(np.sum((s - fitted) ** 2))
        ss_tot = float(np.sum((s - np.mean(s)) ** 2)) + 1e-6
        r_squared = max(0.0, 1 - ss_res / ss_tot)
        # more samples in the window -> a bit more trust, capped
        sample_bonus = min(len(recent) / 30.0, 1.0)
        confidence = round(float(np.clip(0.7 * r_squared + 0.3 * sample_bonus, 0, 1)) * 100, 1)

        delta = predicted - risk_score
        if delta > 15:
            message = "High probability of rapidly increasing crowd congestion."
        elif delta > 5:
            message = "Risk trending upward -- monitor this area closely."
        elif delta < -15:
            message = "Crowd conditions are easing."
        else:
            message = "Risk expected to remain stable."

        return Prediction(current_risk=risk_score, predicted_risk=round(predicted, 1),
                           confidence=confidence, horizon_seconds=self.horizon_seconds, message=message)
