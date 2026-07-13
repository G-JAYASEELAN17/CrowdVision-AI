"""
crowd_analyzer.py
------------------
Core computer vision logic for CrowdVision AI.

Pipeline:
1. Person detection (YOLOv8, pretrained on COCO -> class 0 = 'person')
2. Multi-object tracking (ByteTrack via Ultralytics' built-in tracker, with an
   automatic fallback to a lightweight centroid tracker if tracking is
   unavailable for any reason)
3. Density estimation -> per-cell person count + Gaussian-smoothed heatmap
4. Motion analysis -> Farneback optical flow (magnitude, direction, vector
   field) to catch chaotic / converging movement
5. Zone analysis -> 3x3 grid with per-zone people / density% / risk% / color
6. Risk scoring -> delegated to `risk_engine.RiskEngine` (density + motion +
   acceleration + growth-rate + zone congestion + direction consistency)

This module intentionally keeps `analyze_frame(frame, detector, prev_gray)`
backward compatible (it still works with just those three positional
arguments, exactly like the original hackathon build) so `cli_process_video.py`
and `universal_app.py` keep working unmodified. `app.py` additionally passes
a persistent `RiskEngine` / `MovementTracker` for the full feature set.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - allows import before deps installed
    YOLO = None

from risk_engine import RiskEngine, RiskBreakdown

logger = logging.getLogger("crowdvision.analyzer")

# Risk-level color map used everywhere (BGR, for cv2 drawing) and (hex, for Streamlit/Plotly)
LEVEL_COLOR_BGR = {
    "LOW": (0, 200, 0),
    "MEDIUM": (0, 210, 255),
    "HIGH": (0, 140, 255),
    "CRITICAL": (0, 0, 255),
}
LEVEL_COLOR_HEX = {
    "LOW": "#22c55e",
    "MEDIUM": "#eab308",
    "HIGH": "#f97316",
    "CRITICAL": "#ef4444",
}


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class ZoneInfo:
    """Per-cell stats for the zone-analysis grid."""
    row: int
    col: int
    people: int
    density_pct: float   # 0-100, relative to a "very dense" reference
    risk_pct: float       # 0-100
    level: str             # LOW / MEDIUM / HIGH / CRITICAL


@dataclass
class FrameAnalysis:
    person_count: int
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)          # (x1, y1, x2, y2)
    centroids: List[Tuple[int, int]] = field(default_factory=list)                # (cx, cy)
    track_ids: List[Optional[int]] = field(default_factory=list)                  # parallel to centroids
    density_map: np.ndarray = None                                                # float32 HxW
    flow_magnitude: float = 0.0                                                    # mean optical-flow magnitude
    flow_direction_deg: float = 0.0                                                # dominant crowd movement angle
    direction_consistency: float = 0.0                                             # 0 (chaotic) - 1 (uniform)
    flow_vectors: List[Tuple[int, int, int, int]] = field(default_factory=list)   # sampled arrows for viz
    risk_score: float = 0.0                                                        # 0-100
    risk_level: str = "LOW"                                                        # LOW/MEDIUM/HIGH/CRITICAL
    risk_breakdown: Optional[RiskBreakdown] = None
    zone_grid: List[List[ZoneInfo]] = field(default_factory=list)
    zone_risk: List[List[str]] = field(default_factory=list)                       # legacy simple labels
    inference_time_ms: float = 0.0


# --------------------------------------------------------------------------- #
# Detector + tracker
# --------------------------------------------------------------------------- #

class PersonDetector:
    """
    Wrapper around a pretrained YOLOv8 model, filtered to the 'person' class,
    with built-in multi-object tracking.

    Tracking strategy:
      1. Preferred: Ultralytics' native `model.track(..., tracker="bytetrack.yaml")`
         which ships with the `ultralytics` package (no extra install needed).
      2. Fallback: if tracking raises for any reason (e.g. optional tracking
         extras missing on a given platform), we transparently fall back to
         plain `model()` detection and let the caller apply a centroid
         tracker instead (see `MovementTracker`).
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.35):
        if YOLO is None:
            raise ImportError("ultralytics is not installed. Run: pip install ultralytics")
        self.model = YOLO(model_path)
        self.conf = conf
        self._tracking_available = True

    def detect(
        self, frame: np.ndarray
    ) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int]], List[Optional[int]], float]:
        """
        Runs detection (+ tracking, when available) on a single frame.

        Returns (boxes, centroids, track_ids, inference_time_ms).
        `track_ids` entries are `None` when tracking is unavailable.
        """
        t0 = time.perf_counter()

        boxes: List[Tuple[int, int, int, int]] = []
        centroids: List[Tuple[int, int]] = []
        track_ids: List[Optional[int]] = []

        results = None
        if self._tracking_available:
            try:
                results = self.model.track(
                    frame, persist=True, verbose=False, conf=self.conf,
                    classes=[0], tracker="bytetrack.yaml",
                )
            except Exception as exc:  # noqa: BLE001 - tracker extras may be missing
                logger.warning("ByteTrack unavailable (%s); falling back to plain detection.", exc)
                self._tracking_available = False

        if results is None:
            results = self.model(frame, verbose=False, conf=self.conf, classes=[0])

        for r in results:
            if r.boxes is None:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy() if getattr(r.boxes, "id", None) is not None else None
            for i, b in enumerate(xyxy):
                x1, y1, x2, y2 = map(int, b[:4])
                boxes.append((x1, y1, x2, y2))
                centroids.append(((x1 + x2) // 2, (y1 + y2) // 2))
                track_ids.append(int(ids[i]) if ids is not None else None)

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return boxes, centroids, track_ids, inference_ms


class MovementTracker:
    """
    Fallback / supplementary centroid tracker used to build movement trails
    and per-person direction, keyed by track id when available or by a
    nearest-neighbour assigned id otherwise. Also used to derive crowd
    growth-rate signals fed into the risk engine.
    """

    def __init__(self, trail_len: int = 30, max_distance: int = 70, max_missed: int = 20):
        self.trail_len = trail_len
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.trails: Dict[int, List[Tuple[int, int]]] = {}
        self._missed: Dict[int, int] = {}
        self._next_id = 0

    def update(self, centroids: List[Tuple[int, int]], track_ids: List[Optional[int]]) -> List[int]:
        """Updates trails; returns the resolved id list (fills in ids when the
        detector didn't provide any, via nearest-neighbour matching)."""
        if track_ids and all(tid is not None for tid in track_ids):
            resolved = [int(t) for t in track_ids]
        else:
            resolved = self._centroid_match(centroids)

        seen = set()
        for cid, centroid in zip(resolved, centroids):
            seen.add(cid)
            trail = self.trails.setdefault(cid, [])
            trail.append(centroid)
            if len(trail) > self.trail_len:
                trail.pop(0)
            self._missed[cid] = 0

        for tid in list(self.trails.keys()):
            if tid not in seen:
                self._missed[tid] = self._missed.get(tid, 0) + 1
                if self._missed[tid] > self.max_missed:
                    self.trails.pop(tid, None)
                    self._missed.pop(tid, None)

        return resolved

    def _centroid_match(self, centroids: List[Tuple[int, int]]) -> List[int]:
        unmatched = list(range(len(centroids)))
        assigned = [-1] * len(centroids)
        for tid, trail in self.trails.items():
            if not trail:
                continue
            last = trail[-1]
            best_idx, best_dist = None, self.max_distance
            for i in unmatched:
                d = float(np.hypot(centroids[i][0] - last[0], centroids[i][1] - last[1]))
                if d < best_dist:
                    best_dist, best_idx = d, i
            if best_idx is not None:
                assigned[best_idx] = tid
                unmatched.remove(best_idx)
        for i in unmatched:
            assigned[i] = self._next_id
            self._next_id += 1
        return assigned

    def direction_for(self, track_id: int) -> Optional[float]:
        """Movement direction in degrees for a track, or None if not enough history."""
        trail = self.trails.get(track_id)
        if not trail or len(trail) < 2:
            return None
        (x1, y1), (x2, y2) = trail[0], trail[-1]
        if x1 == x2 and y1 == y2:
            return None
        return float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 360)


# --------------------------------------------------------------------------- #
# Density estimation
# --------------------------------------------------------------------------- #

def build_density_heatmap(centroids: List[Tuple[int, int]], frame_shape: Tuple[int, int],
                           sigma: int = 25) -> np.ndarray:
    """
    Builds a smooth density heatmap from person centroids by placing a point
    at each centroid and applying Gaussian blur (classic crowd-counting trick).
    """
    h, w = frame_shape[:2]
    density = np.zeros((h, w), dtype=np.float32)
    for (cx, cy) in centroids:
        if 0 <= cy < h and 0 <= cx < w:
            density[cy, cx] += 1.0
    if centroids:
        density = cv2.GaussianBlur(density, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return density


def grid_zone_counts(centroids: List[Tuple[int, int]], frame_shape: Tuple[int, int],
                      rows: int = 3, cols: int = 3) -> np.ndarray:
    """Splits the frame into a rows x cols grid and counts people per zone."""
    h, w = frame_shape[:2]
    zone_h, zone_w = h / rows, w / cols
    counts = np.zeros((rows, cols), dtype=int)
    for (cx, cy) in centroids:
        r = min(int(cy // zone_h), rows - 1)
        c = min(int(cx // zone_w), cols - 1)
        counts[r, c] += 1
    return counts


def build_zone_grid(zone_counts: np.ndarray, zone_area_px: int,
                     density_area_threshold: float = 0.00025) -> List[List[ZoneInfo]]:
    """Turns raw per-zone counts into rich ZoneInfo cells (people/density%/risk%/level)."""
    grid: List[List[ZoneInfo]] = []
    max_count = max(int(zone_counts.max()), 1)
    for r, row in enumerate(zone_counts):
        row_cells = []
        for c, count in enumerate(row):
            density_per_px = count / max(zone_area_px, 1)
            density_pct = float(min(density_per_px / density_area_threshold, 1.0) * 100)
            # risk% blends absolute density with how crowded this zone is relative
            # to the busiest zone in-frame, so one hotspot clearly stands out.
            relative_pct = float(count / max_count * 100)
            risk_pct = round(0.7 * density_pct + 0.3 * relative_pct, 1)
            if risk_pct < 25:
                level = "LOW"
            elif risk_pct < 50:
                level = "MEDIUM"
            elif risk_pct < 75:
                level = "HIGH"
            else:
                level = "CRITICAL"
            row_cells.append(ZoneInfo(row=r, col=c, people=int(count),
                                       density_pct=round(density_pct, 1),
                                       risk_pct=risk_pct, level=level))
        grid.append(row_cells)
    return grid


# --------------------------------------------------------------------------- #
# Motion analysis (stampede precursor detection)
# --------------------------------------------------------------------------- #

def compute_optical_flow(prev_gray: Optional[np.ndarray], curr_gray: np.ndarray,
                          sample_step: int = 32
                          ) -> Tuple[np.ndarray, float, float, float, List[Tuple[int, int, int, int]]]:
    """
    Farneback dense optical flow between two consecutive frames.

    Returns:
      flow            - raw HxWx2 flow field
      mean_magnitude  - proxy for how chaotic / fast the crowd movement is
      dominant_angle  - magnitude-weighted mean direction of motion (degrees)
      consistency     - 0 (chaotic, directions cancel out) to 1 (everyone
                        moving the same way -- a classic surge/stampede signal)
      vectors         - sparse (x1,y1,x2,y2) arrows sampled on a grid, for viz
    """
    h, w = curr_gray.shape[:2]
    if prev_gray is None:
        return np.zeros((h, w, 2), dtype=np.float32), 0.0, 0.0, 0.0, []

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    fx, fy = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(fx, fy)
    mean_magnitude = float(np.mean(mag))

    # Magnitude-weighted circular mean direction + resultant length (consistency)
    weights = mag.ravel()
    total_weight = float(np.sum(weights)) + 1e-6
    mean_cos = float(np.sum(np.cos(ang.ravel()) * weights) / total_weight)
    mean_sin = float(np.sum(np.sin(ang.ravel()) * weights) / total_weight)
    consistency = float(np.clip(np.hypot(mean_cos, mean_sin), 0.0, 1.0))
    dominant_angle = float(np.degrees(np.arctan2(mean_sin, mean_cos)) % 360)

    vectors = []
    for y in range(0, h, sample_step):
        for x in range(0, w, sample_step):
            dx, dy = fx[y, x], fy[y, x]
            if np.hypot(dx, dy) > 0.6:  # skip near-static points to declutter the overlay
                vectors.append((x, y, int(x + dx * 3), int(y + dy * 3)))

    return flow, mean_magnitude, dominant_angle, consistency, vectors


# --------------------------------------------------------------------------- #
# End-to-end single-frame analysis
# --------------------------------------------------------------------------- #

def analyze_frame(
    frame: np.ndarray,
    detector: PersonDetector,
    prev_gray: Optional[np.ndarray],
    risk_engine: Optional[RiskEngine] = None,
    tracker: Optional[MovementTracker] = None,
) -> Tuple[FrameAnalysis, np.ndarray]:
    """
    Runs the full per-frame pipeline. `risk_engine` / `tracker` are optional
    so this stays a drop-in replacement for the original 3-argument call
    used by `cli_process_video.py` and `universal_app.py`.
    """
    boxes, centroids, track_ids, inference_ms = detector.detect(frame)
    h, w = frame.shape[:2]

    if tracker is not None:
        track_ids = tracker.update(centroids, track_ids)

    density_map = build_density_heatmap(centroids, frame.shape)
    zone_counts = grid_zone_counts(centroids, frame.shape, rows=3, cols=3)
    zone_area_px = (h // 3) * (w // 3)
    zone_grid = build_zone_grid(zone_counts, zone_area_px)
    zone_risk = [[cell.level for cell in row] for row in zone_grid]

    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, flow_mag, flow_angle, consistency, vectors = compute_optical_flow(prev_gray, curr_gray)

    if risk_engine is not None:
        breakdown = risk_engine.update(
            person_count=len(centroids), frame_area_px=h * w,
            flow_magnitude=flow_mag, direction_consistency=consistency,
            zone_counts=zone_counts,
        )
        score, level = breakdown.total, breakdown.level
    else:
        # Stateless legacy fallback (no history available -> simple density+motion blend)
        breakdown = None
        density_per_px = len(centroids) / max(h * w, 1)
        density_score = min(density_per_px / 0.00025, 1.0) * 60
        motion_score = min(flow_mag / 2.0, 1.0) * 40
        score = round(density_score + motion_score, 1)
        level = "LOW" if score < 35 else ("MEDIUM" if score < 65 else "CRITICAL")

    analysis = FrameAnalysis(
        person_count=len(centroids),
        boxes=boxes,
        centroids=centroids,
        track_ids=track_ids,
        density_map=density_map,
        flow_magnitude=flow_mag,
        flow_direction_deg=flow_angle,
        direction_consistency=consistency,
        flow_vectors=vectors,
        risk_score=score,
        risk_level=level,
        risk_breakdown=breakdown,
        zone_grid=zone_grid,
        zone_risk=zone_risk,
        inference_time_ms=inference_ms,
    )
    return analysis, curr_gray


# --------------------------------------------------------------------------- #
# Visualization helpers
# --------------------------------------------------------------------------- #

def draw_overlay(
    frame: np.ndarray,
    analysis: FrameAnalysis,
    heatmap_opacity: float = 0.35,
    show_trails: bool = False,
    trails: Optional[Dict[int, List[Tuple[int, int]]]] = None,
    show_flow_vectors: bool = False,
    show_zone_grid: bool = False,
    alert_banner: bool = True,
) -> np.ndarray:
    """Draws bounding boxes, density heatmap, trails, zone grid and a risk banner."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Heatmap overlay
    if analysis.density_map is not None and analysis.density_map.max() > 0 and heatmap_opacity > 0:
        norm = (analysis.density_map / analysis.density_map.max() * 255).astype(np.uint8)
        heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        out = cv2.addWeighted(out, 1 - heatmap_opacity, heat, heatmap_opacity, 0)

    # Zone grid lines + a semi-transparent risk-colored tint on every zone,
    # with the single hottest zone additionally outlined for quick scanning.
    if show_zone_grid and analysis.zone_grid:
        rows, cols = len(analysis.zone_grid), len(analysis.zone_grid[0])
        zh, zw = h // rows, w // cols
        hottest = max((c for row in analysis.zone_grid for c in row), key=lambda c: c.risk_pct, default=None)

        tint_layer = out.copy()
        for row in analysis.zone_grid:
            for cell in row:
                if cell.people <= 0:
                    continue
                x1, y1 = cell.col * zw, cell.row * zh
                color = LEVEL_COLOR_BGR.get(cell.level, (90, 90, 90))
                cv2.rectangle(tint_layer, (x1, y1), (x1 + zw, y1 + zh), color, -1)
        # Zone tint strength scales gently with each zone's own risk so busier
        # zones read as more "filled in" without ever fully obscuring the feed.
        out = cv2.addWeighted(tint_layer, 0.18, out, 0.82, 0)

        for r in range(1, rows):
            cv2.line(out, (0, r * zh), (w, r * zh), (90, 90, 90), 1)
        for c in range(1, cols):
            cv2.line(out, (c * zw, 0), (c * zw, h), (90, 90, 90), 1)
        if hottest is not None and hottest.people > 0:
            x1, y1 = hottest.col * zw, hottest.row * zh
            cv2.rectangle(out, (x1, y1), (x1 + zw, y1 + zh), LEVEL_COLOR_BGR[hottest.level], 2)
            cv2.putText(out, "HIGHEST RISK", (x1 + 6, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        LEVEL_COLOR_BGR[hottest.level], 1, cv2.LINE_AA)

    # Bounding boxes (+ track id labels)
    for i, (x1, y1, x2, y2) in enumerate(analysis.boxes):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 1)
        tid = analysis.track_ids[i] if i < len(analysis.track_ids) else None
        if tid is not None:
            cv2.putText(out, f"#{tid}", (x1, max(y1 - 6, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    # Movement trails
    if show_trails and trails:
        for tid, pts in trails.items():
            if len(pts) < 2:
                continue
            for i in range(1, len(pts)):
                cv2.line(out, pts[i - 1], pts[i], (255, 200, 0), 1)

    # Optical flow vectors
    if show_flow_vectors:
        for (x1, y1, x2, y2) in analysis.flow_vectors:
            cv2.arrowedLine(out, (x1, y1), (x2, y2), (255, 255, 0), 1, tipLength=0.35)

    # Risk banner
    if alert_banner:
        color = LEVEL_COLOR_BGR.get(analysis.risk_level, (200, 200, 200))
        banner_text = f"People: {analysis.person_count}  |  Risk: {analysis.risk_level} ({analysis.risk_score}/100)"
        cv2.rectangle(out, (0, 0), (w, 40), (25, 25, 25), -1)
        cv2.putText(out, banner_text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return out
