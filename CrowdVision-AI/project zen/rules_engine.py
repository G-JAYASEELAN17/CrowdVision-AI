
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Zone: an arbitrary polygon drawn on the frame (defaults to a rectangle)
# --------------------------------------------------------------------------- #

class Zone:
    def __init__(self, points: List[Tuple[int, int]], name: str = "zone"):
        """points: list of (x, y) pixel coordinates forming a polygon."""
        self.points = np.array(points, dtype=np.int32)
        self.name = name

    @classmethod
    def rectangle(cls, x1: int, y1: int, x2: int, y2: int, name: str = "zone") -> "Zone":
        return cls([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], name=name)

    def contains(self, point: Tuple[int, int]) -> bool:
        return cv2.pointPolygonTest(self.points, point, False) >= 0

    def draw(self, frame: np.ndarray, color=(255, 200, 0), thickness=2) -> np.ndarray:
        out = frame.copy()
        cv2.polylines(out, [self.points], isClosed=True, color=color, thickness=thickness)
        cv2.putText(out, self.name, tuple(self.points[0]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)
        return out


# --------------------------------------------------------------------------- #
# Lightweight centroid tracker (nearest-neighbour matching between frames)
# Good enough for "how long has this person been in this zone" -- doesn't
# need the accuracy of DeepSORT for a hackathon-scale demo.
# --------------------------------------------------------------------------- #

@dataclass
class Track:
    track_id: int
    centroid: Tuple[int, int]
    first_seen: float
    last_seen: float
    zone_entry_time: Optional[float] = None  # set when it first enters the active zone


class CentroidTracker:
    def __init__(self, max_distance: int = 60, max_missed_frames: int = 15):
        self.next_id = 0
        self.tracks: Dict[int, Track] = {}
        self.missed: Dict[int, int] = {}
        self.max_distance = max_distance
        self.max_missed_frames = max_missed_frames

    def update(self, centroids: List[Tuple[int, int]]) -> Dict[int, Track]:
        now = time.time()
        unmatched = list(range(len(centroids)))
        matched_ids = set()

        # Try to match existing tracks to new centroids (greedy nearest-neighbour)
        for tid, track in list(self.tracks.items()):
            best_idx, best_dist = None, self.max_distance
            for i in unmatched:
                d = np.hypot(centroids[i][0] - track.centroid[0], centroids[i][1] - track.centroid[1])
                if d < best_dist:
                    best_dist, best_idx = d, i
            if best_idx is not None:
                track.centroid = centroids[best_idx]
                track.last_seen = now
                self.missed[tid] = 0
                unmatched.remove(best_idx)
                matched_ids.add(tid)
            else:
                self.missed[tid] = self.missed.get(tid, 0) + 1

        # Drop stale tracks
        for tid in list(self.tracks.keys()):
            if self.missed.get(tid, 0) > self.max_missed_frames:
                del self.tracks[tid]
                self.missed.pop(tid, None)

        # New tracks for unmatched centroids
        for i in unmatched:
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = Track(track_id=tid, centroid=centroids[i], first_seen=now, last_seen=now)
            self.missed[tid] = 0

        return self.tracks


# --------------------------------------------------------------------------- #
# Face detector (Haar cascade, bundled with OpenCV -- no download needed)
# Used for the "face_count" rule (e.g. exam/interview proctoring).
# --------------------------------------------------------------------------- #

_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in faces]


# --------------------------------------------------------------------------- #
# Rule config + evaluation
# --------------------------------------------------------------------------- #

@dataclass
class Rule:
    name: str
    rule_type: str                    # one of: crowd_density, zone_occupancy, face_count, loitering, no_motion
    threshold: float = 0.0
    seconds: float = 0.0
    expected_value: int = 1
    zone: Optional[Zone] = None


@dataclass
class RuleResult:
    triggered: bool
    message: str
    value: float = 0.0


# Preset rules covering the sectors discussed -- pick one (or add your own)
PRESET_RULES: Dict[str, Rule] = {
    "crowd_safety":   Rule(name="Crowd Density Safety", rule_type="crowd_density", threshold=65),
    "zone_capacity":  Rule(name="Zone Capacity Limit", rule_type="zone_occupancy", threshold=5),
    "proctoring":     Rule(name="Exam Proctoring (face count)", rule_type="face_count", expected_value=1),
    "loitering":      Rule(name="Loitering / Restricted Zone", rule_type="loitering", seconds=10),
    "inactivity":     Rule(name="Inactivity / Possible Fall", rule_type="no_motion", seconds=10),
}


def evaluate_rule(rule: Rule, *, risk_score: float, centroids: List[Tuple[int, int]],
                   tracks: Dict[int, Track], flow_magnitude: float,
                   faces: List[Tuple[int, int, int, int]]) -> RuleResult:
    """Evaluates a single rule against the current frame's signals."""

    if rule.rule_type == "crowd_density":
        triggered = risk_score > rule.threshold
        return RuleResult(triggered, f"Risk score {risk_score:.1f} > {rule.threshold}", risk_score)

    if rule.rule_type == "zone_occupancy":
        zone = rule.zone
        count = sum(1 for c in centroids if zone is None or zone.contains(c))
        triggered = count > rule.threshold
        return RuleResult(triggered, f"{count} people in zone (limit {int(rule.threshold)})", count)

    if rule.rule_type == "face_count":
        count = len(faces)
        triggered = count != rule.expected_value
        return RuleResult(triggered, f"{count} face(s) detected (expected {rule.expected_value})", count)

    if rule.rule_type == "loitering":
        zone = rule.zone
        now = time.time()
        max_duration = 0.0
        for track in tracks.values():
            inside = zone is None or zone.contains(track.centroid)
            if inside:
                if track.zone_entry_time is None:
                    track.zone_entry_time = now
                duration = now - track.zone_entry_time
                max_duration = max(max_duration, duration)
            else:
                track.zone_entry_time = None
        triggered = max_duration > rule.seconds
        return RuleResult(triggered, f"Longest time in zone: {max_duration:.1f}s (limit {rule.seconds}s)", max_duration)

    if rule.rule_type == "no_motion":
        # flow_magnitude near zero + at least one person present suggests inactivity
        triggered = (flow_magnitude < 0.15) and (len(centroids) > 0)
        return RuleResult(triggered, f"Motion magnitude {flow_magnitude:.3f} (near-zero = inactive)", flow_magnitude)

    return RuleResult(False, "Unknown rule type", 0.0)
