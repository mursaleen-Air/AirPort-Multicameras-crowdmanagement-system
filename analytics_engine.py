"""
╔══════════════════════════════════════════════════════════════╗
║  Analytics Engine                                           ║
║  Full analytics per stream: density, queues, congestion,    ║
║  flow tracking, wait times, and alerts                      ║
╚══════════════════════════════════════════════════════════════╝

Components:
    CentroidTracker   — Lightweight ID persistence (no DeepSORT)
    DensityAnalyzer   — Per-zone density classification
    CongestionMonitor — Threshold-based congestion alerts
    FlowTracker       — Movement between zones, bottleneck detection
    WaitTimeEstimator — Dwell-time tracking per person in queue zones

All analytics run per-stream, sharing tracked IDs.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial.distance import cdist

from config import Config


# ═════════════════════════════════════════════════════════════
#  ENUMS & DATA CLASSES
# ═════════════════════════════════════════════════════════════

class DensityLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class ZoneMetrics:
    """Analytics for a single zone."""
    zone_name: str
    person_count: int = 0
    density_per_sqm: float = 0.0
    density_level: DensityLevel = DensityLevel.LOW
    is_congested: bool = False
    congestion_alert: str = ""
    queue_detected: bool = False
    queue_length: int = 0
    avg_wait_seconds: float = 0.0
    queue_growth_trend: str = "STABLE"  # GROWING, SHRINKING, STABLE


@dataclass
class FlowMetrics:
    """Movement analytics between zones."""
    zone_transitions: Dict[str, Dict[str, int]] = field(default_factory=dict)
    bottleneck_zones: List[str] = field(default_factory=list)
    high_traffic_routes: List[str] = field(default_factory=list)
    underutilized_zones: List[str] = field(default_factory=list)


@dataclass
class StreamAnalyticsResult:
    """Complete analytics result for one stream, one frame."""
    stream_id: str
    frame_idx: int
    video_time: float
    total_people: int = 0
    zone_metrics: Dict[str, ZoneMetrics] = field(default_factory=dict)
    flow_metrics: FlowMetrics = field(default_factory=FlowMetrics)
    queues: list = field(default_factory=list)  # QueueInfo objects
    alerts: List[str] = field(default_factory=list)


# ═════════════════════════════════════════════════════════════
#  CENTROID TRACKER (lightweight, no DeepSORT)
# ═════════════════════════════════════════════════════════════

class CentroidTracker:
    """
    Simple nearest-neighbour centroid tracker.
    Matches detections across frames by minimum distance.
    Maintains persistent IDs and entry timestamps.
    """

    def __init__(self, max_disappeared: int = 30):
        self._next_id = 0
        self._objects: Dict[int, np.ndarray] = {}        # id → centroid
        self._disappeared: Dict[int, int] = {}            # id → frames missing
        self._entry_frame: Dict[int, int] = {}            # id → first seen frame
        self._zone_history: Dict[int, List[str]] = {}     # id → list of zones visited
        self._max_disappeared = max_disappeared

    def update(self, centroids: List[Tuple[float, float]],
               frame_idx: int) -> Dict[int, Tuple[float, float]]:
        """
        Match new centroids to existing tracks.

        Returns:
            Dict of track_id → centroid position.
        """
        if len(centroids) == 0:
            # Mark all existing objects as disappeared
            for oid in list(self._disappeared.keys()):
                self._disappeared[oid] += 1
                if self._disappeared[oid] > self._max_disappeared:
                    self._deregister(oid)
            return dict(self._objects)

        new_centroids = np.array(centroids)

        if len(self._objects) == 0:
            # Register all as new
            for c in new_centroids:
                self._register(c, frame_idx)
        else:
            object_ids = list(self._objects.keys())
            object_centroids = np.array(list(self._objects.values()))

            # Compute distance matrix
            D = cdist(object_centroids, new_centroids)

            # Greedy matching (rows=existing, cols=new)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > 150:  # max matching distance threshold
                    continue

                oid = object_ids[row]
                self._objects[oid] = new_centroids[col]
                self._disappeared[oid] = 0
                used_rows.add(row)
                used_cols.add(col)

            # Handle unmatched existing objects
            for row in range(len(object_ids)):
                if row not in used_rows:
                    oid = object_ids[row]
                    self._disappeared[oid] += 1
                    if self._disappeared[oid] > self._max_disappeared:
                        self._deregister(oid)

            # Register unmatched new detections
            for col in range(len(new_centroids)):
                if col not in used_cols:
                    self._register(new_centroids[col], frame_idx)

        return dict(self._objects)

    def get_dwell_frames(self, track_id: int, current_frame: int) -> int:
        """How many frames has this ID been tracked?"""
        entry = self._entry_frame.get(track_id, current_frame)
        return current_frame - entry

    def get_zone_history(self, track_id: int) -> List[str]:
        return self._zone_history.get(track_id, [])

    def record_zone(self, track_id: int, zone_name: str):
        if track_id not in self._zone_history:
            self._zone_history[track_id] = []
        history = self._zone_history[track_id]
        if not history or history[-1] != zone_name:
            history.append(zone_name)

    def get_all_ids(self) -> Set[int]:
        return set(self._objects.keys())

    def _register(self, centroid: np.ndarray, frame_idx: int):
        self._objects[self._next_id] = centroid
        self._disappeared[self._next_id] = 0
        self._entry_frame[self._next_id] = frame_idx
        self._zone_history[self._next_id] = []
        self._next_id += 1

    def _deregister(self, oid: int):
        del self._objects[oid]
        del self._disappeared[oid]
        # Keep entry_frame and zone_history for analytics


# ═════════════════════════════════════════════════════════════
#  DENSITY ANALYZER
# ═════════════════════════════════════════════════════════════

class DensityAnalyzer:
    """
    Classifies zone density: LOW, MEDIUM, HIGH, CRITICAL.

    Auto-zones: divides frame into configurable grid sectors
    (e.g. Left, Center, Right for airport corridors).
    """

    # Default thresholds (people count per zone)
    THRESHOLDS = {
        DensityLevel.LOW: 3,
        DensityLevel.MEDIUM: 8,
        DensityLevel.HIGH: 15,
        # Above HIGH → CRITICAL
    }

    def __init__(self, frame_w: int, frame_h: int):
        self.frame_w = frame_w
        self.frame_h = frame_h

        # Auto-create zones: 3 vertical strips
        third = frame_w // 3
        self.zones = {
            "Zone-Left": (0, 0, third, frame_h),
            "Zone-Center": (third, 0, 2 * third, frame_h),
            "Zone-Right": (2 * third, 0, frame_w, frame_h),
        }

        # Zone area in approximate square meters
        # Assume 1920px ≈ 20m for airport terminal
        px_per_meter = frame_w / 20.0
        self.zone_area_sqm = {
            name: ((x2 - x1) / px_per_meter) * ((y2 - y1) / px_per_meter)
            for name, (x1, y1, x2, y2) in self.zones.items()
        }

    def classify(self, centroids_by_zone: Dict[str, int]) -> Dict[str, ZoneMetrics]:
        """Classify density for each zone."""
        results = {}
        for name, count in centroids_by_zone.items():
            area = self.zone_area_sqm.get(name, 1.0)
            density = count / max(area, 0.01)

            if count <= self.THRESHOLDS[DensityLevel.LOW]:
                level = DensityLevel.LOW
            elif count <= self.THRESHOLDS[DensityLevel.MEDIUM]:
                level = DensityLevel.MEDIUM
            elif count <= self.THRESHOLDS[DensityLevel.HIGH]:
                level = DensityLevel.HIGH
            else:
                level = DensityLevel.CRITICAL

            results[name] = ZoneMetrics(
                zone_name=name,
                person_count=count,
                density_per_sqm=round(density, 2),
                density_level=level,
            )
        return results

    def count_per_zone(self, centroids: List[Tuple[float, float]]) -> Dict[str, int]:
        """Count how many centroids fall in each zone."""
        counts = {name: 0 for name in self.zones}
        for cx, cy in centroids:
            for name, (x1, y1, x2, y2) in self.zones.items():
                if x1 <= cx < x2 and y1 <= cy < y2:
                    counts[name] += 1
                    break
        return counts

    def get_zone_bounds(self) -> Dict[str, Tuple[int, int, int, int]]:
        return dict(self.zones)


# ═════════════════════════════════════════════════════════════
#  CONGESTION MONITOR
# ═════════════════════════════════════════════════════════════

class CongestionMonitor:
    """
    Detects congestion based on:
    - Density thresholds (HIGH/CRITICAL triggers alert)
    - Rate of change (rapid increase in count)
    - Zone occupancy limits
    """

    def __init__(self, occupancy_limit: int = 15,
                 rate_window: int = 10):
        self.occupancy_limit = occupancy_limit
        self.rate_window = rate_window
        self._history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=rate_window)
        )

    def check(self, zone_metrics: Dict[str, ZoneMetrics]) -> List[str]:
        """
        Check for congestion. Updates zone_metrics in-place and returns alerts.
        """
        alerts = []

        for name, zm in zone_metrics.items():
            self._history[name].append(zm.person_count)

            # Density-based congestion
            if zm.density_level in (DensityLevel.HIGH, DensityLevel.CRITICAL):
                zm.is_congested = True
                zm.congestion_alert = f"CONGESTION: {name} at {zm.density_level.value} density ({zm.person_count} people)"
                alerts.append(zm.congestion_alert)

            # Occupancy limit breach
            elif zm.person_count >= self.occupancy_limit:
                zm.is_congested = True
                zm.congestion_alert = f"OCCUPANCY LIMIT: {name} has {zm.person_count}/{self.occupancy_limit} people"
                alerts.append(zm.congestion_alert)

            # Rapid growth detection
            history = list(self._history[name])
            if len(history) >= 3:
                recent_avg = np.mean(history[-3:])
                older_avg = np.mean(history[:max(1, len(history) - 3)])
                if recent_avg > older_avg * 1.5 and recent_avg > 5:
                    alert = f"RAPID GROWTH: {name} count rising ({older_avg:.0f} → {recent_avg:.0f})"
                    alerts.append(alert)

        return alerts


# ═════════════════════════════════════════════════════════════
#  FLOW TRACKER
# ═════════════════════════════════════════════════════════════

class FlowTracker:
    """
    Tracks movement patterns between zones.
    Identifies bottlenecks, high-traffic routes, underutilized zones.
    """

    def __init__(self):
        # zone_name → zone_name → count of transitions
        self._transitions: Dict[str, Dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._zone_dwell: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=100)
        )
        self._total_visits: Dict[str, int] = defaultdict(int)

    def record_transition(self, from_zone: str, to_zone: str):
        """Record a person moving from one zone to another."""
        if from_zone != to_zone:
            self._transitions[from_zone][to_zone] += 1

    def record_visit(self, zone_name: str):
        """Record a zone visit."""
        self._total_visits[zone_name] += 1

    def get_flow_metrics(self, zone_names: List[str]) -> FlowMetrics:
        """Compute flow analytics."""
        metrics = FlowMetrics()

        # Transition map
        metrics.zone_transitions = {
            src: dict(dsts) for src, dsts in self._transitions.items()
        }

        # High traffic routes (most transitions)
        all_routes = []
        for src, dsts in self._transitions.items():
            for dst, count in dsts.items():
                all_routes.append((f"{src} → {dst}", count))
        all_routes.sort(key=lambda x: -x[1])
        metrics.high_traffic_routes = [r[0] for r in all_routes[:3]]

        # Bottleneck zones (most total visits)
        visit_counts = [(z, self._total_visits[z]) for z in zone_names]
        visit_counts.sort(key=lambda x: -x[1])
        if visit_counts:
            max_visits = visit_counts[0][1]
            metrics.bottleneck_zones = [
                z for z, c in visit_counts if c > max_visits * 0.7 and c > 0
            ]

        # Underutilized zones (fewest visits)
        if visit_counts and max_visits > 0:
            metrics.underutilized_zones = [
                z for z, c in visit_counts if c < max_visits * 0.2
            ]

        return metrics


# ═════════════════════════════════════════════════════════════
#  WAIT TIME ESTIMATOR
# ═════════════════════════════════════════════════════════════

class WaitTimeEstimator:
    """
    Estimates queue waiting time based on dwell time of tracked IDs.
    """

    def __init__(self, fps: float):
        self.fps = fps
        self._queue_history: deque = deque(maxlen=20)  # recent queue lengths

    def estimate(self, tracker: CentroidTracker,
                 queue_person_ids: Set[int],
                 frame_idx: int) -> Tuple[float, str]:
        """
        Compute average wait time and queue growth trend.

        Returns:
            (avg_wait_seconds, trend: "GROWING"|"SHRINKING"|"STABLE")
        """
        wait_times = []
        for pid in queue_person_ids:
            dwell_frames = tracker.get_dwell_frames(pid, frame_idx)
            wait_sec = dwell_frames / max(self.fps, 1.0)
            wait_times.append(wait_sec)

        avg_wait = np.mean(wait_times) if wait_times else 0.0

        # Track queue length trend
        self._queue_history.append(len(queue_person_ids))
        trend = "STABLE"
        if len(self._queue_history) >= 5:
            recent = np.mean(list(self._queue_history)[-5:])
            older = np.mean(list(self._queue_history)[:max(1, len(self._queue_history) - 5)])
            if recent > older * 1.3:
                trend = "GROWING"
            elif recent < older * 0.7:
                trend = "SHRINKING"

        return round(avg_wait, 1), trend


# ═════════════════════════════════════════════════════════════
#  PER-STREAM ANALYTICS ORCHESTRATOR
# ═════════════════════════════════════════════════════════════

class PerStreamAnalytics:
    """
    Full analytics pipeline for a single video stream.

    Combines:
        - Centroid tracking (lightweight)
        - Density estimation per zone
        - Queue detection with wait times
        - Congestion monitoring with alerts
        - Flow tracking between zones
    """

    def __init__(self, cfg: Config, stream_id: str,
                 frame_w: int, frame_h: int, fps: float):
        self.stream_id = stream_id
        self.cfg = cfg
        self.fps = fps

        # Sub-modules
        self.tracker = CentroidTracker(max_disappeared=int(fps * 2))
        self.density = DensityAnalyzer(frame_w, frame_h)
        self.congestion = CongestionMonitor()
        self.flow = FlowTracker()
        self.wait_estimator = WaitTimeEstimator(fps)

        # State
        self._frame_idx = 0
        self._last_result: Optional[StreamAnalyticsResult] = None

    def update(self, detections: List[Dict],
               queues: list,
               frame_idx: int,
               video_time: float) -> StreamAnalyticsResult:
        """
        Run all analytics on new detections.

        Args:
            detections: From InferenceEngine (with "centroid" and "bbox").
            queues:     From QueueDetector (QueueInfo list).
            frame_idx:  Current frame number.
            video_time: Current video time in seconds.
        """
        self._frame_idx = frame_idx
        centroids = [d["centroid"] for d in detections]

        # 1. Track IDs
        tracked = self.tracker.update(centroids, frame_idx)

        # 2. Count people per zone
        zone_counts = self.density.count_per_zone(centroids)

        # 3. Classify density
        zone_metrics = self.density.classify(zone_counts)

        # 4. Record zone visits + flow
        for tid, (cx, cy) in tracked.items():
            for zname, (x1, y1, x2, y2) in self.density.zones.items():
                if x1 <= cx < x2 and y1 <= cy < y2:
                    # Record zone transition
                    history = self.tracker.get_zone_history(tid)
                    if history and history[-1] != zname:
                        self.flow.record_transition(history[-1], zname)
                    self.tracker.record_zone(tid, zname)
                    self.flow.record_visit(zname)
                    break

        # 5. Queue wait times
        queue_person_ids = set()
        for q in queues:
            for pt in q.centroid_list:
                # Find tracked IDs near queue centroids
                for tid, tpos in tracked.items():
                    if np.linalg.norm(np.array(pt) - np.array(tpos)) < 80:
                        queue_person_ids.add(tid)

        avg_wait, trend = self.wait_estimator.estimate(
            self.tracker, queue_person_ids, frame_idx
        )

        # Update queue info in zone metrics
        for q in queues:
            # Find which zone the queue center falls in
            q_cx = np.mean(q.centroid_list[:, 0])
            q_cy = np.mean(q.centroid_list[:, 1])
            for zname, zm in zone_metrics.items():
                bounds = self.density.zones[zname]
                if bounds[0] <= q_cx < bounds[2] and bounds[1] <= q_cy < bounds[3]:
                    zm.queue_detected = True
                    zm.queue_length = q.person_count
                    zm.avg_wait_seconds = avg_wait
                    zm.queue_growth_trend = trend
                    break

        # 6. Congestion check
        alerts = self.congestion.check(zone_metrics)

        # 7. Flow metrics
        flow_metrics = self.flow.get_flow_metrics(list(self.density.zones.keys()))

        # Build result
        result = StreamAnalyticsResult(
            stream_id=self.stream_id,
            frame_idx=frame_idx,
            video_time=video_time,
            total_people=len(detections),
            zone_metrics=zone_metrics,
            flow_metrics=flow_metrics,
            queues=queues,
            alerts=alerts,
        )

        self._last_result = result
        return result

    def get_last_result(self) -> Optional[StreamAnalyticsResult]:
        return self._last_result
