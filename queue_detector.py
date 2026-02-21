"""
╔══════════════════════════════════════════════════════════════╗
║  Queue Detector v6 — PCA Elongation + Graph Connectivity    ║
╚══════════════════════════════════════════════════════════════╝

A QUEUE is a narrow, elongated formation of stationary people.
A CROWD is a dense, roughly circular blob.

Discriminators (queue vs crowd):
  ┌────────────────────┬──────────┬──────────┐
  │ Metric             │ Queue    │ Crowd    │
  ├────────────────────┼──────────┼──────────┤
  │ PCA λ1/λ2 ratio   │ 5–20+    │ 1–2      │
  │ Bbox aspect ratio  │ 3–10+    │ 1–2      │
  │ Graph path length  │ 4+       │ 4+ (any) │
  │ Velocity           │ Low      │ Variable │
  └────────────────────┴──────────┴──────────┘

Decision rule:
  HARD gates (must pass ALL):
    cluster_size ≥ min_cluster   (4)
    path_length  ≥ min_path      (4)
    pca_ratio    ≥ 3.0           (elongated, not blob)
  SOFT scoring (need ≥ 2 of 3):
    bbox_aspect  ≥ 2.5
    velocity     < max_velocity
    nn_distance  < eps × 1.5
"""

from __future__ import annotations

import logging
from collections import OrderedDict, deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN

from config import Config

logger = logging.getLogger("QueueDetector")


# ═════════════════════════════════════════════════════════════
#  CENTROID TRACKER
# ═════════════════════════════════════════════════════════════

class CentroidTracker:
    """Nearest-neighbour centroid tracker with velocity estimation."""

    def __init__(self, max_disappeared: int = 15, max_distance: float = 80.0):
        self._next_id = 0
        self._objects: OrderedDict[int, np.ndarray] = OrderedDict()
        self._prev_positions: Dict[int, np.ndarray] = {}
        self._velocities: Dict[int, float] = {}
        self._disappeared: Dict[int, int] = {}
        self._max_disappeared = max_disappeared
        self._max_distance = max_distance

    def update(self, centroids: np.ndarray) -> Dict[int, np.ndarray]:
        if len(centroids) == 0:
            for oid in list(self._disappeared.keys()):
                self._disappeared[oid] += 1
                if self._disappeared[oid] > self._max_disappeared:
                    self._deregister(oid)
            return dict(self._objects)

        if len(self._objects) == 0:
            for c in centroids:
                self._register(c)
            return dict(self._objects)

        obj_ids = list(self._objects.keys())
        obj_centroids = np.array(list(self._objects.values()))
        D = cdist(obj_centroids, centroids)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self._max_distance:
                continue
            oid = obj_ids[row]
            old_pos = self._objects[oid]
            new_pos = centroids[col]
            self._velocities[oid] = float(np.linalg.norm(new_pos - old_pos))
            self._prev_positions[oid] = old_pos.copy()
            self._objects[oid] = new_pos
            self._disappeared[oid] = 0
            used_rows.add(row)
            used_cols.add(col)

        for row in range(len(obj_ids)):
            if row not in used_rows:
                oid = obj_ids[row]
                self._disappeared[oid] += 1
                if self._disappeared[oid] > self._max_disappeared:
                    self._deregister(oid)

        for col in range(len(centroids)):
            if col not in used_cols:
                self._register(centroids[col])

        return dict(self._objects)

    def get_velocity(self, track_id: int) -> float:
        return self._velocities.get(track_id, 0.0)

    def get_avg_velocity_near(self, centroids: np.ndarray,
                               radius: float = 80.0) -> float:
        if len(self._objects) == 0 or len(centroids) == 0:
            return 0.0
        velocities = []
        tracked_pos = np.array(list(self._objects.values()))
        tracked_ids = list(self._objects.keys())
        for centroid in centroids:
            dists = np.linalg.norm(tracked_pos - centroid, axis=1)
            nearest_idx = np.argmin(dists)
            if dists[nearest_idx] < radius:
                tid = tracked_ids[nearest_idx]
                velocities.append(self.get_velocity(tid))
        return float(np.mean(velocities)) if velocities else 0.0

    def _register(self, centroid: np.ndarray):
        self._objects[self._next_id] = centroid
        self._prev_positions[self._next_id] = centroid.copy()
        self._velocities[self._next_id] = 0.0
        self._disappeared[self._next_id] = 0
        self._next_id += 1

    def _deregister(self, oid: int):
        del self._objects[oid]
        self._disappeared.pop(oid, None)
        self._prev_positions.pop(oid, None)
        self._velocities.pop(oid, None)


# ═════════════════════════════════════════════════════════════
#  CLUSTER ANALYZER
# ═════════════════════════════════════════════════════════════

class ClusterAnalyzer:
    """Geometric and graph analysis for queue vs crowd discrimination."""

    @staticmethod
    def compute_pca_ratio(centroids: np.ndarray) -> float:
        """
        PCA eigenvalue ratio λ1/λ2.
        Queue → high (5-20+), Crowd → low (1-2).
        This is THE primary queue-vs-crowd discriminator.
        """
        if len(centroids) < 3:
            return 1.0
        centered = centroids - centroids.mean(axis=0)
        cov = np.cov(centered.T)
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.sort(eigenvalues)[::-1]  # descending
        if eigenvalues[1] < 1e-6:
            return 99.0  # perfectly linear
        return float(eigenvalues[0] / eigenvalues[1])

    @staticmethod
    def compute_pca_direction(centroids: np.ndarray) -> np.ndarray:
        """Return unit vector along the principal (largest-variance) axis."""
        if len(centroids) < 3:
            return np.array([1.0, 0.0])
        centered = centroids - centroids.mean(axis=0)
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        # eigh returns in ascending order; last column = largest eigenvalue
        principal = eigenvectors[:, -1]
        norm = np.linalg.norm(principal)
        return principal / norm if norm > 1e-8 else np.array([1.0, 0.0])

    @staticmethod
    def direction_consistency(centroids: np.ndarray,
                               min_fraction: float = 0.70) -> float:
        """
        What fraction of people align with the principal PCA direction?

        For each person, compute the angle of their offset from the cluster
        center relative to the principal axis.  A person "aligns" if they
        are within ±45° of the principal direction (or its opposite, since
        a queue extends both ways).

        Returns:
            fraction in [0, 1].  Queue → ≥ 0.70, Crowd → ~0.50.
        """
        if len(centroids) < 3:
            return 1.0

        center = centroids.mean(axis=0)
        direction = ClusterAnalyzer.compute_pca_direction(centroids)

        aligned = 0
        for pt in centroids:
            offset = pt - center
            dist = np.linalg.norm(offset)
            if dist < 1e-6:
                aligned += 1  # at center, counts as aligned
                continue
            # Cosine of angle between offset and principal direction
            cos_angle = abs(np.dot(offset, direction) / dist)
            # cos(45°) ≈ 0.707; person aligns if within ±45°
            if cos_angle >= 0.707:
                aligned += 1

        return aligned / len(centroids)

    @staticmethod
    def compute_bbox_aspect_ratio(centroids: np.ndarray) -> float:
        """Bounding box aspect ratio (always ≥ 1.0)."""
        if len(centroids) < 2:
            return 1.0
        mins = centroids.min(axis=0)
        maxs = centroids.max(axis=0)
        w = maxs[0] - mins[0]
        h = maxs[1] - mins[1]
        if min(w, h) < 1.0:
            return 99.0
        return max(w, h) / min(w, h)

    @staticmethod
    def build_adjacency(centroids: np.ndarray, radius: float) -> List[List[int]]:
        n = len(centroids)
        adj: List[List[int]] = [[] for _ in range(n)]
        D = cdist(centroids, centroids)
        for i in range(n):
            for j in range(i + 1, n):
                if D[i, j] < radius:
                    adj[i].append(j)
                    adj[j].append(i)
        return adj

    @staticmethod
    def longest_path_bfs(adj: List[List[int]], n: int) -> Tuple[int, List[int]]:
        """Graph diameter via double-BFS."""
        if n == 0:
            return 0, []
        if n == 1:
            return 1, [0]

        def bfs_farthest(start: int) -> Tuple[int, Dict[int, int]]:
            visited = {start: -1}
            queue = deque([start])
            farthest = start
            while queue:
                node = queue.popleft()
                farthest = node
                for nb in adj[node]:
                    if nb not in visited:
                        visited[nb] = node
                        queue.append(nb)
            return farthest, visited

        end1, _ = bfs_farthest(0)
        end2, parents = bfs_farthest(end1)
        path = []
        node = end2
        while node != -1:
            path.append(node)
            node = parents[node]
        path.reverse()
        return len(path), path

    @staticmethod
    def compute_avg_nn_distance(centroids: np.ndarray) -> float:
        if len(centroids) < 2:
            return 0.0
        D = cdist(centroids, centroids)
        np.fill_diagonal(D, np.inf)
        return float(np.mean(D.min(axis=1)))

    @staticmethod
    def compute_length_pixels(centroids: np.ndarray,
                               path_indices: List[int]) -> float:
        """Queue length in pixels along the longest path."""
        if len(path_indices) < 2:
            return 0.0
        total = 0.0
        for i in range(len(path_indices) - 1):
            p1 = centroids[path_indices[i]]
            p2 = centroids[path_indices[i + 1]]
            total += np.linalg.norm(p2 - p1)
        return total

    @staticmethod
    def compute_convex_hull(centroids: np.ndarray) -> np.ndarray:
        if len(centroids) >= 3:
            try:
                hull = ConvexHull(centroids)
                return centroids[hull.vertices].astype(np.int32)
            except Exception:
                pass
        return centroids.astype(np.int32)


# ═════════════════════════════════════════════════════════════
#  QUEUE INFO
# ═════════════════════════════════════════════════════════════

class QueueInfo:
    # Average seconds each person takes at the service point
    SERVICE_SECONDS_PER_PERSON = 30

    __slots__ = (
        "queue_id", "centroid_list", "bbox", "hull_points",
        "person_count", "longest_path", "cluster_width",
        "pca_ratio", "aspect_ratio",
        "avg_velocity", "length_estimate",
        "est_wait_min", "queue_length_m",
        "is_queue", "stability_frames",
    )

    def __init__(self, queue_id: int, centroids: np.ndarray,
                 longest_path: int, pca_ratio: float,
                 aspect_ratio: float, avg_velocity: float,
                 length_px: float, stability: int = 0):
        self.queue_id = queue_id
        self.centroid_list = centroids
        self.person_count = len(centroids)
        self.longest_path = longest_path
        self.pca_ratio = round(pca_ratio, 1)
        self.aspect_ratio = round(aspect_ratio, 1)
        self.avg_velocity = round(avg_velocity, 1)
        self.length_estimate = round(length_px / 96.0, 1)  # approx meters
        self.cluster_width = 0.0  # kept for compat
        self.is_queue = True
        self.stability_frames = stability

        # ── Queue metrics ──
        self.queue_length_m = self.length_estimate
        # Estimated wait = people ahead × service time per person
        self.est_wait_min = round(
            self.person_count * self.SERVICE_SECONDS_PER_PERSON / 60.0, 1
        )

        pad = 35
        self.bbox = (
            int(centroids[:, 0].min()) - pad,
            int(centroids[:, 1].min()) - pad,
            int(centroids[:, 0].max()) + pad,
            int(centroids[:, 1].max()) + pad,
        )
        self.hull_points = ClusterAnalyzer.compute_convex_hull(centroids)


# ═════════════════════════════════════════════════════════════
#  TEMPORAL STATE
# ═════════════════════════════════════════════════════════════

class _ClusterState:
    __slots__ = (
        "centroid", "consecutive_frames", "confirmed", "cluster_id",
        "last_centroids", "last_longest_path",
        "last_pca_ratio", "last_aspect_ratio",
        "last_avg_velocity", "last_length_px",
    )

    def __init__(self, centroid: np.ndarray, cluster_id: int):
        self.centroid = centroid
        self.consecutive_frames = 1
        self.confirmed = False
        self.cluster_id = cluster_id
        self.last_centroids: Optional[np.ndarray] = None
        self.last_longest_path = 0
        self.last_pca_ratio = 0.0
        self.last_aspect_ratio = 0.0
        self.last_avg_velocity = 0.0
        self.last_length_px = 0.0


# ═════════════════════════════════════════════════════════════
#  QUEUE DETECTOR
# ═════════════════════════════════════════════════════════════

class QueueDetector:
    """
    Pipeline: Tracking → DBSCAN → PCA + Graph → Filters → Temporal.

    Key insight: PCA ratio is the PRIMARY discriminator.
      Queue (people in a line) → λ1/λ2 ≈ 5-20+
      Crowd (people in a blob) → λ1/λ2 ≈ 1-2
    """

    # ── Thresholds ──
    PCA_RATIO_MIN = 3.0        # HARD gate: must be elongated
    ASPECT_RATIO_MIN = 2.5     # soft: bbox elongation

    def __init__(self, cfg: Config):
        self.min_cluster = max(cfg.min_cluster_size, 5)
        self.eps = cfg.dbscan_eps
        self.max_velocity = getattr(cfg, 'queue_max_velocity', 15.0)
        self.stability_required = getattr(cfg, 'queue_stability_frames', 5)
        self.min_path_length = getattr(cfg, 'queue_min_path_length', 4)
        self.match_distance = self.eps * 2.5
        self.max_nn_distance = self.eps * 1.5

        self._dbscan = DBSCAN(
            eps=self.eps,
            min_samples=max(self.min_cluster - 1, 2),
        )

        self.tracker = CentroidTracker(
            max_disappeared=15,
            max_distance=self.eps * 0.6,
        )

        self._cluster_states: List[_ClusterState] = []
        self._next_queue_id = 1

    # ─────────────────────────────────────────────────────────

    def detect(self, detections: List[Dict]) -> List[QueueInfo]:
        if len(detections) < self.min_cluster:
            self._decay_clusters()
            return self._get_confirmed_queues()

        raw_centroids = np.array(
            [d["centroid"] for d in detections], dtype=np.float64
        )
        self.tracker.update(raw_centroids)

        labels = self._dbscan.fit_predict(raw_centroids)
        unique_labels = set(labels)
        unique_labels.discard(-1)

        current_candidates = []
        for label in sorted(unique_labels):
            mask = labels == label
            cluster_pts = raw_centroids[mask]

            if len(cluster_pts) < self.min_cluster:
                continue

            # ── HARD GATE 1: PCA elongation ──
            pca_ratio = ClusterAnalyzer.compute_pca_ratio(cluster_pts)
            if pca_ratio < self.PCA_RATIO_MIN:
                continue  # This is a CROWD, not a queue

            # ── HARD GATE 2: Direction consistency (≥70% aligned) ──
            dir_consistency = ClusterAnalyzer.direction_consistency(cluster_pts)
            if dir_consistency < 0.70:
                continue  # People scattered in random directions

            # ── HARD GATE 3: Graph path length ──
            adj = ClusterAnalyzer.build_adjacency(cluster_pts, self.eps)
            path_len, path_indices = ClusterAnalyzer.longest_path_bfs(
                adj, len(cluster_pts)
            )
            if path_len < self.min_path_length:
                continue  # Too short to be a queue

            # ── Metrics for soft scoring ──
            aspect_ratio = ClusterAnalyzer.compute_bbox_aspect_ratio(cluster_pts)
            avg_nn_dist = ClusterAnalyzer.compute_avg_nn_distance(cluster_pts)
            avg_velocity = self.tracker.get_avg_velocity_near(
                cluster_pts, radius=self.eps
            )
            length_px = ClusterAnalyzer.compute_length_pixels(
                cluster_pts, path_indices
            )

            # ── Soft scoring (need ≥ 2 of 3) ──
            soft_score = 0
            if aspect_ratio >= self.ASPECT_RATIO_MIN:
                soft_score += 1
            if avg_velocity < self.max_velocity:
                soft_score += 1
            if avg_nn_dist < self.max_nn_distance:
                soft_score += 1

            if soft_score >= 2:
                current_candidates.append({
                    "centroid": cluster_pts.mean(axis=0),
                    "points": cluster_pts,
                    "longest_path": path_len,
                    "pca_ratio": pca_ratio,
                    "aspect_ratio": aspect_ratio,
                    "avg_velocity": avg_velocity,
                    "length_px": length_px,
                })

        # Temporal stability
        self._update_temporal(current_candidates)
        return self._get_confirmed_queues()

    # ─────────────────────────────────────────────────────────
    #  TEMPORAL STABILITY
    # ─────────────────────────────────────────────────────────

    def _update_temporal(self, candidates: List[Dict]):
        matched_states = set()
        matched_candidates = set()
        n_existing = len(self._cluster_states)

        for ci, cand in enumerate(candidates):
            best_si, best_dist = -1, float("inf")
            for si in range(n_existing):
                if si in matched_states:
                    continue
                state = self._cluster_states[si]
                dist = float(np.linalg.norm(cand["centroid"] - state.centroid))
                if dist < self.match_distance and dist < best_dist:
                    best_dist = dist
                    best_si = si

            if best_si >= 0:
                state = self._cluster_states[best_si]
                state.centroid = cand["centroid"]
                state.consecutive_frames += 1
                state.last_centroids = cand["points"]
                state.last_longest_path = cand["longest_path"]
                state.last_pca_ratio = cand["pca_ratio"]
                state.last_aspect_ratio = cand["aspect_ratio"]
                state.last_avg_velocity = cand["avg_velocity"]
                state.last_length_px = cand["length_px"]
                if state.consecutive_frames >= self.stability_required:
                    state.confirmed = True
                matched_states.add(best_si)
                matched_candidates.add(ci)

        # Register NEW candidates (after matching loop)
        for ci, cand in enumerate(candidates):
            if ci not in matched_candidates:
                ns = _ClusterState(cand["centroid"], self._next_queue_id)
                ns.last_centroids = cand["points"]
                ns.last_longest_path = cand["longest_path"]
                ns.last_pca_ratio = cand["pca_ratio"]
                ns.last_aspect_ratio = cand["aspect_ratio"]
                ns.last_avg_velocity = cand["avg_velocity"]
                ns.last_length_px = cand["length_px"]
                self._next_queue_id += 1
                self._cluster_states.append(ns)

        # Decay ONLY pre-existing unmatched states
        to_remove = []
        for si in range(n_existing):
            if si not in matched_states:
                self._cluster_states[si].consecutive_frames -= 1
                if self._cluster_states[si].consecutive_frames <= 0:
                    to_remove.append(si)
        for si in reversed(to_remove):
            self._cluster_states.pop(si)

    def _decay_clusters(self):
        to_remove = []
        for si, state in enumerate(self._cluster_states):
            state.consecutive_frames -= 1
            if state.consecutive_frames <= 0:
                to_remove.append(si)
        for si in reversed(to_remove):
            self._cluster_states.pop(si)

    def _get_confirmed_queues(self) -> List[QueueInfo]:
        queues = []
        for state in self._cluster_states:
            if state.confirmed and state.last_centroids is not None:
                queues.append(QueueInfo(
                    queue_id=state.cluster_id,
                    centroids=state.last_centroids,
                    longest_path=state.last_longest_path,
                    pca_ratio=state.last_pca_ratio,
                    aspect_ratio=state.last_aspect_ratio,
                    avg_velocity=state.last_avg_velocity,
                    length_px=state.last_length_px,
                    stability=state.consecutive_frames,
                ))
        return queues

    # ─────────────────────────────────────────────────────────
    #  VISUALIZATION
    # ─────────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray, queues: List[QueueInfo],
             scale_x: float = 1.0, scale_y: float = 1.0) -> np.ndarray:
        for q in queues:
            pts = q.hull_points.copy().astype(np.float64)
            pts[:, 0] *= scale_x
            pts[:, 1] *= scale_y
            pts = pts.astype(np.int32)

            bx1 = int(q.bbox[0] * scale_x)
            by1 = int(q.bbox[1] * scale_y)
            bx2 = int(q.bbox[2] * scale_x)
            by2 = int(q.bbox[3] * scale_y)

            color = (0, 255, 255)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)

            if len(pts) >= 3:
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts.reshape(-1, 1, 2)], color)
                cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)
                cv2.polylines(frame, [pts.reshape(-1, 1, 2)], True, color, 2)

            # Label
            lines = [
                f"QUEUE: {q.person_count} ppl | ~{q.queue_length_m}m",
                f"Wait: ~{q.est_wait_min} min",
                f"Stable: {q.stability_frames}f",
            ]

            lx = bx1 + 4
            ly = by1 - 8
            if ly < 40:
                ly = by2 + 20

            max_tw = 0
            line_h = 20
            for line in lines:
                tw, _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                max_tw = max(max_tw, tw)
            box_h = line_h * len(lines) + 8
            cv2.rectangle(frame, (lx - 4, ly - line_h - 2),
                          (lx + max_tw + 6, ly + box_h - line_h),
                          (0, 0, 0), -1)
            cv2.rectangle(frame, (lx - 4, ly - line_h - 2),
                          (lx + max_tw + 6, ly + box_h - line_h),
                          color, 1)

            for i, line in enumerate(lines):
                cv2.putText(frame, line, (lx, ly + i * line_h),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            color if i == 0 else (200, 200, 200),
                            1, cv2.LINE_AA)

        return frame
