"""
╔══════════════════════════════════════════════════════════════╗
║  Queue Detector v4 — Graph Connectivity + Serpentine Queues ║
╚══════════════════════════════════════════════════════════════╝

Pipeline per frame:
    Step 1 — YOLO detections → person bboxes + centroids
    Step 2 — Centroid Tracker → persistent IDs + velocity
    Step 3 — DBSCAN → spatial clusters
    Step 4 — Graph connectivity analysis per cluster
    Step 5 — Width + velocity + path-length filter
    Step 6 — Temporal stability (≥N consecutive frames)

Decision rule (soft 3-of-4 voting):
    cluster_size ≥ 4              AND
    longest_path_length ≥ 4       (+1)
    cluster_width ≤ max_width     (+1)
    avg_velocity < threshold      (+1)
    avg_nn_distance < eps*1.2     (+1)
    score ≥ 3                     AND
    persisted ≥ stability_frames  →  CONFIRMED QUEUE

Handles curved, serpentine, diagonal queues — no linearity required.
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
#  CENTROID TRACKER (lightweight, with velocity)
# ═════════════════════════════════════════════════════════════

class CentroidTracker:
    """
    Nearest-neighbour centroid tracker with velocity estimation.
    Assigns persistent IDs. Tracks position history for velocity.
    """

    def __init__(self, max_disappeared: int = 15, max_distance: float = 80.0):
        self._next_id = 0
        self._objects: OrderedDict[int, np.ndarray] = OrderedDict()
        self._prev_positions: Dict[int, np.ndarray] = {}
        self._velocities: Dict[int, float] = {}
        self._disappeared: Dict[int, int] = {}
        self._max_disappeared = max_disappeared
        self._max_distance = max_distance

    def update(self, centroids: np.ndarray) -> Dict[int, np.ndarray]:
        """Update tracker with new centroids. Returns id → position."""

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
        """Average velocity of tracked persons near the given centroids."""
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
#  GRAPH-BASED CLUSTER ANALYZER
# ═════════════════════════════════════════════════════════════

class ClusterAnalyzer:
    """Graph connectivity and geometry analysis for queue detection."""

    @staticmethod
    def build_adjacency(centroids: np.ndarray, radius: float) -> List[List[int]]:
        """Build adjacency list: edge if distance < radius."""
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
        """
        Find the diameter of the graph (longest shortest path).
        Uses double-BFS: BFS from node 0 to find farthest node,
        then BFS from that node to find the true farthest.

        Returns (path_length_in_nodes, path_node_indices).
        """
        if n == 0:
            return 0, []
        if n == 1:
            return 1, [0]

        def bfs_farthest(start: int) -> Tuple[int, Dict[int, int]]:
            """BFS from start, return (farthest_node, parent_map)."""
            visited = {start: -1}  # node → parent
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

        # First BFS from node 0
        end1, _ = bfs_farthest(0)
        # Second BFS from the farthest node found
        end2, parents = bfs_farthest(end1)

        # Reconstruct path
        path = []
        node = end2
        while node != -1:
            path.append(node)
            node = parents[node]
        path.reverse()

        return len(path), path

    @staticmethod
    def compute_cluster_width(centroids: np.ndarray,
                               path_indices: List[int],
                               px_per_meter: float = 96.0) -> float:
        """
        Compute average perpendicular width of the cluster
        relative to the longest-path direction.

        Projects all points onto the axis defined by
        the longest path endpoints, then measures spread
        perpendicular to that axis.

        Returns width in meters.
        """
        if len(path_indices) < 2 or len(centroids) < 2:
            return 0.0

        # Direction vector of the longest path
        start_pt = centroids[path_indices[0]]
        end_pt = centroids[path_indices[-1]]
        direction = end_pt - start_pt
        length = np.linalg.norm(direction)
        if length < 1e-6:
            return 0.0

        # Unit direction and perpendicular
        unit_dir = direction / length
        perp = np.array([-unit_dir[1], unit_dir[0]])

        # Project all centroids onto perpendicular axis
        centered = centroids - start_pt
        perp_projections = centered @ perp

        width_px = perp_projections.max() - perp_projections.min()
        return round(width_px / px_per_meter, 2)

    @staticmethod
    def compute_avg_nn_distance(centroids: np.ndarray) -> float:
        """Average nearest-neighbour distance."""
        if len(centroids) < 2:
            return 0.0
        D = cdist(centroids, centroids)
        np.fill_diagonal(D, np.inf)
        return float(np.mean(D.min(axis=1)))

    @staticmethod
    def compute_length_estimate(centroids: np.ndarray,
                                 path_indices: List[int],
                                 px_per_meter: float = 96.0) -> float:
        """
        Queue length along the longest path (sum of consecutive distances).
        """
        if len(path_indices) < 2:
            return 0.0

        total = 0.0
        for i in range(len(path_indices) - 1):
            p1 = centroids[path_indices[i]]
            p2 = centroids[path_indices[i + 1]]
            total += np.linalg.norm(p2 - p1)

        return round(total / px_per_meter, 1)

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
#  QUEUE INFO (data object)
# ═════════════════════════════════════════════════════════════

class QueueInfo:
    """Data for a confirmed queue region."""
    __slots__ = (
        "queue_id", "centroid_list", "bbox", "hull_points",
        "person_count", "longest_path", "cluster_width",
        "avg_velocity", "length_estimate",
        "is_queue", "stability_frames",
    )

    def __init__(self, queue_id: int, centroids: np.ndarray,
                 longest_path: int, cluster_width: float,
                 avg_velocity: float, length_estimate: float,
                 stability: int = 0):
        self.queue_id = queue_id
        self.centroid_list = centroids
        self.person_count = len(centroids)
        self.longest_path = longest_path
        self.cluster_width = cluster_width
        self.avg_velocity = round(avg_velocity, 1)
        self.length_estimate = length_estimate
        self.is_queue = True
        self.stability_frames = stability

        pad = 35
        self.bbox = (
            int(centroids[:, 0].min()) - pad,
            int(centroids[:, 1].min()) - pad,
            int(centroids[:, 0].max()) + pad,
            int(centroids[:, 1].max()) + pad,
        )

        self.hull_points = ClusterAnalyzer.compute_convex_hull(centroids)


# ═════════════════════════════════════════════════════════════
#  TEMPORAL CLUSTER STATE
# ═════════════════════════════════════════════════════════════

class _ClusterState:
    """Tracks a candidate queue cluster across frames."""
    __slots__ = (
        "centroid", "consecutive_frames", "confirmed", "cluster_id",
        "last_centroids", "last_longest_path", "last_cluster_width",
        "last_avg_velocity", "last_length_estimate",
    )

    def __init__(self, centroid: np.ndarray, cluster_id: int):
        self.centroid = centroid
        self.consecutive_frames = 1
        self.confirmed = False
        self.cluster_id = cluster_id
        self.last_centroids: Optional[np.ndarray] = None
        self.last_longest_path = 0
        self.last_cluster_width = 0.0
        self.last_avg_velocity = 0.0
        self.last_length_estimate = 0.0


# ═════════════════════════════════════════════════════════════
#  QUEUE DETECTOR (main orchestrator)
# ═════════════════════════════════════════════════════════════

class QueueDetector:
    """
    Full pipeline: Tracking → DBSCAN → Graph Connectivity → Filters → Temporal → Draw.

    Config keys used:
        dbscan_eps, min_cluster_size,
        queue_max_velocity, queue_stability_frames,
        queue_max_width, queue_min_path_length
    """

    def __init__(self, cfg: Config):
        self.min_cluster = max(cfg.min_cluster_size, 3)
        self.eps = cfg.dbscan_eps * 1.2          # +20% for serpentine spacing
        self.max_velocity = getattr(cfg, 'queue_max_velocity', 15.0)
        self.stability_required = getattr(cfg, 'queue_stability_frames', 2)
        self.max_width = getattr(cfg, 'queue_max_width', 5.0)         # meters
        self.min_path_length = getattr(cfg, 'queue_min_path_length', 3)  # nodes
        self.match_distance = self.eps * 2.5     # generous temporal matching
        self.max_nn_distance = self.eps * 1.5    # relaxed neighbor distance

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

        print(
            f"  [QueueDetector] init: min_cluster={self.min_cluster}, "
            f"eps={self.eps:.0f}, max_vel={self.max_velocity}, "
            f"stability≥{self.stability_required}, "
            f"max_width={self.max_width}m, min_path={self.min_path_length}"
        )

    # ─────────────────────────────────────────────────────────
    #  DETECTION PIPELINE
    # ─────────────────────────────────────────────────────────

    def detect(self, detections: List[Dict]) -> List[QueueInfo]:
        """
        Full queue detection pipeline.

        Args:
            detections: List of dicts with "centroid" → (cx, cy).

        Returns:
            List of QueueInfo — only temporally confirmed queues.
        """
        if len(detections) < self.min_cluster:
            self._decay_clusters()
            return self._get_confirmed_queues()

        # Step 2 — Track centroids (persistent IDs + velocity)
        raw_centroids = np.array(
            [d["centroid"] for d in detections], dtype=np.float64
        )
        self.tracker.update(raw_centroids)

        # Step 3 — DBSCAN spatial clustering
        labels = self._dbscan.fit_predict(raw_centroids)
        unique_labels = set(labels)
        unique_labels.discard(-1)

        # Steps 4–5 — Graph connectivity + filter checks
        current_candidates = []
        for label in sorted(unique_labels):
            mask = labels == label
            cluster_pts = raw_centroids[mask]

            if len(cluster_pts) < self.min_cluster:
                continue

            # Step 4 — Graph connectivity analysis
            adj = ClusterAnalyzer.build_adjacency(cluster_pts, self.eps)
            path_len, path_indices = ClusterAnalyzer.longest_path_bfs(
                adj, len(cluster_pts)
            )

            # Step 5 — Compute metrics
            cluster_width = ClusterAnalyzer.compute_cluster_width(
                cluster_pts, path_indices
            )
            avg_nn_dist = ClusterAnalyzer.compute_avg_nn_distance(cluster_pts)
            avg_velocity = self.tracker.get_avg_velocity_near(
                cluster_pts, radius=self.eps
            )
            length_est = ClusterAnalyzer.compute_length_estimate(
                cluster_pts, path_indices
            )

            # Debug log — print ALL cluster metrics before filtering
            print(
                f"  [QueueDet] Cluster: size={len(cluster_pts)}, "
                f"path={path_len}, width={cluster_width:.2f}m, "
                f"NN={avg_nn_dist:.1f}, vel={avg_velocity:.1f}, "
                f"len={length_est:.1f}m"
            )

            # Soft scoring: 3-of-4 criteria must pass
            score = 0
            if path_len >= self.min_path_length:
                score += 1
            if cluster_width <= self.max_width:
                score += 1
            if avg_velocity < self.max_velocity:
                score += 1
            if avg_nn_dist < self.max_nn_distance:
                score += 1

            passes = score >= 3

            if passes:
                current_candidates.append({
                    "centroid": cluster_pts.mean(axis=0),
                    "points": cluster_pts,
                    "longest_path": path_len,
                    "cluster_width": cluster_width,
                    "avg_velocity": avg_velocity,
                    "length_estimate": length_est,
                })
            else:
                print(
                    f"  [QueueDet] REJECTED: score={score}/4 "
                    f"(path≥{self.min_path_length}:{path_len >= self.min_path_length}, "
                    f"width≤{self.max_width}:{cluster_width <= self.max_width}, "
                    f"vel<{self.max_velocity}:{avg_velocity < self.max_velocity}, "
                    f"nn<{self.max_nn_distance:.0f}:{avg_nn_dist < self.max_nn_distance})"
                )

        # Step 6 — Temporal stability matching
        self._update_temporal(current_candidates)

        return self._get_confirmed_queues()

    # ─────────────────────────────────────────────────────────
    #  TEMPORAL STABILITY
    # ─────────────────────────────────────────────────────────

    def _update_temporal(self, candidates: List[Dict]):
        """Match current candidates to existing temporal states."""
        matched_states = set()
        matched_candidates = set()
        n_existing = len(self._cluster_states)  # count BEFORE adding new

        print(f"    [Temporal] {len(candidates)} candidates, {n_existing} existing states")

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
                state.last_cluster_width = cand["cluster_width"]
                state.last_avg_velocity = cand["avg_velocity"]
                state.last_length_estimate = cand["length_estimate"]
                if state.consecutive_frames >= self.stability_required:
                    state.confirmed = True
                matched_states.add(best_si)
                matched_candidates.add(ci)
                print(f"    [Temporal]   ✓ cand {ci} → state {best_si} (dist={best_dist:.0f}, frames={state.consecutive_frames}, confirmed={state.confirmed})")
            else:
                print(f"    [Temporal]   ✗ cand {ci} → NO MATCH (new)")

        # Register new candidates (appended AFTER matching)
        for ci, cand in enumerate(candidates):
            if ci not in matched_candidates:
                ns = _ClusterState(cand["centroid"], self._next_queue_id)
                ns.last_centroids = cand["points"]
                ns.last_longest_path = cand["longest_path"]
                ns.last_cluster_width = cand["cluster_width"]
                ns.last_avg_velocity = cand["avg_velocity"]
                ns.last_length_estimate = cand["length_estimate"]
                self._next_queue_id += 1
                self._cluster_states.append(ns)
                print(f"    [Temporal]   + NEW state for cand {ci} (id={ns.cluster_id})")

        # Decay unmatched states — ONLY pre-existing ones (not newly added)
        to_remove = []
        for si in range(n_existing):
            if si not in matched_states:
                self._cluster_states[si].consecutive_frames -= 1
                if self._cluster_states[si].consecutive_frames <= 0:
                    to_remove.append(si)
                    print(f"    [Temporal]   - EXPIRED state {si} (id={self._cluster_states[si].cluster_id})")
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
                    cluster_width=state.last_cluster_width,
                    avg_velocity=state.last_avg_velocity,
                    length_estimate=state.last_length_estimate,
                    stability=state.consecutive_frames,
                ))
        return queues

    # ─────────────────────────────────────────────────────────
    #  VISUALIZATION
    # ─────────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray, queues: List[QueueInfo],
             scale_x: float = 1.0, scale_y: float = 1.0) -> np.ndarray:
        """
        Draw confirmed queues on frame:
        - Bounding box (cyan)
        - Convex hull fill (semi-transparent)
        - Debug overlay with all metrics
        """
        for q in queues:
            pts = q.hull_points.copy().astype(np.float64)
            pts[:, 0] *= scale_x
            pts[:, 1] *= scale_y
            pts = pts.astype(np.int32)

            bx1 = int(q.bbox[0] * scale_x)
            by1 = int(q.bbox[1] * scale_y)
            bx2 = int(q.bbox[2] * scale_x)
            by2 = int(q.bbox[3] * scale_y)

            color = (0, 255, 255)  # cyan

            # Bounding box
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 3)

            # Convex hull semi-transparent fill
            if len(pts) >= 3:
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts.reshape(-1, 1, 2)], color)
                cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
                cv2.polylines(frame, [pts.reshape(-1, 1, 2)], True, color, 2)

            # Debug overlay label block
            lines = [
                f"QUEUE DETECTED: {q.person_count} people",
                f"Path: {q.longest_path} | Width: {q.cluster_width}m",
                f"Vel: {q.avg_velocity} | Len: ~{q.length_estimate}m",
                f"Stable: {q.stability_frames}f",
            ]

            lx = bx1 + 4
            ly = by1 - 8
            if ly < 60:
                ly = by2 + 20

            # Background
            max_tw = 0
            line_h = 20
            for line in lines:
                tw, _ = cv2.getTextSize(
                    line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
                )[0]
                max_tw = max(max_tw, tw)
            box_h = line_h * len(lines) + 12
            cv2.rectangle(frame, (lx - 4, ly - line_h - 4),
                          (lx + max_tw + 8, ly + box_h - line_h),
                          (0, 0, 0), -1)
            cv2.rectangle(frame, (lx - 4, ly - line_h - 4),
                          (lx + max_tw + 8, ly + box_h - line_h),
                          color, 2)

            # Text lines
            for i, line in enumerate(lines):
                text_color = color if i == 0 else (200, 200, 200)
                thickness = 2 if i == 0 else 1
                cv2.putText(frame, line, (lx, ly + i * line_h),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            text_color, thickness, cv2.LINE_AA)

        return frame
