"""
╔══════════════════════════════════════════════════════════════╗
║  Queue Detector v7 — Roboflow Local Inference               ║
╚══════════════════════════════════════════════════════════════╝

Uses a purpose-trained Roboflow model (queue-management/1) running
LOCALLY to detect queue formations — no cloud API calls.

Pipeline:  Frame → Local Model → Queue bounding boxes → QueueInfo
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import cv2
import numpy as np

from config import Config

logger = logging.getLogger("QueueDetector")

# ─── Lazy-loaded local model ───────────────────────────────
_queue_model = None
API_KEY = "ZoGNvDQ7Mlczzmm8oVRe"


def _get_queue_model():
    """Load queue-management model locally (downloaded once, cached)."""
    global _queue_model
    if _queue_model is None:
        os.environ["ROBOFLOW_API_KEY"] = API_KEY
        from inference import get_model
        print("  [QueueDetector] Loading queue-management model locally...")
        _queue_model = get_model(model_id="queue-management/1", api_key=API_KEY)
        print("  [QueueDetector] ✔ Model loaded.")
    return _queue_model


# ═════════════════════════════════════════════════════════════
#  QUEUE INFO
# ═════════════════════════════════════════════════════════════

class QueueInfo:
    SERVICE_SECONDS_PER_PERSON = 30

    __slots__ = (
        "queue_id", "centroid_list", "bbox", "hull_points",
        "person_count", "longest_path", "cluster_width",
        "pca_ratio", "aspect_ratio",
        "avg_velocity", "length_estimate",
        "est_wait_min", "queue_length_m",
        "is_queue", "stability_frames", "confidence",
    )

    def __init__(self, queue_id: int, bbox: tuple,
                 person_count: int = 0,
                 confidence: float = 0.0,
                 stability: int = 1):
        self.queue_id = queue_id
        self.confidence = round(confidence, 2)
        self.person_count = person_count
        self.is_queue = True
        self.stability_frames = stability

        x1, y1, x2, y2 = bbox
        self.bbox = (int(x1), int(y1), int(x2), int(y2))

        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        self.centroid_list = np.array([[cx, cy]], dtype=np.float64)

        self.hull_points = np.array([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
        ], dtype=np.int32)

        bw = abs(x2 - x1)
        bh = abs(y2 - y1)
        length_px = max(bw, bh)
        self.length_estimate = round(length_px / 96.0, 1)
        self.queue_length_m = self.length_estimate

        self.est_wait_min = round(
            self.person_count * self.SERVICE_SECONDS_PER_PERSON / 60.0, 1
        ) if self.person_count > 0 else round(self.length_estimate * 0.5, 1)

        self.longest_path = 0
        self.cluster_width = round(min(bw, bh) / 96.0, 1)
        self.pca_ratio = 0.0
        self.aspect_ratio = round(max(bw, bh) / max(min(bw, bh), 1), 1)
        self.avg_velocity = 0.0


# ═════════════════════════════════════════════════════════════
#  TEMPORAL STATE
# ═════════════════════════════════════════════════════════════

class _QueueState:
    __slots__ = (
        "queue_id", "bbox", "consecutive_frames", "confirmed",
        "confidence", "person_count",
    )

    def __init__(self, queue_id: int, bbox: tuple, confidence: float):
        self.queue_id = queue_id
        self.bbox = bbox
        self.confidence = confidence
        self.consecutive_frames = 1
        self.confirmed = False
        self.person_count = 0


# ═════════════════════════════════════════════════════════════
#  QUEUE DETECTOR  (local Roboflow model)
# ═════════════════════════════════════════════════════════════

class QueueDetector:
    """
    Detect queues using Roboflow's queue-management model running locally.
    Model weights are downloaded once and cached.
    """

    MIN_CONFIDENCE = 0.30

    def __init__(self, cfg: Config, stream_id: str = "default"):
        self.cfg = cfg
        self.stream_id = stream_id
        self.stability_required = getattr(cfg, 'queue_stability_frames', 3)
        self._states: List[_QueueState] = []
        self._next_id = 1
        self._match_iou_threshold = 0.3

        # Not used but kept for interface compat
        self.tracker = None

    # ─────────────────────────────────────────────────────────

    def detect(self, detections: List[Dict],
               frame: Optional[np.ndarray] = None) -> List[QueueInfo]:
        """
        Detect queues in the frame using local Roboflow model.

        Args:
            detections: YOLO/head person detections (for counting)
            frame: BGR numpy array

        Returns:
            List of confirmed QueueInfo objects
        """
        if frame is None:
            self._decay_states()
            return self._get_confirmed()

        # Run local inference
        raw_dets = self._run_local_inference(frame)

        # Count people inside each detected queue bbox
        candidates = []
        for det in raw_dets:
            bbox = det["bbox"]
            people_inside = self._count_people_in_bbox(detections, bbox)
            candidates.append({
                "bbox": bbox,
                "confidence": det["confidence"],
                "person_count": people_inside,
            })

        self._update_temporal(candidates)
        return self._get_confirmed()

    # ─────────────────────────────────────────────────────────

    def _run_local_inference(self, frame: np.ndarray) -> List[Dict]:
        """Run queue detection model locally on the frame."""
        try:
            model = _get_queue_model()
            results = model.infer(frame)[0]

            raw_detections = []
            predictions = results.predictions if hasattr(results, 'predictions') else []

            for pred in predictions:
                conf = float(pred.confidence) if hasattr(pred, 'confidence') else 0
                if conf < self.MIN_CONFIDENCE:
                    continue

                # Local inference returns x, y (center), width, height
                cx = float(pred.x) if hasattr(pred, 'x') else 0
                cy = float(pred.y) if hasattr(pred, 'y') else 0
                w = float(pred.width) if hasattr(pred, 'width') else 0
                h = float(pred.height) if hasattr(pred, 'height') else 0

                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2

                raw_detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf,
                    "class": str(pred.class_name) if hasattr(pred, 'class_name') else "queue",
                })

            return raw_detections

        except Exception as e:
            logger.warning(f"Local inference error: {e}")
            return []

    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _count_people_in_bbox(detections: List[Dict], bbox: tuple) -> int:
        x1, y1, x2, y2 = bbox
        count = 0
        for det in detections:
            cx, cy = det["centroid"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                count += 1
        return count

    @staticmethod
    def _compute_iou(box1: tuple, box2: tuple) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0.0

    # ─────────────────────────────────────────────────────────
    #  TEMPORAL STABILITY
    # ─────────────────────────────────────────────────────────

    def _update_temporal(self, candidates: List[Dict]):
        matched_states = set()
        matched_candidates = set()
        n_existing = len(self._states)

        for ci, cand in enumerate(candidates):
            best_si, best_iou = -1, 0.0
            for si in range(n_existing):
                if si in matched_states:
                    continue
                iou = self._compute_iou(cand["bbox"], self._states[si].bbox)
                if iou > self._match_iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_si = si

            if best_si >= 0:
                state = self._states[best_si]
                state.bbox = cand["bbox"]
                state.confidence = cand["confidence"]
                state.person_count = cand["person_count"]
                state.consecutive_frames += 1
                if state.consecutive_frames >= self.stability_required:
                    state.confirmed = True
                matched_states.add(best_si)
                matched_candidates.add(ci)

        for ci, cand in enumerate(candidates):
            if ci not in matched_candidates:
                ns = _QueueState(self._next_id, cand["bbox"], cand["confidence"])
                ns.person_count = cand["person_count"]
                self._next_id += 1
                self._states.append(ns)

        to_remove = []
        for si in range(n_existing):
            if si not in matched_states:
                self._states[si].consecutive_frames -= 1
                if self._states[si].consecutive_frames <= 0:
                    to_remove.append(si)
        for si in reversed(to_remove):
            self._states.pop(si)

    def _decay_states(self):
        to_remove = []
        for si, state in enumerate(self._states):
            state.consecutive_frames -= 1
            if state.consecutive_frames <= 0:
                to_remove.append(si)
        for si in reversed(to_remove):
            self._states.pop(si)

    def _get_confirmed(self) -> List[QueueInfo]:
        queues = []
        for state in self._states:
            if state.confirmed:
                queues.append(QueueInfo(
                    queue_id=state.queue_id,
                    bbox=state.bbox,
                    person_count=state.person_count,
                    confidence=state.confidence,
                    stability=state.consecutive_frames,
                ))
        return queues

    # ─────────────────────────────────────────────────────────
    #  VISUALIZATION
    # ─────────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray, queues: List[QueueInfo],
             scale_x: float = 1.0, scale_y: float = 1.0) -> np.ndarray:
        for q in queues:
            bx1 = int(q.bbox[0] * scale_x)
            by1 = int(q.bbox[1] * scale_y)
            bx2 = int(q.bbox[2] * scale_x)
            by2 = int(q.bbox[3] * scale_y)

            color = (0, 255, 255)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)

            overlay = frame.copy()
            cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, -1)
            cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)

            lines = [
                f"QUEUE: {q.person_count} ppl | ~{q.queue_length_m}m",
                f"Wait: ~{q.est_wait_min} min | Conf: {q.confidence}",
                f"Stable: {q.stability_frames}f",
            ]

            lx = bx1 + 4
            ly = by1 - 8
            if ly < 50:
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
