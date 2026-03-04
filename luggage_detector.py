"""
╔══════════════════════════════════════════════════════════════╗
║  Luggage Detection Pipeline                                  ║
║  Frame preparation → Detection → Coordinate scaling →        ║
║  Congestion scoring                                          ║
╚══════════════════════════════════════════════════════════════╝

Architecture:
    RAW FRAME (any resolution)
    → prepare_frame_for_detection()  (standardise to 1280×720, aspect-safe)
    → DetectionEngine.detect()       (pluggable: API or local)
    → scale bboxes back to original resolution
    → congestion scoring + clustering (on original coords)
    → return LuggageCongestion

Detection NEVER runs on UI-resized frames.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from detection_engine import (
    Detection,
    DetectionEngine,
    DetectionResult,
    RoboflowAPIEngine,
    LocalModelEngine,
    YOLOv8LuggageEngine,
)


# ═════════════════════════════════════════════════════════════
#  DATA CLASSES
# ═════════════════════════════════════════════════════════════

class LuggageCongestion:
    """Congestion summary for a single stream/frame."""

    __slots__ = (
        "total_items", "detections", "density_level",
        "congestion_score", "cluster_count", "debug",
    )

    def __init__(
        self,
        total_items: int,
        detections: List[Detection],
        density_level: str,
        congestion_score: float,
        cluster_count: int = 0,
        debug: Optional[dict] = None,
    ):
        self.total_items = total_items
        self.detections = detections
        self.density_level = density_level        # LOW / MEDIUM / HIGH / CRITICAL
        self.congestion_score = congestion_score   # 0.0 – 1.0
        self.cluster_count = cluster_count
        self.debug = debug or {}

    def to_dict(self) -> dict:
        return {
            "total_luggage": self.total_items,
            "density_level": self.density_level,
            "congestion_score": round(self.congestion_score, 2),
            "cluster_count": self.cluster_count,
            "items": [d.to_dict() for d in self.detections],
        }


# ═════════════════════════════════════════════════════════════
#  FRAME PREPARATION
# ═════════════════════════════════════════════════════════════

# Target detection resolution: 1280×720
DETECT_W = 1280
DETECT_H = 720


def prepare_frame_for_detection(frame: np.ndarray) -> tuple:
    """
    Resize frame to standard detection resolution while preserving aspect ratio.
    Adds black letterbox bars if needed.

    Returns:
        (det_frame, scale_x, scale_y, pad_x, pad_y)
        - det_frame: the 1280×720 frame ready for detection
        - scale_x/y: factors to map detection coords back to original
        - pad_x/y: letterbox offsets to subtract before scaling
    """
    orig_h, orig_w = frame.shape[:2]
    target_w, target_h = DETECT_W, DETECT_H

    # Compute scale to fit within target while preserving aspect ratio
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    # Resize
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Letterbox: center the resized image on a black canvas
    det_frame = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    det_frame[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    # Scale factors to convert from detection coords back to original
    # detection coord → subtract pad → divide by scale → original coord
    return det_frame, scale, pad_x, pad_y


def scale_detections_to_original(
    detections: List[Detection],
    scale: float,
    pad_x: int,
    pad_y: int,
) -> List[Detection]:
    """Map detection coordinates from 1280×720 detection space back to original frame."""
    scaled = []
    for det in detections:
        x1 = (det.bbox[0] - pad_x) / scale
        y1 = (det.bbox[1] - pad_y) / scale
        x2 = (det.bbox[2] - pad_x) / scale
        y2 = (det.bbox[3] - pad_y) / scale
        cx = (det.centroid[0] - pad_x) / scale
        cy = (det.centroid[1] - pad_y) / scale

        scaled.append(Detection(
            bbox=[x1, y1, x2, y2],
            centroid=(cx, cy),
            confidence=det.confidence,
            class_name=det.class_name,
        ))
    return scaled


# ═════════════════════════════════════════════════════════════
#  LUGGAGE DETECTOR (orchestrator)
# ═════════════════════════════════════════════════════════════

class LuggageDetector:
    """
    Production-ready luggage detection pipeline.

    Features:
        • Pluggable detection engine (API or local)
        • Auto-fallback: API → local if API fails
        • Standardized detection resolution (1280×720, aspect-safe)
        • Frame sampling: skip N frames, reuse last result
        • Congestion scoring with EMA smoothing
        • Debug logging with timing + resolution info
    """

    def __init__(
        self,
        confidence: float = 0.25,
        overlap: float = 0.45,
        use_api: bool = False,
        detect_every_n: int = 1,       # frame sampling: detect every Nth frame
        ema_alpha: float = 0.3,
        debug: bool = True,
        model_path: str = "yolov8m.pt",
        imgsz: int = 640,
        device: str = "auto",
    ):
        self.confidence = confidence
        self.overlap = overlap
        self.detect_every_n = max(1, detect_every_n)
        self._ema_alpha = ema_alpha
        self._debug = debug

        # Build engines — YOLOv8 is now the PRIMARY engine
        # It detects COCO luggage classes: backpack, handbag, suitcase
        self._primary: DetectionEngine = YOLOv8LuggageEngine(
            model_path=model_path,
            confidence=confidence,
            overlap=overlap,
            imgsz=imgsz,
            device=device,
        )
        # Fallback to Roboflow API only if YOLOv8 fails
        self._fallback: Optional[DetectionEngine] = (
            RoboflowAPIEngine(confidence=confidence, overlap=overlap)
            if use_api else None
        )
        self._api_failures = 0
        self._max_api_failures = 5

        # Per-stream state
        self._smoothed_score: Dict[str, float] = {}
        self._frame_counters: Dict[str, int] = {}
        self._last_result: Dict[str, LuggageCongestion] = {}

    @property
    def engine_name(self) -> str:
        if self._api_failures >= self._max_api_failures and self._fallback:
            return self._fallback.name
        return self._primary.name

    def detect(
        self, raw_frame: np.ndarray, stream_id: str = "default"
    ) -> LuggageCongestion:
        """
        Full detection pipeline on a RAW camera frame.

        1. Check frame sampling — skip if not due
        2. Prepare frame (resize to detection resolution, letterbox)
        3. Run detection engine
        4. Scale coordinates back to original resolution
        5. Compute congestion metrics
        6. Return result

        Args:
            raw_frame:  Original camera frame (any resolution). NOT UI-resized.
            stream_id:  Camera identifier for per-stream state.
        """
        orig_h, orig_w = raw_frame.shape[:2]

        # ── Frame sampling ───────────────────────────────────
        counter = self._frame_counters.get(stream_id, 0) + 1
        self._frame_counters[stream_id] = counter

        if counter % self.detect_every_n != 0:
            # Reuse last result
            cached = self._last_result.get(stream_id)
            if cached is not None:
                return cached

        # ── Prepare frame for detection ──────────────────────
        det_frame, scale, pad_x, pad_y = prepare_frame_for_detection(raw_frame)

        # ── Run detection ────────────────────────────────────
        result = self._run_detection(det_frame, stream_id)

        # ── Scale back to original resolution ────────────────
        detections_orig = scale_detections_to_original(
            result.detections, scale, pad_x, pad_y
        )

        # ── Debug logging ────────────────────────────────────
        if self._debug and detections_orig:
            print(
                f"  [{self.engine_name}] {stream_id}: "
                f"{len(detections_orig)} items | "
                f"det:{DETECT_W}x{DETECT_H} → orig:{orig_w}x{orig_h} | "
                f"avg_conf:{result.avg_confidence:.0%} | "
                f"{result.api_time_ms:.0f}ms"
            )

        # ── Congestion scoring ───────────────────────────────
        congestion = self._compute_congestion(
            detections_orig, raw_frame.shape, stream_id, result
        )

        self._last_result[stream_id] = congestion
        return congestion

    # ─── Detection dispatch ─────────────────────────────────

    def _run_detection(
        self, det_frame: np.ndarray, stream_id: str
    ) -> DetectionResult:
        """Run detection with automatic fallback."""
        # Use fallback if API has failed too many times
        if self._api_failures >= self._max_api_failures and self._fallback:
            return self._fallback.detect(det_frame)

        try:
            result = self._primary.detect(det_frame)
            self._api_failures = 0  # reset on success
            return result
        except Exception as e:
            self._api_failures += 1
            engine = self._primary.name
            print(
                f"  [{engine}] Error on {stream_id}: {e} "
                f"(failure {self._api_failures}/{self._max_api_failures})"
            )
            if self._fallback:
                try:
                    return self._fallback.detect(det_frame)
                except Exception as e2:
                    print(f"  [Fallback] Also failed on {stream_id}: {e2}")

            # Return empty result on total failure
            return DetectionResult(backend="FAILED")

    # ─── Congestion scoring ─────────────────────────────────

    def _compute_congestion(
        self,
        detections: List[Detection],
        frame_shape: tuple,
        stream_id: str,
        result: DetectionResult,
    ) -> LuggageCongestion:
        """Score congestion from detections."""
        total = len(detections)
        raw_score = self._congestion_score(detections, frame_shape)
        cluster_count = self._count_clusters(detections)

        # EMA smoothing per stream
        prev = self._smoothed_score.get(stream_id, raw_score)
        smoothed = self._ema_alpha * raw_score + (1 - self._ema_alpha) * prev
        self._smoothed_score[stream_id] = smoothed

        density = self._classify_density(total, smoothed)

        debug_info = {
            "detect_resolution": f"{DETECT_W}x{DETECT_H}",
            "original_resolution": f"{frame_shape[1]}x{frame_shape[0]}",
            "api_time_ms": round(result.api_time_ms, 1),
            "avg_confidence": round(result.avg_confidence, 3),
            "backend": result.backend,
        }

        return LuggageCongestion(
            total_items=total,
            detections=detections,
            density_level=density,
            congestion_score=smoothed,
            cluster_count=cluster_count,
            debug=debug_info,
        )

    # ─── Drawing ────────────────────────────────────────────

    def draw(
        self, frame: np.ndarray, congestion: LuggageCongestion
    ) -> np.ndarray:
        """Draw bounding boxes + labels on frame, scaled to resolution."""
        frame = frame.copy()
        fh = frame.shape[0]

        # Scale factor: normalise everything to a 480px reference height
        s = fh / 480.0
        font_scale = 0.45 * s
        thickness = max(1, round(1 * s))
        box_thickness = max(1, round(2 * s))

        level_colors = {
            "LOW": (0, 200, 0),
            "MEDIUM": (0, 220, 220),
            "HIGH": (0, 140, 255),
            "CRITICAL": (0, 0, 255),
        }
        box_color = level_colors.get(congestion.density_level, (255, 255, 255))

        for det in congestion.detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, box_thickness)

            label = f"{det.class_name} {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            pad = max(2, round(3 * s))
            cv2.rectangle(
                frame, (x1, y1 - th - pad * 2), (x1 + tw + pad * 2, y1),
                box_color, -1,
            )
            cv2.putText(
                frame, label, (x1 + pad, y1 - pad),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                thickness, cv2.LINE_AA,
            )

        return frame

    # ─── Static helpers ─────────────────────────────────────

    @staticmethod
    def _congestion_score(
        detections: List[Detection], frame_shape: tuple
    ) -> float:
        """Congestion = count factor + area packing ratio. Returns 0..1."""
        if not detections:
            return 0.0
        h, w = frame_shape[:2]
        frame_area = max(h * w, 1)
        total_bbox_area = sum(
            max(0, d.bbox[2] - d.bbox[0]) * max(0, d.bbox[3] - d.bbox[1])
            for d in detections
        )
        area_ratio = total_bbox_area / frame_area
        count_factor = min(len(detections) / 30.0, 1.0)
        score = 0.5 * count_factor + 0.5 * min(area_ratio * 5, 1.0)
        return min(score, 1.0)

    @staticmethod
    def _count_clusters(
        detections: List[Detection], dist_threshold: float = 120.0
    ) -> int:
        """Greedy clustering by centroid distance."""
        if not detections:
            return 0
        centroids = [d.centroid for d in detections]
        visited = [False] * len(centroids)
        clusters = 0
        for i in range(len(centroids)):
            if visited[i]:
                continue
            clusters += 1
            stack = [i]
            while stack:
                idx = stack.pop()
                if visited[idx]:
                    continue
                visited[idx] = True
                cx, cy = centroids[idx]
                for j in range(len(centroids)):
                    if not visited[j]:
                        dx = centroids[j][0] - cx
                        dy = centroids[j][1] - cy
                        if (dx * dx + dy * dy) < dist_threshold ** 2:
                            stack.append(j)
        return clusters

    @staticmethod
    def _classify_density(count: int, score: float) -> str:
        if count >= 15 or score >= 0.7:
            return "CRITICAL"
        elif count >= 8 or score >= 0.45:
            return "HIGH"
        elif count >= 3 or score >= 0.2:
            return "MEDIUM"
        return "LOW"
