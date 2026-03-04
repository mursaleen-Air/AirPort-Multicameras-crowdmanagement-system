"""
╔══════════════════════════════════════════════════════════════╗
║  Detection Engine — Pluggable backends for luggage detection ║
╚══════════════════════════════════════════════════════════════╝

Abstract base + two concrete implementations:
    • RoboflowAPIEngine  — hosted API (recommended for accuracy)
    • LocalModelEngine   — local inference (fallback / offline)

Usage:
    engine = RoboflowAPIEngine(confidence=0.15, overlap=0.50)
    detections = engine.detect(frame)
"""

from __future__ import annotations

import abc
import base64
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
import requests


# ─── Data classes ──────────────────────────────────────────

@dataclass
class Detection:
    """A single detected object."""
    bbox: List[float]           # [x1, y1, x2, y2] in detection-space coords
    centroid: tuple             # (cx, cy)
    confidence: float
    class_name: str = "luggage"

    def to_dict(self) -> dict:
        return {
            "bbox": [round(v, 1) for v in self.bbox],
            "centroid": [round(v, 1) for v in self.centroid],
            "confidence": round(self.confidence, 3),
            "class_name": self.class_name,
        }

    def scale(self, sx: float, sy: float) -> "Detection":
        """Return a new Detection with coordinates scaled."""
        return Detection(
            bbox=[
                self.bbox[0] * sx, self.bbox[1] * sy,
                self.bbox[2] * sx, self.bbox[3] * sy,
            ],
            centroid=(self.centroid[0] * sx, self.centroid[1] * sy),
            confidence=self.confidence,
            class_name=self.class_name,
        )


@dataclass
class DetectionResult:
    """Result from a single detection call, with debug info."""
    detections: List[Detection] = field(default_factory=list)
    frame_resolution: tuple = (0, 0)       # (w, h) of frame sent to detector
    api_time_ms: float = 0.0
    avg_confidence: float = 0.0
    backend: str = ""

    @property
    def count(self) -> int:
        return len(self.detections)


# ─── Abstract base class ──────────────────────────────────

class DetectionEngine(abc.ABC):
    """Abstract detection backend."""

    def __init__(self, confidence: float = 0.15, overlap: float = 0.50):
        self.confidence = confidence
        self.overlap = overlap

    @abc.abstractmethod
    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run detection on a pre-processed frame. Returns raw detections."""
        ...

    @property
    @abc.abstractmethod
    def name(self) -> str:
        ...


# ─── Roboflow Hosted API ──────────────────────────────────

class RoboflowAPIEngine(DetectionEngine):
    """Detect via Roboflow hosted inference API."""

    def __init__(
        self,
        api_key: str = "ZoGNvDQ7Mlczzmm8oVRe",
        project_id: str = "luggage-identifier",
        model_version: int = 3,
        confidence: float = 0.15,
        overlap: float = 0.50,
        jpeg_quality: int = 95,
        timeout: int = 10,
    ):
        super().__init__(confidence, overlap)
        self.api_key = api_key
        self.api_url = f"https://detect.roboflow.com/{project_id}/{model_version}"
        self.jpeg_quality = jpeg_quality
        self.timeout = timeout

    @property
    def name(self) -> str:
        return "RoboflowAPI"

    def detect(self, frame: np.ndarray) -> DetectionResult:
        h, w = frame.shape[:2]
        t0 = time.perf_counter()

        # Encode as high-quality JPEG
        _, buf = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        img_b64 = base64.b64encode(buf).decode("utf-8")

        conf_pct = int(self.confidence * 100)
        overlap_pct = int(self.overlap * 100)

        resp = requests.post(
            self.api_url,
            params={
                "api_key": self.api_key,
                "confidence": conf_pct,
                "overlap": overlap_pct,
            },
            data=img_b64,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=self.timeout,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        detections: List[Detection] = []

        if resp.status_code == 200:
            result = resp.json()
            for p in result.get("predictions", []):
                cx = float(p.get("x", 0))
                cy = float(p.get("y", 0))
                pw = float(p.get("width", 0))
                ph = float(p.get("height", 0))
                conf = float(p.get("confidence", 0))
                cls = p.get("class", "luggage")

                detections.append(Detection(
                    bbox=[cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2],
                    centroid=(cx, cy),
                    confidence=conf,
                    class_name=cls,
                ))
        else:
            raise ConnectionError(
                f"API returned {resp.status_code}: {resp.text[:200]}"
            )

        avg_conf = (
            sum(d.confidence for d in detections) / len(detections)
            if detections else 0.0
        )

        return DetectionResult(
            detections=detections,
            frame_resolution=(w, h),
            api_time_ms=elapsed_ms,
            avg_confidence=avg_conf,
            backend=self.name,
        )


# ─── Local Model (fallback) ───────────────────────────────

class LocalModelEngine(DetectionEngine):
    """Detect via locally-downloaded Roboflow model."""

    def __init__(
        self,
        api_key: str = "ZoGNvDQ7Mlczzmm8oVRe",
        model_id: str = "luggage-identifier/3",
        confidence: float = 0.15,
        overlap: float = 0.50,
    ):
        super().__init__(confidence, overlap)
        self.api_key = api_key
        self.model_id = model_id
        self._model = None

    @property
    def name(self) -> str:
        return "LocalModel"

    def _load(self):
        if self._model is None:
            os.environ["ROBOFLOW_API_KEY"] = self.api_key
            from inference import get_model
            print("  [LocalModelEngine] Loading model locally...")
            self._model = get_model(model_id=self.model_id, api_key=self.api_key)
            print("  [LocalModelEngine] ✔ Model loaded.")

    def detect(self, frame: np.ndarray) -> DetectionResult:
        self._load()
        h, w = frame.shape[:2]
        t0 = time.perf_counter()

        results = self._model.infer(
            frame,
            confidence=self.confidence,
            iou_threshold=self.overlap,
        )[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        predictions = (
            results.predictions if hasattr(results, "predictions") else []
        )
        detections: List[Detection] = []

        for pred in predictions:
            conf = float(pred.confidence) if hasattr(pred, "confidence") else 0
            cx = float(pred.x) if hasattr(pred, "x") else 0
            cy = float(pred.y) if hasattr(pred, "y") else 0
            pw = float(pred.width) if hasattr(pred, "width") else 0
            ph = float(pred.height) if hasattr(pred, "height") else 0
            cls = str(pred.class_name) if hasattr(pred, "class_name") else "luggage"

            detections.append(Detection(
                bbox=[cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2],
                centroid=(cx, cy),
                confidence=conf,
                class_name=cls,
            ))

        avg_conf = (
            sum(d.confidence for d in detections) / len(detections)
            if detections else 0.0
        )

        return DetectionResult(
            detections=detections,
            frame_resolution=(w, h),
            api_time_ms=elapsed_ms,
            avg_confidence=avg_conf,
            backend=self.name,
        )


# ─── YOLOv8 Local Luggage Engine ─────────────────────────

# COCO class IDs for luggage-related objects
LUGGAGE_COCO_CLASSES = {
    24: "backpack",
    26: "handbag",
    28: "suitcase",
}


class YOLOv8LuggageEngine(DetectionEngine):
    """
    Detect luggage using YOLOv8 model with COCO luggage classes.

    Uses the standard YOLOv8 model (trained on COCO) to detect:
        - backpack   (class 24)
        - handbag    (class 26)
        - suitcase   (class 28)

    This is FAST (local GPU/CPU inference) and RELIABLE compared
    to the Roboflow hosted API.
    """

    def __init__(
        self,
        model_path: str = "yolov8m.pt",
        confidence: float = 0.25,
        overlap: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
    ):
        super().__init__(confidence, overlap)
        self._model_path = model_path
        self._imgsz = imgsz
        self._model = None
        self._device = device
        self._target_classes = list(LUGGAGE_COCO_CLASSES.keys())

    @property
    def name(self) -> str:
        return "YOLOv8-Luggage"

    def _load(self):
        """Lazy-load the YOLOv8 model."""
        if self._model is None:
            from ultralytics import YOLO

            print(f"  [YOLOv8LuggageEngine] Loading model: {self._model_path}")

            # Resolve device
            device = self._device
            if device == "auto":
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"

            self._model = YOLO(self._model_path)
            self._resolved_device = device
            print(f"  [YOLOv8LuggageEngine] ✔ Model loaded on {device}")

    def detect(self, frame: np.ndarray) -> DetectionResult:
        self._load()
        h, w = frame.shape[:2]
        t0 = time.perf_counter()

        # Run YOLOv8 inference — filter to luggage classes only
        results = self._model(
            frame,
            conf=self.confidence,
            iou=self.overlap,
            classes=self._target_classes,
            imgsz=self._imgsz,
            device=self._resolved_device,
            verbose=False,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        detections: List[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = LUGGAGE_COCO_CLASSES.get(cls_id, "luggage")

                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0

                detections.append(Detection(
                    bbox=[x1, y1, x2, y2],
                    centroid=(cx, cy),
                    confidence=conf,
                    class_name=cls_name,
                ))

        avg_conf = (
            sum(d.confidence for d in detections) / len(detections)
            if detections else 0.0
        )

        return DetectionResult(
            detections=detections,
            frame_resolution=(w, h),
            api_time_ms=elapsed_ms,
            avg_confidence=avg_conf,
            backend=self.name,
        )
