"""
╔══════════════════════════════════════════════════════════════╗
║  Inference Engine                                           ║
║  Single YOLOv8n model, batch inference across all streams   ║
╚══════════════════════════════════════════════════════════════╝

Key design:
    - Model loaded ONCE on GPU (or CPU fallback)
    - Batch inference: all streams' frames passed in one call
    - Returns per-frame person centroids + bounding boxes
    - No tracking, no segmentation — raw detections only

GPU Memory:
    YOLOv8n weights  ≈ 6 MB (FP32) / 3 MB (FP16)
    Inference @480px ≈ 180 MB
    Batch of 15      ≈  80 MB extra
    Total           ≈ 260 MB (safe for MX250)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from ultralytics import YOLO

from config import Config


PERSON_CLASS_ID = 0


class InferenceEngine:
    """
    Singleton-style YOLO inference wrapper.
    Loads the model once and provides batch detection.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = YOLO(cfg.model_path)

        # Force model to target device on first call
        self._device = cfg.resolved_device
        print(f"  [InferenceEngine] Model loaded: {cfg.model_path}")
        print(f"  [InferenceEngine] Device: {self._device}, imgsz: {cfg.imgsz}")

    def detect_batch(
        self, frames: List[np.ndarray], stream_ids: List[str]
    ) -> Dict[str, List[Dict]]:
        """
        Run YOLO on a batch of frames (one per stream).

        Args:
            frames:     List of BGR np.ndarrays (can be different sizes).
            stream_ids: Parallel list of stream identifiers.

        Returns:
            Dict mapping stream_id → list of detections:
                [{"bbox": [x1,y1,x2,y2], "centroid": (cx,cy), "conf": float}, ...]
        """
        if not frames:
            return {}

        # Run batch inference — YOLO handles list of frames natively
        results = self.model(
            frames,
            conf=self.cfg.confidence,
            classes=[PERSON_CLASS_ID],
            imgsz=self.cfg.imgsz,
            device=self._device,
            verbose=False,
        )

        # Split results back per stream
        output: Dict[str, List[Dict]] = {}
        for i, (result, sid) in enumerate(zip(results, stream_ids)):
            detections = []
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cx = (x1 + x2) / 2
                    cy = y2  # bottom-center (feet position)
                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "centroid": (cx, cy),
                        "conf": conf,
                    })
            output[sid] = detections

        return output

    def detect_single(self, frame: np.ndarray) -> List[Dict]:
        """Convenience: detect on a single frame."""
        results = self.detect_batch([frame], ["single"])
        return results.get("single", [])
