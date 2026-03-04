"""
╔══════════════════════════════════════════════════════════════╗
║  Inference Engine                                           ║
║  Roboflow head-detection model (local inference)            ║
╚══════════════════════════════════════════════════════════════╝

Person detection using Roboflow's head-detection-vornn/2 model
running locally. Head detection is more reliable for overhead
airport cameras where bodies overlap but heads are visible.
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np

from config import Config

API_KEY = "ZoGNvDQ7Mlczzmm8oVRe"

# ─── Lazy-loaded head detection model ──────────────────────
_head_model = None


def _get_head_model():
    """Load head-detection model locally (downloaded once, cached)."""
    global _head_model
    if _head_model is None:
        os.environ["ROBOFLOW_API_KEY"] = API_KEY
        from inference import get_model
        print("  [InferenceEngine] Loading head-detection model locally...")
        _head_model = get_model(model_id="head-detection-vornn/2", api_key=API_KEY)
        print("  [InferenceEngine] ✔ Head model loaded.")
    return _head_model


class InferenceEngine:
    """Person detection via Roboflow head-detection model (local)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._device = cfg.resolved_device
        print(f"  [InferenceEngine] Device: {self._device}, imgsz: {cfg.imgsz}")

        # Preload head model
        _get_head_model()

    def detect_batch(
        self, frames: List[np.ndarray], stream_ids: List[str]
    ) -> Dict[str, List[Dict]]:
        """
        Run head detection on each frame.

        Returns:
            Dict mapping stream_id → list of detections:
                [{"bbox": [x1,y1,x2,y2], "centroid": (cx,cy), "conf": float}, ...]
        """
        if not frames:
            return {}

        model = _get_head_model()
        output: Dict[str, List[Dict]] = {}

        for frame, sid in zip(frames, stream_ids):
            detections = []
            try:
                results = model.infer(frame)[0]
                predictions = results.predictions if hasattr(results, 'predictions') else []

                for pred in predictions:
                    conf = float(pred.confidence) if hasattr(pred, 'confidence') else 0
                    if conf < self.cfg.confidence:
                        continue

                    cx = float(pred.x) if hasattr(pred, 'x') else 0
                    cy = float(pred.y) if hasattr(pred, 'y') else 0
                    w = float(pred.width) if hasattr(pred, 'width') else 0
                    h = float(pred.height) if hasattr(pred, 'height') else 0

                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2

                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "centroid": (cx, cy),
                        "conf": conf,
                    })

            except Exception as e:
                print(f"  [InferenceEngine] Error on {sid}: {e}")

            output[sid] = detections

        return output

    def detect_single(self, frame: np.ndarray) -> List[Dict]:
        """Convenience: detect on a single frame."""
        results = self.detect_batch([frame], ["single"])
        return results.get("single", [])
