"""
People Detection Module — Phase 1
Uses YOLOv8 to detect persons in a video frame.
No drawing / visualization logic lives here (separation of concerns).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from ultralytics import YOLO

# ── project imports ──────────────────────────────────────────
from utils.logger import get_logger

logger = get_logger(__name__)

# ── resolve project root & config ────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def _load_config(path: Path = CONFIG_PATH) -> dict:
    """Load and return the YAML configuration file."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info("Configuration loaded from %s", path)
    return cfg


# ─────────────────────────────────────────────────────────────
class YOLODetector:
    """
    Wraps the Ultralytics YOLOv8 model for person-only detection.

    Attributes:
        model:          The loaded YOLO model.
        conf_threshold: Minimum confidence to keep a detection.
    """

    PERSON_CLASS_ID = 0  # COCO class index for "person"

    def __init__(
        self,
        model_path: str | None = None,
        conf_threshold: float | None = None,
    ) -> None:
        """
        Initialise the detector.

        If *model_path* or *conf_threshold* are ``None`` the values are
        read from ``config/config.yaml``.
        """
        cfg = _load_config()

        self.model_path: str = model_path or cfg["model"]["path"]
        self.conf_threshold: float = (
            conf_threshold
            if conf_threshold is not None
            else cfg["model"]["confidence_threshold"]
        )
        self.imgsz: int = cfg["model"].get("imgsz", 640)

        logger.info(
            "Loading YOLOv8 model: %s  (conf ≥ %.2f, imgsz=%d)",
            self.model_path,
            self.conf_threshold,
            self.imgsz,
        )
        self.model = YOLO(self.model_path)
        logger.info("Model loaded successfully.")

    # ── public API ───────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Run person detection on a single BGR frame.

        Args:
            frame: A NumPy array of shape (H, W, 3) in BGR colour order.

        Returns:
            A list of detection dicts, each containing:
                - ``bbox``       : [x1, y1, x2, y2]  (pixel coords, float)
                - ``confidence`` : detection confidence (float)
                - ``class_id``   : COCO class id (always 0 for person)
        """
        results = self.model(
            frame,
            conf=self.conf_threshold,
            classes=[self.PERSON_CLASS_ID],
            imgsz=self.imgsz,
            verbose=False,
        )

        detections: List[Dict] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                detections.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": conf,
                        "class_id": cls_id,
                    }
                )

        logger.info("Detected %d person(s) in frame.", len(detections))
        return detections
