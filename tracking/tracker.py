"""
Multi-Object Tracking Module — Phase 2
Provides persistent ID-based tracking for detected persons.
Uses YOLOv8's built-in BYTETrack tracker for lightweight,
high-performance multi-object tracking.

Tracking is fully separated from detection (separation of concerns).
"""

from __future__ import annotations

from typing import Dict, List, Set

import numpy as np
from ultralytics import YOLO

from utils.logger import get_logger

logger = get_logger(__name__)


class MultiObjectTracker:
    """
    Wraps YOLOv8's built-in tracker (BYTETrack) to assign and maintain
    persistent IDs across video frames.

    Attributes:
        model:           The loaded YOLO model used for tracking.
        conf_threshold:  Minimum confidence for detections fed to tracker.
        _known_ids:      Set of IDs seen so far (used for new-ID logging).
    """

    PERSON_CLASS_ID = 0  # COCO class index for "person"

    def __init__(
        self,
        model_path: str = "yolov8s.pt",
        conf_threshold: float = 0.15,
        imgsz: int = 1280,
    ) -> None:
        """
        Initialise the tracker.

        Args:
            model_path:      Path to the YOLOv8 weights file.
            conf_threshold:  Minimum detection confidence.
            imgsz:           Input image size for inference.
        """
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.model = YOLO(model_path)
        self._known_ids: Set[int] = set()

        logger.info(
            "MultiObjectTracker initialised  (model=%s, conf≥%.2f, imgsz=%d)",
            model_path,
            conf_threshold,
            imgsz,
        )

    # ── public API ───────────────────────────────────────────
    def update(
        self,
        detections: List[Dict],   # kept in signature per spec (unused — see note)
        frame: np.ndarray,
    ) -> List[Dict]:
        """
        Run tracking on a single BGR frame and return tracked persons
        with persistent IDs.

        .. note::
           YOLOv8's ``model.track()`` performs detection + tracking in one
           call, so the *detections* parameter from Phase 1 is accepted
           for interface compatibility but the tracker re-detects
           internally to maintain its state.  This is the recommended
           pattern from Ultralytics.

        Args:
            detections: Phase-1 detection list (for interface compat).
            frame:      NumPy array of shape (H, W, 3), BGR.

        Returns:
            A list of tracked-person dicts::

                [
                    {
                        "id":   int,          # persistent track ID
                        "bbox": [x1, y1, x2, y2]
                    },
                    ...
                ]
        """
        results = self.model.track(
            frame,
            persist=True,               # keep IDs across frames
            conf=self.conf_threshold,
            classes=[self.PERSON_CLASS_ID],
            imgsz=self.imgsz,
            verbose=False,
        )

        tracked: List[Dict] = []

        for result in results:
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue

            for box in boxes:
                track_id = int(box.id[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Log when a brand-new ID appears
                if track_id not in self._known_ids:
                    self._known_ids.add(track_id)
                    logger.info("🆕 New track ID created: %d", track_id)

                tracked.append(
                    {
                        "id": track_id,
                        "bbox": [x1, y1, x2, y2],
                    }
                )

        logger.debug(
            "Tracking update: %d active track(s), %d total unique IDs",
            len(tracked),
            len(self._known_ids),
        )
        return tracked
