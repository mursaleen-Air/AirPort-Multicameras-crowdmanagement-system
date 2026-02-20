"""
Density Estimation Module — Phase 4
Classifies zone occupancy into density levels: LOW, MEDIUM, HIGH, CRITICAL.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Dict

import yaml

from utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class DensityLevel(str, Enum):
    """Human-readable density classification."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class DensityEstimator:
    """
    Classifies the person-count in each zone into a density level
    using configurable thresholds from ``config.yaml``.

    Threshold logic (defaults)::

        0  – 5   →  LOW
        6  – 15  →  MEDIUM
        16 – 30  →  HIGH
        31+      →  CRITICAL

    Attributes:
        thresholds: Dict mapping level name → upper-bound count.
    """

    def __init__(self, config_path: str | Path | None = None) -> None:
        cfg_path = Path(config_path) if config_path else CONFIG_PATH
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f)

        density_cfg = cfg.get("density", {})
        raw = density_cfg.get("thresholds", {"LOW": 5, "MEDIUM": 15, "HIGH": 30})

        # Store as ordered list of (upper_bound, level) for classification
        self.thresholds = {
            DensityLevel.LOW: raw.get("LOW", 5),
            DensityLevel.MEDIUM: raw.get("MEDIUM", 15),
            DensityLevel.HIGH: raw.get("HIGH", 30),
        }

        logger.info(
            "DensityEstimator initialised  (LOW≤%d, MEDIUM≤%d, HIGH≤%d, else CRITICAL)",
            self.thresholds[DensityLevel.LOW],
            self.thresholds[DensityLevel.MEDIUM],
            self.thresholds[DensityLevel.HIGH],
        )

    # ── public API ───────────────────────────────────────────
    def classify(self, zone_counts: Dict[str, int]) -> Dict[str, DensityLevel]:
        """
        Classify each zone's person count into a density level.

        Args:
            zone_counts: Dict from ZoneAnalytics, e.g.
                         ``{"queue_area": 12, "processing_area": 4}``

        Returns:
            Dict mapping zone name → DensityLevel, e.g.
            ``{"queue_area": DensityLevel.MEDIUM, "processing_area": DensityLevel.LOW}``
        """
        result: Dict[str, DensityLevel] = {}

        for zone_name, count in zone_counts.items():
            level = self._classify_count(count)
            result[zone_name] = level
            logger.debug("Zone '%s': %d people → %s", zone_name, count, level.value)

        return result

    def _classify_count(self, count: int) -> DensityLevel:
        """Map a single count to a density level."""
        if count <= self.thresholds[DensityLevel.LOW]:
            return DensityLevel.LOW
        elif count <= self.thresholds[DensityLevel.MEDIUM]:
            return DensityLevel.MEDIUM
        elif count <= self.thresholds[DensityLevel.HIGH]:
            return DensityLevel.HIGH
        else:
            return DensityLevel.CRITICAL
