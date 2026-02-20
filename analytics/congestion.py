"""
Congestion Detection Module — Phase 4
Triggers a congestion alert when density is HIGH/CRITICAL
or the person count exceeds an absolute threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import yaml

from analytics.density import DensityLevel
from utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class CongestionDetector:
    """
    Determines whether a zone is *congested* based on:

    1. Density level is ``HIGH`` or ``CRITICAL``, **OR**
    2. Raw person count exceeds ``person_count_threshold`` from config.

    Attributes:
        person_count_threshold: Absolute count trigger.
    """

    CONGESTED_LEVELS = {DensityLevel.HIGH, DensityLevel.CRITICAL}

    def __init__(self, config_path: str | Path | None = None) -> None:
        cfg_path = Path(config_path) if config_path else CONFIG_PATH
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f)

        cong_cfg = cfg.get("congestion", {})
        self.person_count_threshold: int = cong_cfg.get("person_count_threshold", 25)

        logger.info(
            "CongestionDetector initialised  (threshold=%d, triggers on HIGH/CRITICAL)",
            self.person_count_threshold,
        )

    # ── public API ───────────────────────────────────────────
    def check(
        self,
        zone_counts: Dict[str, int],
        density_levels: Dict[str, DensityLevel],
    ) -> Dict[str, bool]:
        """
        Evaluate congestion status for each zone.

        Args:
            zone_counts:    Per-zone person counts from ZoneAnalytics.
            density_levels: Per-zone density levels from DensityEstimator.

        Returns:
            Dict mapping zone name → ``True`` if congested, e.g.
            ``{"queue_area": True, "processing_area": False}``
        """
        result: Dict[str, bool] = {}

        for zone_name in zone_counts:
            count = zone_counts[zone_name]
            level = density_levels.get(zone_name, DensityLevel.LOW)

            is_congested = (
                level in self.CONGESTED_LEVELS
                or count > self.person_count_threshold
            )

            result[zone_name] = is_congested

            if is_congested:
                logger.warning(
                    "⚠️  CONGESTION in '%s': %d people, density=%s",
                    zone_name, count, level.value,
                )
            else:
                logger.debug(
                    "Zone '%s' OK: %d people, density=%s",
                    zone_name, count, level.value,
                )

        return result
