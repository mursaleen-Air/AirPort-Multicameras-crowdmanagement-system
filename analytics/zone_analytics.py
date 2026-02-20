"""
Zone Analytics Module — Phase 3
Polygon-based zone occupancy counting using Shapely.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from shapely.geometry import Point, Polygon

from utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZONES_PATH = PROJECT_ROOT / "config" / "zones.json"


class ZoneAnalytics:
    """
    Counts how many tracked persons fall inside pre-defined polygon zones.

    Uses the **centroid** of each bounding box (midpoint of bottom edge)
    as the person's position — this is more accurate than the bbox center
    for overhead / angled camera views because the feet are the true
    ground-plane location.

    Attributes:
        zones: Dict mapping zone name → Shapely Polygon.
    """

    def __init__(self, zones_path: str | Path | None = None) -> None:
        """
        Load zone polygons from a JSON file.

        Args:
            zones_path: Path to the zones JSON.  Defaults to
                        ``config/zones.json``.
        """
        self.zones_path = Path(zones_path) if zones_path else ZONES_PATH
        self.zones: Dict[str, Polygon] = {}
        self.load_zones()

    # ── loading ──────────────────────────────────────────────
    def load_zones(self) -> None:
        """Read ``zones.json`` and build Shapely Polygon objects."""
        if not self.zones_path.exists():
            logger.warning(
                "Zones file not found at %s — run draw_zones.py first!",
                self.zones_path,
            )
            return

        with open(self.zones_path, "r") as f:
            raw: Dict[str, List[List[int]]] = json.load(f)

        for name, points in raw.items():
            if len(points) < 3:
                logger.warning("Zone '%s' has < 3 points — skipping.", name)
                continue
            self.zones[name] = Polygon(points)
            logger.info(
                "Zone '%s' loaded  (%d vertices, area=%.0f px²)",
                name,
                len(points),
                self.zones[name].area,
            )

    # ── public API ───────────────────────────────────────────
    def count_people_in_zones(
        self, tracked_objects: List[Dict]
    ) -> Dict[str, int]:
        """
        Count how many tracked persons are inside each zone.

        Uses the **bottom-center** of each bounding box as the person's
        ground-plane position.

        Args:
            tracked_objects: List of dicts from the tracker, each with
                             ``"id"`` and ``"bbox"`` keys.

        Returns:
            Dict mapping zone name → person count, e.g.::

                {"queue_area": 5, "processing_area": 3}
        """
        counts: Dict[str, int] = {name: 0 for name in self.zones}

        for obj in tracked_objects:
            x1, y1, x2, y2 = obj["bbox"]
            # Bottom-center of bbox ≈ feet position
            cx = (x1 + x2) / 2
            cy = y2  # bottom edge
            pt = Point(cx, cy)

            for zone_name, polygon in self.zones.items():
                if polygon.contains(pt):
                    counts[zone_name] += 1

        logger.debug("Zone counts: %s", counts)
        return counts

    # ── helpers ──────────────────────────────────────────────
    def get_zone_polygons_raw(self) -> Dict[str, List[List[int]]]:
        """Return the raw polygon coords for drawing overlays."""
        if not self.zones_path.exists():
            return {}
        with open(self.zones_path, "r") as f:
            return json.load(f)
