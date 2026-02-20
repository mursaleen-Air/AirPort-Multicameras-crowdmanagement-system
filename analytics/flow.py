"""
Flow Tracking Module — Phase 6
Counts people crossing a virtual line and tracks direction.
Uses centroid position from consecutive frames to detect crossings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import yaml

from utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class FlowTracker:
    """
    Counts how many tracked persons cross a virtual line.

    Crossing detection uses the **sign of the cross-product** between the
    line direction vector and the movement vector.  A change in sign from
    one frame to the next means the person crossed the line.

    Directions:
        - **"in"**   — crossed from the positive side to the negative side
        - **"out"**  — crossed from the negative side to the positive side

    No double-counting: once an ID crosses, it is added to a ``_counted``
    set and ignored on subsequent frames.

    Attributes:
        line_a, line_b: Endpoints of the counting line.
        count_in:       Number of people that crossed "in".
        count_out:      Number of people that crossed "out".
        _prev_pos:      Previous centroid positions keyed by track ID.
        _prev_side:     Previous side-of-line keyed by track ID.
        _counted:       Set of IDs already counted (no double-counting).
        _crossing_times: List of frame indices when crossings happened.
    """

    def __init__(
        self,
        line_a: Tuple[int, int] | None = None,
        line_b: Tuple[int, int] | None = None,
        config_path: str | Path | None = None,
        fps: float = 30.0,
    ) -> None:
        cfg_path = Path(config_path) if config_path else CONFIG_PATH
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f)

        flow_cfg = cfg.get("flow_line", {})
        self.line_a: Tuple[int, int] = tuple(line_a or flow_cfg.get("point_a", [200, 850]))
        self.line_b: Tuple[int, int] = tuple(line_b or flow_cfg.get("point_b", [1700, 850]))
        self.fps = fps

        self.count_in: int = 0
        self.count_out: int = 0

        self._prev_side: Dict[int, float] = {}   # track_id → side (+1 or -1)
        self._counted: Set[int] = set()
        self._crossing_times: List[int] = []      # frame indices of crossings
        self._frame_count: int = 0

        logger.info(
            "FlowTracker initialised  (line: %s → %s, fps=%.0f)",
            self.line_a, self.line_b, self.fps,
        )

    # ── public API ───────────────────────────────────────────
    def update(self, tracked_objects: List[Dict]) -> Dict:
        """
        Process one frame of tracked objects and detect line crossings.

        Args:
            tracked_objects: List of dicts with ``"id"`` and ``"bbox"``.

        Returns:
            Dict with::

                {
                    "count_in": int,
                    "count_out": int,
                    "total_crossings": int,
                    "flow_rate_per_minute": float,
                }
        """
        self._frame_count += 1

        for obj in tracked_objects:
            tid = obj["id"]
            x1, y1, x2, y2 = obj["bbox"]
            # Bottom-center centroid (feet position)
            cx = (x1 + x2) / 2
            cy = y2

            # Which side of the line is this point on?
            side = self._side_of_line(cx, cy)

            if tid in self._counted:
                # Already counted — skip
                continue

            if tid in self._prev_side:
                prev = self._prev_side[tid]
                # Crossing detected: sign changed
                if prev != 0 and side != 0 and prev != side:
                    if side < 0:
                        self.count_in += 1
                        direction = "IN"
                    else:
                        self.count_out += 1
                        direction = "OUT"

                    self._counted.add(tid)
                    self._crossing_times.append(self._frame_count)
                    logger.info(
                        "🚶 ID %d crossed line [%s]  (total: in=%d, out=%d)",
                        tid, direction, self.count_in, self.count_out,
                    )

            self._prev_side[tid] = side

        # Clean up IDs that are no longer tracked
        active_ids = {obj["id"] for obj in tracked_objects}
        stale = [tid for tid in self._prev_side if tid not in active_ids]
        for tid in stale:
            del self._prev_side[tid]

        # Flow rate
        total = self.count_in + self.count_out
        elapsed_min = (self._frame_count / self.fps) / 60.0
        flow_rate = total / elapsed_min if elapsed_min > 0 else 0.0

        return {
            "count_in": self.count_in,
            "count_out": self.count_out,
            "total_crossings": total,
            "flow_rate_per_minute": round(flow_rate, 1),
        }

    # ── geometry helpers ─────────────────────────────────────
    def _side_of_line(self, px: float, py: float) -> float:
        """
        Determine which side of the line a point is on using the
        cross product of (line_direction) × (point - line_a).

        Returns:
            +1.0 if on the positive side,
            -1.0 if on the negative side,
             0.0 if exactly on the line.
        """
        ax, ay = self.line_a
        bx, by = self.line_b

        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)

        if cross > 0:
            return 1.0
        elif cross < 0:
            return -1.0
        return 0.0

    def get_line_coords(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Return the line endpoints for drawing."""
        return self.line_a, self.line_b
