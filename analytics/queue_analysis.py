"""
Queue & Wait Time Analysis Module — Phase 5
Tracks queue length and estimates average wait time by measuring
how long each tracked person remains inside the queue zone.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class QueueAnalyzer:
    """
    Estimates queue length and average wait time for a specific zone
    (default: ``queue_area``).

    Dwell tracking logic:
        - When a tracked ID first appears in the zone, record the timestamp.
        - While the ID remains in the zone, accumulate dwell time.
        - When the ID leaves the zone, move it to the "completed" list.
        - Average wait time = mean dwell time across all IDs that have
          been (or are still) in the zone.

    Attributes:
        zone_name:     Name of the zone to monitor (e.g. ``"queue_area"``).
        _active:       Dict[track_id → entry_timestamp] for IDs currently in zone.
        _dwell_times:  List of completed dwell durations (seconds).
        fps:           Video FPS (used for frame-based time if not real-time).
        _frame_count:  Internal frame counter.
    """

    def __init__(
        self,
        zone_name: str = "queue_area",
        fps: float = 30.0,
        use_real_time: bool = False,
    ) -> None:
        """
        Args:
            zone_name:     The zone to monitor for queue analysis.
            fps:           Frames per second of the video (for frame-based timing).
            use_real_time: If True, use wall-clock time instead of frame counting.
        """
        self.zone_name = zone_name
        self.fps = fps
        self.use_real_time = use_real_time

        self._active: Dict[int, float] = {}       # track_id → entry time (seconds)
        self._dwell_times: List[float] = []        # completed dwell durations
        self._frame_count: int = 0

        logger.info(
            "QueueAnalyzer initialised  (zone='%s', fps=%.1f, real_time=%s)",
            zone_name, fps, use_real_time,
        )

    # ── public API ───────────────────────────────────────────
    def update(
        self,
        tracked_objects: List[Dict],
        zone_counts: Dict[str, int],
    ) -> Dict:
        """
        Update queue state for the current frame.

        Args:
            tracked_objects: List of tracked dicts with ``"id"`` and ``"bbox"``.
            zone_counts:     Per-zone person counts from ZoneAnalytics
                             (used to identify which IDs are in the queue zone).

        Returns:
            Dict with::

                {
                    "queue_length": int,
                    "average_wait_seconds": float,
                    "average_wait_minutes": float,
                    "current_active_ids": int,
                    "total_completed": int,
                }
        """
        self._frame_count += 1
        current_time = self._get_current_time()

        # Determine which tracked IDs are in the queue zone
        # We need the actual IDs, not just the count — so we re-check
        # using the zone_counts structure. The caller should also pass
        # the zone-assigned IDs, but for simplicity we'll accept the
        # tracked_objects + zone_counts approach and use a helper.
        ids_in_zone = self._ids_in_zone
        current_ids_in_zone = set(ids_in_zone) if ids_in_zone else set()

        # ── Handle entries (new IDs appearing in zone) ───────
        for tid in current_ids_in_zone:
            if tid not in self._active:
                self._active[tid] = current_time
                logger.debug("ID %d entered queue zone at t=%.2fs", tid, current_time)

        # ── Handle exits (IDs that left the zone) ────────────
        exited = [tid for tid in self._active if tid not in current_ids_in_zone]
        for tid in exited:
            entry_time = self._active.pop(tid)
            dwell = current_time - entry_time
            if dwell > 0:
                self._dwell_times.append(dwell)
                logger.debug(
                    "ID %d left queue zone after %.1fs dwell", tid, dwell
                )

        # ── Compute stats ────────────────────────────────────
        queue_length = len(current_ids_in_zone)

        # Average wait = mean of completed + currently active dwell times
        all_dwells = list(self._dwell_times)
        for tid, entry_time in self._active.items():
            all_dwells.append(current_time - entry_time)

        avg_wait_sec = sum(all_dwells) / len(all_dwells) if all_dwells else 0.0
        avg_wait_min = avg_wait_sec / 60.0

        result = {
            "queue_length": queue_length,
            "average_wait_seconds": round(avg_wait_sec, 2),
            "average_wait_minutes": round(avg_wait_min, 2),
            "current_active_ids": len(self._active),
            "total_completed": len(self._dwell_times),
        }

        logger.debug("Queue stats: %s", result)
        return result

    def update_with_zone_ids(
        self,
        ids_in_zone: set[int],
    ) -> Dict:
        """
        Simplified update that directly accepts the set of IDs currently
        in the queue zone (avoids re-computing point-in-polygon).

        Args:
            ids_in_zone: Set of track IDs currently inside the queue zone.

        Returns:
            Same dict as ``update()``.
        """
        self._ids_in_zone = ids_in_zone
        # Delegate to update() which reads self._ids_in_zone
        return self._compute(ids_in_zone)

    def _compute(self, current_ids_in_zone: set[int]) -> Dict:
        """Core computation shared by both update methods."""
        self._frame_count += 1
        current_time = self._get_current_time()

        # Handle entries
        for tid in current_ids_in_zone:
            if tid not in self._active:
                self._active[tid] = current_time
                logger.debug("ID %d entered queue at t=%.2fs", tid, current_time)

        # Handle exits
        exited = [tid for tid in self._active if tid not in current_ids_in_zone]
        for tid in exited:
            entry_time = self._active.pop(tid)
            dwell = current_time - entry_time
            if dwell > 0:
                self._dwell_times.append(dwell)
                logger.debug("ID %d left queue after %.1fs", tid, dwell)

        # Stats
        queue_length = len(current_ids_in_zone)
        all_dwells = list(self._dwell_times)
        for entry_time in self._active.values():
            all_dwells.append(current_time - entry_time)

        avg_sec = sum(all_dwells) / len(all_dwells) if all_dwells else 0.0

        return {
            "queue_length": queue_length,
            "average_wait_seconds": round(avg_sec, 2),
            "average_wait_minutes": round(avg_sec / 60.0, 2),
            "current_active_ids": len(self._active),
            "total_completed": len(self._dwell_times),
        }

    # ── helpers ──────────────────────────────────────────────
    def _get_current_time(self) -> float:
        """Return current time in seconds (wall-clock or frame-based)."""
        if self.use_real_time:
            return time.time()
        return self._frame_count / self.fps

    # Property to track zone IDs from the simpler update() path
    _ids_in_zone: set = set()
