"""
╔══════════════════════════════════════════════════════════════╗
║  Video Manager                                              ║
║  Manages multiple video streams with frame skipping         ║
╚══════════════════════════════════════════════════════════════╝

Responsibilities:
    - Opens / closes multiple video captures
    - Computes per-stream frame skip to achieve target FPS
    - Reads frames and tracks which streams are ready
    - Handles resolution differences automatically
    - Gracefully handles end-of-stream
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import Config


class StreamState:
    """Internal state for a single video stream."""

    __slots__ = ("stream_id", "cap", "fps", "frame_skip", "frame_count",
                 "total_frames", "width", "height", "last_frame",
                 "last_queues", "last_detections", "finished")

    def __init__(self, stream_id: str, cap: cv2.VideoCapture,
                 frame_skip: int):
        self.stream_id = stream_id
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_skip = frame_skip
        self.frame_count = 0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.last_frame: Optional[np.ndarray] = None
        self.last_queues: list = []       # cached queue results for skipped frames
        self.last_detections: list = []   # cached person detections for skipped frames
        self.finished = False



class VideoManager:
    """
    Manages N video streams for round-robin processing.

    Usage:
        vm = VideoManager(cfg)
        vm.open_all()
        while vm.has_active_streams():
            ready_frames, ready_ids = vm.read_round_robin()
            # process ready_frames in batch ...
        vm.close_all()
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.streams: Dict[str, StreamState] = {}
        self._stream_order: List[str] = []

    def open_all(self) -> int:
        """
        Open all video sources from config.

        Returns:
            Number of successfully opened streams.
        """
        for i, src in enumerate(self.cfg.video_sources):
            stream_id = f"cam_{i:02d}"
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                print(f"  [VideoManager] ⚠ Cannot open: {src}")
                continue

            video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            skip = self.cfg.compute_frame_skip(video_fps)

            state = StreamState(stream_id, cap, skip)
            self.streams[stream_id] = state
            self._stream_order.append(stream_id)

            print(
                f"  [VideoManager] ✔ {stream_id}: {Path(src).name} "
                f"({state.width}x{state.height}, {video_fps:.0f}fps, "
                f"skip={skip}, ~{state.total_frames} frames)"
            )

        print(f"  [VideoManager] {len(self.streams)} streams opened")
        return len(self.streams)

    def has_active_streams(self) -> bool:
        """Check if any stream is still producing frames."""
        return any(not s.finished for s in self.streams.values())

    def read_round_robin(self) -> Tuple[List[np.ndarray], List[str]]:
        """
        Read one frame from each active stream (round-robin).
        Only returns frames that are due for processing (frame skip).

        Returns:
            (frames, stream_ids) — parallel lists of frames ready
            for batch inference.
        """
        ready_frames: List[np.ndarray] = []
        ready_ids: List[str] = []

        for sid in self._stream_order:
            state = self.streams[sid]
            if state.finished:
                continue

            ret, frame = state.cap.read()
            if not ret:
                state.finished = True
                continue

            state.frame_count += 1
            state.last_frame = frame

            # Only process every Nth frame
            if state.frame_count % state.frame_skip == 0:
                ready_frames.append(frame)
                ready_ids.append(sid)

        return ready_frames, ready_ids

    def get_all_display_frames(self) -> Dict[str, Optional[np.ndarray]]:
        """Return the last frame for each stream (for grid display)."""
        return {sid: s.last_frame for sid, s in self.streams.items()}

    def get_stream_state(self, sid: str) -> Optional[StreamState]:
        return self.streams.get(sid)

    def get_active_count(self) -> int:
        return sum(1 for s in self.streams.values() if not s.finished)

    def get_video_time(self, sid: str) -> float:
        """Get current video time in seconds for a stream."""
        state = self.streams.get(sid)
        if not state:
            return 0.0
        return state.frame_count / state.fps

    def close_all(self):
        """Release all video captures."""
        for state in self.streams.values():
            state.cap.release()
        print(f"  [VideoManager] All {len(self.streams)} streams released.")
