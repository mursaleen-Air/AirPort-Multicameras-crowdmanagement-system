"""
╔══════════════════════════════════════════════════════════════╗
║  Configuration Module                                       ║
║  Centralised settings for multi-stream queue detection POC  ║
╚══════════════════════════════════════════════════════════════╝

All tunables in one place. Override via config/config.yaml or CLI.

GPU Memory Budget (MX250, 2 GB VRAM):
    YOLOv8n @ 480px  ≈ 180 MB
    Batch of 15 frames ≈  80 MB
    Overhead           ≈  40 MB
    Total             ≈ 300 MB  (safe within 2 GB)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "multistream.yaml"


@dataclass
class Config:
    """All system parameters — single source of truth."""

    # ── Video sources ────────────────────────────────────────
    video_folder: str = "input_videos"  # folder to scan for videos
    video_sources: List[str] = field(default_factory=list)

    # Supported video extensions
    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm"}

    # ── Model / Inference ────────────────────────────────────
    model_path: str = "yolov8n.pt"
    imgsz: int = 480
    confidence: float = 0.25
    device: str = "auto"                 # "auto", "cuda", "cpu"

    # ── Frame processing ─────────────────────────────────────
    target_fps: float = 2.0             # effective FPS per stream
    frame_skip: int = 15                # fallback if target_fps math fails

    # ── Queue detection (DBSCAN + Graph Connectivity) ────────
    min_cluster_size: int = 5           # min people to form a queue
    dbscan_eps: float = 150.0           # DBSCAN neighbourhood radius (px)
    queue_max_width: float = 5.0        # max perpendicular width (meters)
    queue_min_path_length: int = 3      # min nodes in longest path
    queue_max_velocity: float = 15.0    # max avg velocity (px/frame)
    queue_stability_frames: int = 2     # consecutive frames to confirm

    # ── Output ───────────────────────────────────────────────
    output_mode: str = "display"        # "display" or "save"
    output_dir: str = "output/processed"
    grid_width: int = 1280              # display grid width
    grid_height: int = 720              # display grid height
    json_interval_seconds: float = 5.0

    # ── Resolved at runtime ──────────────────────────────────
    resolved_device: str = "cpu"

    def __post_init__(self):
        self._resolve_device()
        self._discover_videos()

    def _resolve_device(self):
        if self.device == "auto":
            self.resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.resolved_device = self.device

    def _discover_videos(self):
        """Auto-discover video files from video_folder if no sources given."""
        if self.video_sources:
            return  # explicit list takes priority (e.g. RTSP URLs)

        folder = Path(self.video_folder)
        if not folder.exists():
            folder.mkdir(parents=True, exist_ok=True)
            print(f"  [Config] Created video folder: {folder.resolve()}")
            return

        found = sorted(
            str(f) for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in self.VIDEO_EXTENSIONS
        )
        self.video_sources = found
        if found:
            print(f"  [Config] Found {len(found)} video(s) in '{folder}/'")
        else:
            print(f"  [Config] No videos found in '{folder}/' — add .mp4/.avi/.mkv/.mov files")

    @classmethod
    def from_yaml(cls, path: Optional[str | Path] = None) -> "Config":
        """Load config from YAML, falling back to defaults."""
        cfg_path = Path(path) if path else CONFIG_PATH
        if not cfg_path.exists():
            return cls()

        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        return cls(
            video_folder=raw.get("video_folder", "input_videos"),
            video_sources=raw.get("video_sources", []),
            model_path=raw.get("model_path", "yolov8n.pt"),
            imgsz=raw.get("imgsz", 480),
            confidence=raw.get("confidence", 0.25),
            device=raw.get("device", "auto"),
            target_fps=raw.get("target_fps", 2.0),
            frame_skip=raw.get("frame_skip", 15),
            min_cluster_size=raw.get("min_cluster_size", 5),
            dbscan_eps=raw.get("dbscan_eps", 150.0),
            queue_max_width=raw.get("queue_max_width", 5.0),
            queue_min_path_length=raw.get("queue_min_path_length", 3),
            queue_max_velocity=raw.get("queue_max_velocity", 15.0),
            queue_stability_frames=raw.get("queue_stability_frames", 2),
            output_mode=raw.get("output_mode", "display"),
            output_dir=raw.get("output_dir", "output/processed"),
            grid_width=raw.get("grid_width", 1280),
            grid_height=raw.get("grid_height", 720),
            json_interval_seconds=raw.get("json_interval_seconds", 5.0),
        )

    def compute_frame_skip(self, video_fps: float) -> int:
        """Compute how many frames to skip to achieve target_fps."""
        if video_fps <= 0 or self.target_fps <= 0:
            return self.frame_skip
        skip = max(1, int(round(video_fps / self.target_fps)))
        return skip

    def summary(self) -> str:
        return (
            f"  Model       : {self.model_path} @ {self.imgsz}px\n"
            f"  Device      : {self.resolved_device}\n"
            f"  Target FPS  : {self.target_fps} per stream\n"
            f"  Confidence  : {self.confidence}\n"
            f"  DBSCAN eps  : {self.dbscan_eps}, min_cluster: {self.min_cluster_size}\n"
            f"  Max width   : {self.queue_max_width}m, min_path: {self.queue_min_path_length}\n"
            f"  Max velocity: {self.queue_max_velocity}, stability: {self.queue_stability_frames}f\n"
            f"  Output      : {self.output_mode}\n"
            f"  Videos      : {len(self.video_sources)}"
        )
