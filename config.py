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
    dbscan_eps: float = 80.0            # DBSCAN neighbourhood radius (px)
    queue_max_width: float = 3.5        # max perpendicular width (meters)
    queue_min_path_length: int = 4      # min nodes in longest path
    queue_max_velocity: float = 15.0    # max avg velocity (px/frame)
    queue_stability_frames: int = 5     # consecutive frames to confirm

    # ── Luggage Detection (YOLOv8 COCO luggage classes) ────────
    luggage_detection: bool = False      # enable luggage congestion detection
    luggage_confidence: float = 0.25     # min confidence for luggage model
    luggage_overlap: float = 0.45        # NMS overlap threshold
    luggage_use_api: bool = False        # False = YOLOv8 local, True = Roboflow API fallback
    detect_every_n: int = 1              # frame sampling: detect every Nth frame per camera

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
            try:
                import torch
                self.resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.resolved_device = "cpu"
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
            dbscan_eps=raw.get("dbscan_eps", 80.0),
            queue_max_width=raw.get("queue_max_width", 3.5),
            queue_min_path_length=raw.get("queue_min_path_length", 4),
            queue_max_velocity=raw.get("queue_max_velocity", 15.0),
            queue_stability_frames=raw.get("queue_stability_frames", 5),
            luggage_detection=raw.get("luggage_detection", False),
            luggage_confidence=raw.get("luggage_confidence", 0.25),
            luggage_overlap=raw.get("luggage_overlap", 0.45),
            luggage_use_api=raw.get("luggage_use_api", False),
            detect_every_n=raw.get("detect_every_n", 1),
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
            f"  Device      : {self.resolved_device}\n"
            f"  Target FPS  : {self.target_fps} per stream\n"
            f"  Luggage eng : {'Roboflow API' if self.luggage_use_api else 'YOLOv8 Local'}\n"
            f"  Luggage conf: {self.luggage_confidence}\n"
            f"  Luggage NMS : {self.luggage_overlap}\n"
            f"  Output      : {self.output_mode}\n"
            f"  Videos      : {len(self.video_sources)}"
        )
