"""
╔══════════════════════════════════════════════════════════════╗
║  Multi-Stream Queue Detection — Main Entry Point            ║
║  POC optimised for NVIDIA MX250 (2GB VRAM)                  ║
╚══════════════════════════════════════════════════════════════╝

Architecture:
    main.py             → CLI entry point
    config.py           → Centralised configuration
    video_manager.py    → Multi-video I/O + frame skipping
    inference_engine.py → Single YOLO model, batch inference
    queue_detector.py   → DBSCAN + linear regression
    scheduler.py        → Round-robin orchestration

Usage:
    python main.py                          # run with multistream.yaml
    python main.py --config my_config.yaml  # custom config
    python main.py --save                   # save mode instead of display

Performance on MX250 / i5-8th / 8GB RAM:
    4 streams @ 480px → ~8 fps total (2 fps per stream)
    15 streams @ 480px → ~2 fps total (~0.13 fps per stream)
    GPU VRAM usage: ~300 MB (out of 2048 MB)
"""

from __future__ import annotations

import argparse

from config import Config
from scheduler import Scheduler


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Stream Queue Detection POC",
    )
    parser.add_argument(
        "--config", "-c",
        default="config/multistream.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Save processed videos instead of displaying.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    cfg = Config.from_yaml(args.config)

    if args.save:
        cfg.output_mode = "save"

    # Banner
    print(f"\n{'═'*60}")
    print(f"  MULTI-STREAM QUEUE DETECTION POC")
    print(f"{'═'*60}")
    print(cfg.summary())
    print(f"{'═'*60}\n")

    # Run pipeline
    scheduler = Scheduler(cfg)
    scheduler.run()


if __name__ == "__main__":
    main()
