"""
╔══════════════════════════════════════════════════════════════╗
║  Airport Luggage Congestion Monitor — Main Entry Point      ║
╚══════════════════════════════════════════════════════════════╝

Architecture:
    main.py             → CLI entry point
    config.py           → Centralised configuration
    video_manager.py    → Multi-video I/O + frame skipping
    luggage_detector.py → Roboflow airport-luggage model + congestion
    scheduler.py        → Round-robin orchestration
    display_app.py      → Premium Tkinter display UI

Usage:
    python main.py                          # run with multistream.yaml
    python main.py --config my_config.yaml  # custom config
    python main.py --save                   # save mode instead of display
"""

from __future__ import annotations

import argparse

from config import Config
from scheduler import Scheduler


def parse_args():
    parser = argparse.ArgumentParser(
        description="Airport Luggage Congestion Monitor",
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
    print(f"  AIRPORT LUGGAGE CONGESTION MONITOR")
    print(f"{'═'*60}")
    print(cfg.summary())
    print(f"{'═'*60}\n")

    # Run pipeline
    scheduler = Scheduler(cfg)
    scheduler.run()


if __name__ == "__main__":
    main()
