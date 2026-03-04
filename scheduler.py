"""
╔══════════════════════════════════════════════════════════════╗
║  Luggage Detection Scheduler                                ║
║  Coordinates luggage detection + congestion analytics       ║
╚══════════════════════════════════════════════════════════════╝

Pipeline per cycle:
    1. VideoManager reads frames (round-robin)
    2. LuggageDetector runs inference on each frame
    3. Congestion scoring + density classification
    4. Draw annotated overlays + send to display app
    5. Generate JSON reports with congestion data
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from config import Config
from video_manager import VideoManager
from luggage_detector import LuggageDetector, LuggageCongestion
from display_app import LuggageAnalyticsApp


# ── Colour constants for HUD overlay ────────────────────────
COL_GREEN   = (0, 200, 0)
COL_YELLOW  = (0, 220, 220)
COL_ORANGE  = (0, 140, 255)
COL_RED     = (0, 0, 255)
COL_WHITE   = (240, 240, 240)
COL_ACCENT  = (170, 212, 0)    # teal-ish in BGR
COL_MUTED   = (120, 120, 160)

DENSITY_COLORS = {
    "LOW":      COL_GREEN,
    "MEDIUM":   COL_YELLOW,
    "HIGH":     COL_ORANGE,
    "CRITICAL": COL_RED,
}


class Scheduler:
    """Orchestrates the luggage detection + congestion analytics pipeline."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.video_manager = VideoManager(cfg)

        # Luggage detection — runs on RAW frames, never on UI frames
        self._luggage_detector = LuggageDetector(
            confidence=cfg.luggage_confidence,
            overlap=cfg.luggage_overlap,
            use_api=cfg.luggage_use_api,
            detect_every_n=cfg.detect_every_n,
            debug=True,
            model_path=cfg.model_path,
            imgsz=cfg.imgsz,
            device=cfg.device,
        )
        self._luggage_results: Dict[str, LuggageCongestion] = {}

        # Display app
        self._app: Optional[LuggageAnalyticsApp] = None

        # JSON output
        self.json_dir = Path(cfg.output_dir) / "json"
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self._last_json_time: float = -cfg.json_interval_seconds
        self._json_count = 0

        # Stats
        self.total_cycles = 0
        self.total_luggage_detections = 0
        self.active_alerts = 0

    def run(self):
        """Main scheduling loop."""
        opened = self.video_manager.open_all()
        if opened == 0:
            print("[Scheduler] No streams opened. Exiting.")
            return

        print(f"\n{'═'*60}")
        print(f"  AIRPORT LUGGAGE CONGESTION MONITOR")
        print(f"  Streams: {opened}")
        print(f"{'═'*60}\n")

        # Launch display
        if self.cfg.output_mode == "display":
            self._app = LuggageAnalyticsApp(total_streams=opened)

        start_wall = time.time()

        try:
            while self.video_manager.has_active_streams():
                self.total_cycles += 1

                # Check if user stopped via GUI
                if self._app and not self._app.is_running:
                    print("\n  [Scheduler] User stopped via GUI.")
                    break

                # 1. Read frames (round-robin)
                ready_frames, ready_ids = self.video_manager.read_round_robin()

                # 2. Luggage detection + congestion on each frame
                self.active_alerts = 0
                for sid in ready_ids:
                    state = self.video_manager.get_stream_state(sid)
                    if state is None or state.last_frame is None:
                        continue

                    lug = self._luggage_detector.detect(
                        state.last_frame, stream_id=sid
                    )
                    self._luggage_results[sid] = lug
                    self.total_luggage_detections += lug.total_items

                    if lug.density_level in ("HIGH", "CRITICAL"):
                        self.active_alerts += 1

                # 3. Build annotated frames + send to display
                self._update_display()

                # 4. JSON reports
                wall_elapsed = time.time() - start_wall
                if wall_elapsed - self._last_json_time >= self.cfg.json_interval_seconds:
                    self._write_json_report(wall_elapsed)
                    self._last_json_time = wall_elapsed

                # 5. Progress log
                if self.total_cycles % 50 == 0:
                    active = self.video_manager.get_active_count()
                    fps_actual = self.total_cycles / max(time.time() - start_wall, 0.1)
                    status = (
                        f"Cycle {self.total_cycles} | Active: {active}/{opened} | "
                        f"{fps_actual:.1f} c/s | Luggage: {self.total_luggage_detections}"
                    )
                    print(f"  {status}")
                    if self._app:
                        self._app.set_status(status)

        except KeyboardInterrupt:
            print("\n  [Scheduler] Ctrl+C — shutting down.")
        finally:
            self._cleanup(start_wall)

    # ═════════════════════════════════════════════════════════
    #  DISPLAY UPDATE
    # ═════════════════════════════════════════════════════════

    def _update_display(self):
        """Annotate each stream's frame and send to display app."""
        for sid in self.video_manager._stream_order:
            state = self.video_manager.get_stream_state(sid)
            if state is None or state.last_frame is None:
                continue

            # Detection runs on RAW frame — bboxes in original coords
            display_frame = state.last_frame.copy()
            lug = self._luggage_results.get(sid)

            # Draw luggage bounding boxes on the display copy
            if lug:
                display_frame = self._luggage_detector.draw(display_frame, lug)

            # Draw HUD overlay on display copy
            self._draw_hud(display_frame, sid, lug)

            # Send to display app
            if self._app:
                self._app.update_frame(sid, display_frame)

                # Send stats for sidebar
                if lug:
                    self._app.update_luggage_stats(sid, {
                        "total_items": lug.total_items,
                        "density_level": lug.density_level,
                        "congestion_score": lug.congestion_score,
                        "cluster_count": lug.cluster_count,
                    })

        # Update global stats + refresh
        if self._app:
            self._app.update_global_stats(
                total_luggage=self.total_luggage_detections,
                cycles=self.total_cycles,
                alerts=self.active_alerts,
            )
            self._app.refresh_display()
            self._app.tick()

    # ═════════════════════════════════════════════════════════
    #  HUD DRAWING
    # ═════════════════════════════════════════════════════════

    def _draw_hud(self, frame: np.ndarray, sid: str, lug: Optional[LuggageCongestion]):
        """Draw a clean, modern HUD overlay — all sizes normalised to frame height."""
        h, w = frame.shape[:2]

        # Scale factor: everything designed for 480px, scales to actual resolution
        s = h / 480.0

        # Precompute scaled values
        font_main  = 0.55 * s      # main text (camera label, luggage count)
        font_small = 0.45 * s      # secondary text (clusters, congestion %)
        font_badge = 0.40 * s      # badge text (density label)
        thick_main = max(1, round(1.5 * s))
        thick_thin = max(1, round(1 * s))
        pad        = max(4, round(10 * s))    # general padding from edges
        line_gap   = max(12, round(24 * s))   # vertical gap between text lines

        banner_h   = max(20, round(40 * s))
        panel_h    = max(40, round(75 * s))
        dot_r      = max(4, round(10 * s))
        bar_h      = max(2, round(4 * s))
        accent_th  = max(1, round(1.5 * s))

        # ── TOP BANNER ───────────────────────────────────────
        overlay = frame[:banner_h, :].copy()
        cv2.rectangle(frame, (0, 0), (w, banner_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.15, frame[:banner_h, :], 0.85, 0, frame[:banner_h, :])

        # Accent line
        cv2.line(frame, (0, banner_h), (w, banner_h), COL_ACCENT, accent_th)

        # Camera label
        video_time = self.video_manager.get_video_time(sid)
        cam_text = f"{sid.upper()}  |  t={video_time:.1f}s"
        text_y = banner_h - max(4, round(8 * s))
        cv2.putText(frame, cam_text,
                    (pad, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_main,
                    COL_WHITE, thick_main, cv2.LINE_AA)

        # Status dot
        if lug:
            dot_color = DENSITY_COLORS.get(lug.density_level, COL_GREEN)
        else:
            dot_color = COL_MUTED
        dot_x = w - pad - dot_r
        dot_y = banner_h // 2
        cv2.circle(frame, (dot_x, dot_y), dot_r, dot_color, -1)
        cv2.circle(frame, (dot_x, dot_y), dot_r, (40, 40, 60), max(1, round(s)))

        # ── BOTTOM PANEL ─────────────────────────────────────
        panel_top = h - panel_h
        overlay_bot = frame[panel_top:, :].copy()
        cv2.rectangle(frame, (0, panel_top), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay_bot, 0.1, frame[panel_top:, :], 0.9, 0, frame[panel_top:, :])
        cv2.line(frame, (0, panel_top), (w, panel_top), (40, 50, 70), max(1, round(s)))

        y = panel_top + line_gap

        if lug and lug.total_items > 0:
            density_color = DENSITY_COLORS.get(lug.density_level, COL_GREEN)

            # "LUGGAGE: N"
            cv2.putText(frame, f"LUGGAGE: {lug.total_items}",
                        (pad, y), cv2.FONT_HERSHEY_SIMPLEX, font_main,
                        COL_WHITE, thick_main, cv2.LINE_AA)

            # Density badge
            badge_text = lug.density_level
            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX,
                                           font_badge, thick_main)
            badge_x = pad + max(80, round(130 * s))
            badge_pad = max(2, round(4 * s))
            cv2.rectangle(frame,
                          (badge_x, y - th - badge_pad),
                          (badge_x + tw + badge_pad * 3, y + badge_pad),
                          density_color, -1)
            cv2.putText(frame, badge_text,
                        (badge_x + badge_pad, y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_badge,
                        (0, 0, 0), thick_main, cv2.LINE_AA)

            # Congestion score
            score_x = badge_x + tw + badge_pad * 3 + pad
            cv2.putText(frame, f"Congestion: {lug.congestion_score:.0%}",
                        (score_x, y), cv2.FONT_HERSHEY_SIMPLEX, font_small,
                        density_color, thick_thin, cv2.LINE_AA)

            # Second line
            y += line_gap
            cv2.putText(frame, f"Clusters: {lug.cluster_count}",
                        (pad, y), cv2.FONT_HERSHEY_SIMPLEX, font_small,
                        COL_MUTED, thick_thin, cv2.LINE_AA)

            if lug.density_level in ("HIGH", "CRITICAL"):
                alert_text = "CONGESTION ALERT" if lug.density_level == "CRITICAL" else "HIGH DENSITY"
                alert_x = pad + max(80, round(130 * s))
                cv2.putText(frame, alert_text,
                            (alert_x, y), cv2.FONT_HERSHEY_SIMPLEX, font_small,
                            COL_RED, thick_main, cv2.LINE_AA)
        else:
            cv2.putText(frame, "No luggage detected",
                        (pad, y), cv2.FONT_HERSHEY_SIMPLEX, font_main,
                        COL_MUTED, thick_thin, cv2.LINE_AA)

        # ── Congestion progress bar (bottom edge) ────────────
        if lug:
            bar_y = h - bar_h
            bar_w = int(w * min(lug.congestion_score, 1.0))
            bar_color = DENSITY_COLORS.get(lug.density_level, COL_GREEN)
            cv2.rectangle(frame, (0, bar_y), (w, h), (20, 20, 30), -1)
            if bar_w > 0:
                cv2.rectangle(frame, (0, bar_y), (bar_w, h), bar_color, -1)

    # ═════════════════════════════════════════════════════════
    #  JSON REPORTS
    # ═════════════════════════════════════════════════════════

    def _write_json_report(self, wall_elapsed: float):
        """Write JSON report with luggage congestion data per camera."""
        self._json_count += 1
        ts = datetime.now(timezone.utc).isoformat()

        checkpoints = []
        for sid, state in self.video_manager.streams.items():
            lug = self._luggage_results.get(sid)

            luggage_data = lug.to_dict() if lug else {
                "total_luggage": 0,
                "density_level": "LOW",
                "congestion_score": 0,
                "cluster_count": 0,
                "items": [],
            }

            cam_num = sid.replace("cam_", "")
            checkpoint = {
                "timestamp": ts,
                "checkpoint_id": f"AIRPORT-CAM-{cam_num}",
                "video_time": round(self.video_manager.get_video_time(sid), 1),
                "luggage": luggage_data,
                "alert": luggage_data["density_level"] in ("HIGH", "CRITICAL"),
            }
            checkpoints.append(checkpoint)

        path = self.json_dir / f"report_{self._json_count:04d}.json"
        with open(path, "w") as f:
            json.dump(checkpoints, f, indent=2)

    # ═════════════════════════════════════════════════════════
    #  CLEANUP
    # ═════════════════════════════════════════════════════════

    def _cleanup(self, start_wall: float):
        elapsed = time.time() - start_wall
        self.video_manager.close_all()

        if self._app:
            self._app.destroy()
            self._app = None

        print(f"\n{'═'*60}")
        print(f"  PIPELINE COMPLETE")
        print(f"{'═'*60}")
        print(f"  Total cycles         : {self.total_cycles}")
        print(f"  Wall-clock time      : {elapsed:.1f}s")
        print(f"  Luggage detections   : {self.total_luggage_detections}")
        print(f"  JSON reports         : {self._json_count}")
        print(f"{'═'*60}")
        print("✅ Done.")
