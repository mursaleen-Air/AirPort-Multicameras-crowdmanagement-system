"""
╔══════════════════════════════════════════════════════════════╗
║  Round-Robin Scheduler                                      ║
║  Coordinates batch inference + full analytics across streams║
╚══════════════════════════════════════════════════════════════╝

Pipeline per cycle:
    1. VideoManager reads frames (round-robin)
    2. Collect frames due for processing
    3. InferenceEngine runs batch detection
    4. QueueDetector finds queue formations
    5. PerStreamAnalytics runs full analytics (density, congestion,
       flow, wait times) per stream
    6. Draw comprehensive overlays + build grid
    7. Generate JSON reports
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
from inference_engine import InferenceEngine
from queue_detector import QueueDetector, QueueInfo
from video_manager import VideoManager
from analytics_engine import (
    PerStreamAnalytics, StreamAnalyticsResult,
)
from display_app import CrowdAnalyticsApp


class Scheduler:
    """Orchestrates the multi-stream pipeline with full analytics."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.engine = InferenceEngine(cfg)
        self.video_manager = VideoManager(cfg)

        # Per-stream analytics (initialised after streams open)
        self._analytics: Dict[str, PerStreamAnalytics] = {}

        # Tkinter display app
        self._app: Optional[CrowdAnalyticsApp] = None

        # JSON output
        self.json_dir = Path(cfg.output_dir) / "json"
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self._last_json_time: float = -cfg.json_interval_seconds
        self._json_count = 0

        # Stats
        self.total_batches = 0
        self.total_detections = 0

    def run(self):
        """Main scheduling loop."""
        opened = self.video_manager.open_all()
        if opened == 0:
            print("[Scheduler] No streams opened. Exiting.")
            return

        # Init per-stream analytics + per-stream queue detectors
        self._queue_detectors: Dict[str, QueueDetector] = {}
        for sid, state in self.video_manager.streams.items():
            self._queue_detectors[sid] = QueueDetector(self.cfg)
            self._analytics[sid] = PerStreamAnalytics(
                cfg=self.cfg,
                stream_id=sid,
                frame_w=state.width,
                frame_h=state.height,
                fps=state.fps,
            )

        print(f"\n{'═'*60}")
        print(f"  AIRPORT CROWD ANALYTICS — MULTI-STREAM")
        print(f"  Streams: {opened}")
        print(f"{'═'*60}\n")

        # Launch Tkinter display (4 cameras per page)
        if self.cfg.output_mode == "display":
            self._app = CrowdAnalyticsApp(total_streams=opened)

        start_wall = time.time()
        cycle = 0

        try:
            while self.video_manager.has_active_streams():
                cycle += 1

                # Check if user stopped via GUI
                if self._app and not self._app.is_running:
                    print("\n  [Scheduler] User stopped via GUI.")
                    break

                # 1. Read frames (round-robin)
                ready_frames, ready_ids = self.video_manager.read_round_robin()

                # 2. Batch inference
                detections_map: Dict[str, List[Dict]] = {}
                if ready_frames:
                    detections_map = self.engine.detect_batch(ready_frames, ready_ids)
                    self.total_batches += 1

                # 3. Queue detection + full analytics per stream
                for sid in ready_ids:
                    dets = detections_map.get(sid, [])
                    self.total_detections += len(dets)

                    # Queue detection (per-stream tracker + DBSCAN + temporal)
                    qd = self._queue_detectors.get(sid)
                    queues = qd.detect(dets) if qd else []

                    # Full analytics
                    state = self.video_manager.get_stream_state(sid)
                    if state:
                        video_time = self.video_manager.get_video_time(sid)
                        result = self._analytics[sid].update(
                            detections=dets,
                            queues=queues,
                            frame_idx=state.frame_count,
                            video_time=video_time,
                        )
                        state.last_queues = queues
                        state.last_detections = dets

                # 4. Build annotated frames + send to Tkinter app
                self._update_display()

                # 5. JSON reports
                wall_elapsed = time.time() - start_wall
                if wall_elapsed - self._last_json_time >= self.cfg.json_interval_seconds:
                    self._write_json_report(wall_elapsed)
                    self._last_json_time = wall_elapsed

                # 6. Progress log
                if cycle % 50 == 0:
                    active = self.video_manager.get_active_count()
                    fps_actual = cycle / max(time.time() - start_wall, 0.1)
                    status = (
                        f"Cycle {cycle} | Active: {active}/{opened} | "
                        f"{fps_actual:.1f} c/s | Det: {self.total_detections}"
                    )
                    print(f"  {status}")
                    if self._app:
                        self._app.set_status(status)

        except KeyboardInterrupt:
            print("\n  [Scheduler] Ctrl+C — shutting down.")
        finally:
            self._cleanup(start_wall, cycle)

    # ═════════════════════════════════════════════════════════
    #  DISPLAY UPDATE (sends annotated frames to Tkinter app)
    # ═════════════════════════════════════════════════════════

    def _update_display(self):
        """Annotate each stream's frame and send to Tkinter app."""
        for sid in self.video_manager._stream_order:
            state = self.video_manager.get_stream_state(sid)
            if state is None or state.last_frame is None:
                continue

            frame = state.last_frame.copy()
            analytics = self._analytics.get(sid)
            result = analytics.get_last_result() if analytics else None

            # Draw bounding boxes on all detected people
            dets = getattr(state, 'last_detections', [])
            for det in dets:
                x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cx, cy = int(det["centroid"][0]), int(det["centroid"][1])
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # Draw queue regions (DBSCAN auto-detected, temporally stable)
            qd = self._queue_detectors.get(sid)
            if state.last_queues and qd:
                frame = qd.draw(
                    frame, state.last_queues,
                    scale_x=1.0, scale_y=1.0,
                )

            # Draw HUD
            self._draw_hud(frame, sid, state, result)

            # Send to Tkinter app
            if self._app:
                self._app.update_frame(sid, frame)

        # Refresh the visible page and process Tkinter events
        if self._app:
            self._app.refresh_display()
            self._app.tick()


    def _draw_hud(self, frame: np.ndarray, sid: str, state, result):
        """Draw clean HUD — people count, queue status, density, alerts."""
        h, w = frame.shape[:2]

        # ── TOP BANNER ───────────────────────────────────────
        cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
        video_time = self.video_manager.get_video_time(sid)
        n_people = len(getattr(state, 'last_detections', []))

        cv2.putText(frame, f"{sid} | t={video_time:.1f}s | People: {n_people}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                    (0, 200, 255), 2, cv2.LINE_AA)

        # Status dot (green=ok, yellow=queues, red=congested)
        if result and result.alerts:
            dot_color = (0, 0, 255)
        elif result and result.queues:
            dot_color = (0, 255, 255)
        else:
            dot_color = (0, 255, 0)
        cv2.circle(frame, (w - 30, 25), 14, dot_color, -1)

        # ── BOTTOM PANEL ─────────────────────────────────────
        panel_h = 80
        cv2.rectangle(frame, (0, h - panel_h), (w, h), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, h - panel_h), (w, h), (50, 50, 50), 1)

        y = h - panel_h + 25

        # Queue status line — show new metrics
        if result and result.queues:
            n_q = len(result.queues)
            total_ppl = sum(q.person_count for q in result.queues)
            best_q = max(result.queues, key=lambda q: q.stability_frames)
            q_color = (0, 255, 255) if total_ppl <= 10 else (0, 0, 255)
            avg_wait = max(q.est_wait_min for q in result.queues)
            total_len = sum(q.queue_length_m for q in result.queues)
            cv2.putText(frame,
                        f"QUEUE: {n_q} | "
                        f"{total_ppl} people | "
                        f"~{total_len}m | "
                        f"Wait: ~{avg_wait} min | "
                        f"Stable: {best_q.stability_frames}f",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        q_color, 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "No Queue Detected",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 200, 0), 2, cv2.LINE_AA)

        y += 28

        # Density + alerts line
        if result and result.alerts:
            cv2.putText(frame, f"ALERT: {result.alerts[0][:55]}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 255), 2, cv2.LINE_AA)
        elif result:
            density_text = f"Density: {result.total_people} people | "
            if result.total_people > 15:
                density_text += "HIGH"
                color = (0, 140, 255)
            elif result.total_people > 8:
                density_text += "MEDIUM"
                color = (0, 220, 220)
            else:
                density_text += "LOW"
                color = (0, 200, 0)
            cv2.putText(frame, density_text,
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        color, 1, cv2.LINE_AA)


    # ═════════════════════════════════════════════════════════
    #  JSON REPORTS (comprehensive)
    # ═════════════════════════════════════════════════════════

    def _write_json_report(self, wall_elapsed: float):
        """Write comprehensive JSON report for all streams."""
        self._json_count += 1

        streams_data = {}
        for sid, state in self.video_manager.streams.items():
            analytics = self._analytics.get(sid)
            result = analytics.get_last_result() if analytics else None

            zones_data = {}
            if result:
                for zname, zm in result.zone_metrics.items():
                    zones_data[zname] = {
                        "person_count": zm.person_count,
                        "density_per_sqm": zm.density_per_sqm,
                        "density_level": zm.density_level.value,
                        "is_congested": zm.is_congested,
                        "queue_detected": zm.queue_detected,
                        "queue_length": zm.queue_length,
                        "avg_wait_seconds": zm.avg_wait_seconds,
                        "queue_growth_trend": zm.queue_growth_trend,
                    }

            queues_data = []
            if result:
                for q in result.queues:
                    queues_data.append({
                        "queue_id": q.queue_id,
                        "person_count": q.person_count,
                        "queue_length_m": q.queue_length_m,
                        "est_wait_min": q.est_wait_min,
                        "pca_ratio": q.pca_ratio,
                        "aspect_ratio": q.aspect_ratio,
                        "avg_velocity": q.avg_velocity,
                        "stability_frames": q.stability_frames,
                    })

            flow_data = {}
            if result:
                fm = result.flow_metrics
                flow_data = {
                    "zone_transitions": fm.zone_transitions,
                    "bottleneck_zones": fm.bottleneck_zones,
                    "high_traffic_routes": fm.high_traffic_routes,
                    "underutilized_zones": fm.underutilized_zones,
                }

            streams_data[sid] = {
                "video_time_seconds": round(
                    self.video_manager.get_video_time(sid), 1
                ),
                "finished": state.finished,
                "total_people": result.total_people if result else 0,
                "zones": zones_data,
                "queues": queues_data,
                "flow": flow_data,
                "alerts": result.alerts if result else [],
            }

        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "wall_elapsed_seconds": round(wall_elapsed, 1),
            "active_streams": self.video_manager.get_active_count(),
            "total_batches": self.total_batches,
            "total_detections": self.total_detections,
            "streams": streams_data,
        }

        path = self.json_dir / f"report_{self._json_count:04d}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2)

    # ═════════════════════════════════════════════════════════
    #  CLEANUP
    # ═════════════════════════════════════════════════════════

    def _cleanup(self, start_wall: float, cycles: int):
        elapsed = time.time() - start_wall
        self.video_manager.close_all()

        # Destroy Tkinter app
        if self._app:
            self._app.destroy()
            self._app = None

        print(f"\n{'═'*60}")
        print(f"  PIPELINE COMPLETE")
        print(f"{'═'*60}")
        print(f"  Total cycles       : {cycles}")
        print(f"  Wall-clock time    : {elapsed:.1f}s")
        print(f"  Batch inferences   : {self.total_batches}")
        print(f"  Total detections   : {self.total_detections}")
        print(f"  JSON reports       : {self._json_count}")
        print(f"{'═'*60}")
        print("✅ Done.")
