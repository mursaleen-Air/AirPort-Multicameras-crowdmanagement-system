"""
╔══════════════════════════════════════════════════════════════╗
║  Luggage Analytics Display — PySide6                        ║
║  Premium dark-themed UI with live stats sidebar             ║
╚══════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont, QColor, QPalette, QIcon
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QSizePolicy,
    QGraphicsDropShadowEffect,
)

CAMS_PER_PAGE = 4

# ── Stylesheet ──────────────────────────────────────────────
STYLESHEET = """
QMainWindow {
    background-color: #0b0e17;
}
QWidget#centralWidget {
    background-color: #0b0e17;
}

/* ── Header ─────────────────────────────────────────────── */
QFrame#header {
    background-color: #0d1020;
    border-bottom: 2px solid #00d4aa;
}
QLabel#headerTitle {
    color: #e8ecf4;
    font-family: 'Segoe UI';
    font-size: 18px;
    font-weight: bold;
    letter-spacing: 1px;
}
QLabel#headerSubtitle {
    color: #4a5578;
    font-family: 'Segoe UI';
    font-size: 11px;
}
QLabel#cameraBadge {
    background-color: #0a7a62;
    color: #e8ecf4;
    font-family: 'Segoe UI';
    font-size: 10px;
    font-weight: bold;
    padding: 4px 12px;
    border-radius: 10px;
}
QLabel#liveDot {
    color: #26de81;
    font-size: 18px;
}
QLabel#liveText {
    color: #26de81;
    font-family: 'Segoe UI';
    font-size: 10px;
    font-weight: bold;
    letter-spacing: 2px;
}

/* ── Camera Cards ───────────────────────────────────────── */
QFrame#cameraCard {
    background-color: #121829;
    border: 1px solid #1e2744;
    border-radius: 8px;
}
QLabel#cameraFeed {
    background-color: #05080f;
    border-radius: 6px;
}
QLabel#cameraOverlay {
    color: #00d4aa;
    font-family: 'Consolas';
    font-size: 10px;
    background-color: rgba(0, 0, 0, 180);
    padding: 3px 8px;
    border-radius: 4px;
}

/* ── Sidebar ────────────────────────────────────────────── */
QFrame#sidebar {
    background-color: #111625;
    border-left: 1px solid #1e2744;
    border-radius: 0px;
}
QLabel#sidebarTitle {
    color: #e8ecf4;
    font-family: 'Segoe UI';
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 1px;
}
QFrame#statCard {
    background-color: #151b2e;
    border: 1px solid #1e2744;
    border-radius: 8px;
    padding: 6px;
}
QLabel#statLabel {
    color: #4a5578;
    font-family: 'Segoe UI';
    font-size: 9px;
    font-weight: bold;
    letter-spacing: 1px;
}
QLabel#statValue {
    font-family: 'Consolas';
    font-size: 24px;
    font-weight: bold;
}
QFrame#separator {
    background-color: #1e2744;
    max-height: 1px;
    min-height: 1px;
}
QLabel#camBreakdownTitle {
    color: #4a5578;
    font-family: 'Segoe UI';
    font-size: 9px;
    font-weight: bold;
    letter-spacing: 1px;
}
QLabel#camStatName {
    color: #7b8db0;
    font-family: 'Consolas';
    font-size: 9px;
}
QLabel#camStatValue {
    font-family: 'Consolas';
    font-size: 9px;
}
QLabel#camStatDot {
    font-size: 10px;
}
QLabel#uptimeLabel {
    color: #4a5578;
    font-family: 'Consolas';
    font-size: 9px;
}

/* ── Bottom Bar ─────────────────────────────────────────── */
QFrame#bottomBar {
    background-color: #0d1020;
    border-top: 1px solid #0a7a62;
}
QPushButton#navBtn {
    background-color: #1e2744;
    color: #e8ecf4;
    font-family: 'Segoe UI';
    font-size: 12px;
    font-weight: bold;
    padding: 8px 20px;
    border-radius: 6px;
    border: 1px solid #2a3458;
}
QPushButton#navBtn:hover {
    background-color: #2a3458;
    border: 1px solid #3a4a6e;
}
QPushButton#navBtn:pressed {
    background-color: #151b2e;
}
QPushButton#navBtn:disabled {
    background-color: #111625;
    color: #333b55;
    border: 1px solid #1a2038;
}
QPushButton#stopBtn {
    background-color: #ff4757;
    color: #ffffff;
    font-family: 'Segoe UI';
    font-size: 12px;
    font-weight: bold;
    padding: 8px 20px;
    border-radius: 6px;
    border: none;
}
QPushButton#stopBtn:hover {
    background-color: #ff6b7a;
}
QPushButton#stopBtn:pressed {
    background-color: #cc3344;
}
QPushButton#stopBtn:disabled {
    background-color: #4a2030;
    color: #774455;
}
QLabel#pageLabel {
    color: #00d4aa;
    font-family: 'Segoe UI';
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 1px;
}
QLabel#statusLabel {
    color: #4a5578;
    font-family: 'Consolas';
    font-size: 9px;
}
"""

DENSITY_COLORS = {
    "LOW":      "#26de81",
    "MEDIUM":   "#ffd43b",
    "HIGH":     "#ffa502",
    "CRITICAL": "#ff4757",
}


class LuggageAnalyticsApp(QMainWindow):
    """
    Premium PySide6 camera viewer with live luggage stats sidebar.
    4 camera feeds per page + stats panel with real-time congestion metrics.
    """

    def __init__(self, total_streams: int):
        # Create QApplication if not already running
        self._qapp = QApplication.instance()
        if self._qapp is None:
            self._qapp = QApplication([])

        super().__init__()
        self.total_streams = total_streams
        self.total_pages = max(1, math.ceil(total_streams / CAMS_PER_PAGE))
        self.current_page = 0
        self.is_running = True
        self._start_time = time.time()

        self._frames: Dict[str, np.ndarray] = {}
        self._stream_ids = [f"cam_{i:02d}" for i in range(total_streams)]

        # Stats
        self._stats: Dict[str, dict] = {}
        self._global_stats = {"total_luggage": 0, "total_cycles": 0, "alerts": 0}

        self.setWindowTitle("✈ Airport Luggage Congestion Monitor")
        self.setMinimumSize(1200, 780)
        self.setStyleSheet(STYLESHEET)

        self._build_ui()
        self._center_window()
        self.show()

    # ═════════════════════════════════════════════════════════
    #  UI CONSTRUCTION
    # ═════════════════════════════════════════════════════════

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── HEADER ───────────────────────────────────────────
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(62)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        # Title area
        title_area = QVBoxLayout()
        title_area.setSpacing(0)
        title_label = QLabel("✈  AIRPORT LUGGAGE MONITOR")
        title_label.setObjectName("headerTitle")
        subtitle_label = QLabel("Real-time congestion detection & analytics")
        subtitle_label.setObjectName("headerSubtitle")
        title_area.addWidget(title_label)
        title_area.addWidget(subtitle_label)
        header_layout.addLayout(title_area)

        header_layout.addStretch()

        # Live indicator
        live_layout = QHBoxLayout()
        live_layout.setSpacing(4)
        live_dot = QLabel("●")
        live_dot.setObjectName("liveDot")
        live_text = QLabel("LIVE")
        live_text.setObjectName("liveText")
        live_layout.addWidget(live_dot)
        live_layout.addWidget(live_text)
        header_layout.addLayout(live_layout)

        # Camera badge
        camera_badge = QLabel(f"  {self.total_streams} CAMERAS  ")
        camera_badge.setObjectName("cameraBadge")
        camera_badge.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(camera_badge)

        main_layout.addWidget(header)

        # ── CONTENT AREA (grid + sidebar) ────────────────────
        content = QHBoxLayout()
        content.setContentsMargins(10, 8, 10, 8)
        content.setSpacing(8)

        # Camera grid
        grid_widget = QWidget()
        grid_layout = QGridLayout(grid_widget)
        grid_layout.setSpacing(8)

        self._camera_feeds: List[QLabel] = []
        self._camera_overlays: List[QLabel] = []

        for row in range(2):
            for col in range(2):
                card = QFrame()
                card.setObjectName("cameraCard")
                card_layout = QVBoxLayout(card)
                card_layout.setContentsMargins(4, 4, 4, 4)
                card_layout.setSpacing(0)

                feed = QLabel()
                feed.setObjectName("cameraFeed")
                feed.setAlignment(Qt.AlignCenter)
                feed.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
                feed.setMinimumSize(260, 180)
                card_layout.addWidget(feed)

                self._camera_feeds.append(feed)

                # Overlay label (positioned absolutely later)
                overlay = QLabel(feed)
                overlay.setObjectName("cameraOverlay")
                overlay.move(8, 8)
                overlay.setText("")
                self._camera_overlays.append(overlay)

                # Subtle glow effect on card
                shadow = QGraphicsDropShadowEffect()
                shadow.setBlurRadius(20)
                shadow.setOffset(0, 2)
                shadow.setColor(QColor(0, 212, 170, 30))
                card.setGraphicsEffect(shadow)

                grid_layout.addWidget(card, row, col)

        content.addWidget(grid_widget, stretch=3)

        # ── SIDEBAR ──────────────────────────────────────────
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(260)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(16, 16, 16, 12)
        sidebar_layout.setSpacing(6)

        # Title
        sidebar_title = QLabel("📊  LIVE STATISTICS")
        sidebar_title.setObjectName("sidebarTitle")
        sidebar_layout.addWidget(sidebar_title)

        sep1 = QFrame()
        sep1.setObjectName("separator")
        sidebar_layout.addWidget(sep1)

        # Stat cards
        self._stat_total = self._make_stat_card(sidebar_layout, "TOTAL LUGGAGE", "0", DENSITY_COLORS["LOW"])
        self._stat_density = self._make_stat_card(sidebar_layout, "WORST DENSITY", "LOW", DENSITY_COLORS["LOW"])
        self._stat_alerts = self._make_stat_card(sidebar_layout, "ACTIVE ALERTS", "0", DENSITY_COLORS["CRITICAL"])
        self._stat_cycles = self._make_stat_card(sidebar_layout, "SCAN CYCLES", "0", "#7b8db0")

        sep2 = QFrame()
        sep2.setObjectName("separator")
        sidebar_layout.addWidget(sep2)

        # Camera breakdown
        breakdown_title = QLabel("CAMERA BREAKDOWN")
        breakdown_title.setObjectName("camBreakdownTitle")
        sidebar_layout.addWidget(breakdown_title)

        self._cam_rows: Dict[str, tuple] = {}
        cam_breakdown_widget = QWidget()
        self._cam_breakdown_layout = QVBoxLayout(cam_breakdown_widget)
        self._cam_breakdown_layout.setContentsMargins(0, 4, 0, 0)
        self._cam_breakdown_layout.setSpacing(3)
        sidebar_layout.addWidget(cam_breakdown_widget)

        sidebar_layout.addStretch()

        # Uptime
        self._uptime_label = QLabel("⏱ Uptime: 0s")
        self._uptime_label.setObjectName("uptimeLabel")
        sidebar_layout.addWidget(self._uptime_label)

        content.addWidget(sidebar)

        content_widget = QWidget()
        content_widget.setLayout(content)
        main_layout.addWidget(content_widget, stretch=1)

        # ── BOTTOM BAR ───────────────────────────────────────
        bottom = QFrame()
        bottom.setObjectName("bottomBar")
        bottom.setFixedHeight(54)
        bottom_layout = QHBoxLayout(bottom)
        bottom_layout.setContentsMargins(16, 0, 16, 0)

        self.prev_btn = QPushButton("◀  PREV")
        self.prev_btn.setObjectName("navBtn")
        self.prev_btn.setCursor(Qt.PointingHandCursor)
        self.prev_btn.clicked.connect(self._prev_page)
        bottom_layout.addWidget(self.prev_btn)

        self.stop_btn = QPushButton("⏹  STOP")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setCursor(Qt.PointingHandCursor)
        self.stop_btn.clicked.connect(self._on_stop)
        bottom_layout.addWidget(self.stop_btn)

        bottom_layout.addStretch()

        self.page_label = QLabel(self._page_text())
        self.page_label.setObjectName("pageLabel")
        self.page_label.setAlignment(Qt.AlignCenter)
        bottom_layout.addWidget(self.page_label)

        bottom_layout.addStretch()

        self.status_label = QLabel("Initializing...")
        self.status_label.setObjectName("statusLabel")
        bottom_layout.addWidget(self.status_label)

        self.next_btn = QPushButton("NEXT  ▶")
        self.next_btn.setObjectName("navBtn")
        self.next_btn.setCursor(Qt.PointingHandCursor)
        self.next_btn.clicked.connect(self._next_page)
        bottom_layout.addWidget(self.next_btn)

        main_layout.addWidget(bottom)

        self._update_nav()

    # ── Helpers ──────────────────────────────────────────────

    def _make_stat_card(self, parent_layout, title: str, value: str, color: str):
        """Build a stat card and return the value QLabel."""
        card = QFrame()
        card.setObjectName("statCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 8, 12, 8)
        card_layout.setSpacing(2)

        lbl = QLabel(title)
        lbl.setObjectName("statLabel")
        card_layout.addWidget(lbl)

        val = QLabel(value)
        val.setObjectName("statValue")
        val.setStyleSheet(f"color: {color};")
        card_layout.addWidget(val)

        parent_layout.addWidget(card)
        return val

    def _center_window(self):
        screen = self._qapp.primaryScreen().geometry()
        x = (screen.width() - self.width()) // 2
        y = (screen.height() - self.height()) // 2
        self.move(max(0, x), max(0, y))

    def _numpy_to_qpixmap(self, frame: np.ndarray, w: int, h: int) -> QPixmap:
        """Convert BGR numpy array to QPixmap, resized to fit."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (w, h))
        height, width, ch = resized.shape
        bytes_per_line = ch * width
        qimg = QImage(resized.data, width, height, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg)

    # ═════════════════════════════════════════════════════════
    #  PUBLIC API — called by Scheduler
    # ═════════════════════════════════════════════════════════

    def update_frame(self, stream_id: str, frame: np.ndarray):
        self._frames[stream_id] = frame

    def update_luggage_stats(self, stream_id: str, stats: dict):
        self._stats[stream_id] = stats

    def update_global_stats(self, total_luggage: int, cycles: int, alerts: int):
        self._global_stats["total_luggage"] = total_luggage
        self._global_stats["total_cycles"] = cycles
        self._global_stats["alerts"] = alerts

    def refresh_display(self):
        if not self.is_running:
            return

        start = self.current_page * CAMS_PER_PAGE
        for i in range(CAMS_PER_PAGE):
            idx = start + i
            feed_lbl = self._camera_feeds[i]
            overlay_lbl = self._camera_overlays[i]

            w = max(feed_lbl.width(), 260)
            h = max(feed_lbl.height(), 180)

            if idx < self.total_streams:
                sid = self._stream_ids[idx]
                frame = self._frames.get(sid)

                if frame is not None:
                    pixmap = self._numpy_to_qpixmap(frame, w, h)
                    feed_lbl.setPixmap(pixmap)

                    # Update overlay
                    stats = self._stats.get(sid, {})
                    density = stats.get("density_level", "—")
                    items = stats.get("total_items", 0)
                    color = DENSITY_COLORS.get(density, "#4a5578")
                    overlay_lbl.setText(f"  {sid.upper()}  │  {items} items  │  {density}  ")
                    overlay_lbl.setStyleSheet(
                        f"color: {color}; background-color: rgba(0,0,0,180);"
                        f"padding: 3px 8px; border-radius: 4px; font-family: Consolas; font-size: 10px;"
                    )
                    overlay_lbl.adjustSize()
                else:
                    feed_lbl.setText(f"{sid.upper()}\nWaiting for feed...")
                    feed_lbl.setStyleSheet("color: #4a5578; font-size: 12px; background-color: #05080f;")
                    overlay_lbl.setText("")
            else:
                feed_lbl.setText("")
                feed_lbl.setStyleSheet("background-color: #05080f;")
                overlay_lbl.setText("")

        # Refresh sidebar
        self._refresh_sidebar()

    def _refresh_sidebar(self):
        total = self._global_stats["total_luggage"]
        cycles = self._global_stats["total_cycles"]
        alerts = self._global_stats["alerts"]

        self._stat_total.setText(str(total))
        self._stat_cycles.setText(str(cycles))
        self._stat_alerts.setText(str(alerts))
        alert_color = DENSITY_COLORS["CRITICAL"] if alerts > 0 else "#4a5578"
        self._stat_alerts.setStyleSheet(f"color: {alert_color}; font-family: Consolas; font-size: 24px; font-weight: bold;")

        # Worst density
        levels = [s.get("density_level", "LOW") for s in self._stats.values()]
        if levels:
            priority = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
            worst = max(levels, key=lambda l: priority.get(l, 0))
            color = DENSITY_COLORS.get(worst, "#7b8db0")
            self._stat_density.setText(worst)
            self._stat_density.setStyleSheet(f"color: {color}; font-family: Consolas; font-size: 24px; font-weight: bold;")

        # Camera breakdown
        for sid in self._stream_ids:
            stats = self._stats.get(sid, {})
            items = stats.get("total_items", 0)
            density = stats.get("density_level", "—")
            score = stats.get("congestion_score", 0)
            color = DENSITY_COLORS.get(density, "#4a5578")

            if sid not in self._cam_rows:
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(4)

                name_lbl = QLabel(sid.upper())
                name_lbl.setObjectName("camStatName")
                name_lbl.setFixedWidth(55)
                row_layout.addWidget(name_lbl)

                val_lbl = QLabel("")
                val_lbl.setObjectName("camStatValue")
                row_layout.addWidget(val_lbl, stretch=1)

                dot_lbl = QLabel("●")
                dot_lbl.setObjectName("camStatDot")
                dot_lbl.setAlignment(Qt.AlignRight)
                row_layout.addWidget(dot_lbl)

                self._cam_breakdown_layout.addWidget(row_widget)
                self._cam_rows[sid] = (val_lbl, dot_lbl)

            val_lbl, dot_lbl = self._cam_rows[sid]
            val_lbl.setText(f"{items} items  {score:.0%}")
            val_lbl.setStyleSheet(f"color: {color}; font-family: Consolas; font-size: 9px;")
            dot_lbl.setStyleSheet(f"color: {color}; font-size: 10px;")

        # Uptime
        elapsed = time.time() - self._start_time
        mins, secs = divmod(int(elapsed), 60)
        self._uptime_label.setText(f"⏱ Uptime: {mins}m {secs}s")

    # ─── Navigation ─────────────────────────────────────────

    def _next_page(self):
        if self.current_page < self.total_pages - 1:
            self.current_page += 1
            self._update_nav()

    def _prev_page(self):
        if self.current_page > 0:
            self.current_page -= 1
            self._update_nav()

    def _update_nav(self):
        self.page_label.setText(self._page_text())
        self.prev_btn.setEnabled(self.current_page > 0)
        self.next_btn.setEnabled(self.current_page < self.total_pages - 1)

    def _page_text(self):
        return f"PAGE {self.current_page + 1} / {self.total_pages}"

    # ─── Control ────────────────────────────────────────────

    def set_status(self, text: str):
        if self.is_running:
            self.status_label.setText(text)

    def _on_stop(self):
        self.is_running = False
        self.status_label.setText("⏸ Pipeline stopped")
        self.status_label.setStyleSheet("color: #ffa502; font-family: Consolas; font-size: 9px;")
        self.stop_btn.setEnabled(False)

    def closeEvent(self, event):
        self.is_running = False
        event.accept()

    def tick(self):
        try:
            self._qapp.processEvents()
        except Exception:
            self.is_running = False

    def destroy(self):
        try:
            self.close()
        except Exception:
            pass
