"""
╔══════════════════════════════════════════════════════════════╗
║  Tkinter Display Application                                ║
║  Paginated 2×2 camera grid with navigation                  ║
╚══════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import math
import tkinter as tk
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk


CAMS_PER_PAGE = 4
CELL_W = 520
CELL_H = 380


class CrowdAnalyticsApp:
    """Paginated camera viewer: 4 feeds per page, Prev/Next/Stop buttons."""

    def __init__(self, total_streams: int):
        self.total_streams = total_streams
        self.total_pages = max(1, math.ceil(total_streams / CAMS_PER_PAGE))
        self.current_page = 0
        self.is_running = True

        self._frames: Dict[str, np.ndarray] = {}
        self._photo_refs: List[Optional[ImageTk.PhotoImage]] = [None] * CAMS_PER_PAGE
        self._stream_ids = [f"cam_{i:02d}" for i in range(total_streams)]

        self.root = tk.Tk()
        self.root.title("Airport Crowd Analytics")
        self.root.configure(bg="#0f0f1a")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()

    def _build_ui(self):
        # ── TITLE ────────────────────────────────────────────
        top = tk.Frame(self.root, bg="#1a1a2e")
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=0, pady=0)

        tk.Label(top, text="✈  AIRPORT CROWD ANALYTICS",
                 font=("Segoe UI", 15, "bold"), fg="#0f9b8e", bg="#1a1a2e",
                 ).pack(side=tk.LEFT, padx=12, pady=8)
        tk.Label(top, text=f"{self.total_streams} Cameras",
                 font=("Segoe UI", 11), fg="#cccccc", bg="#1a1a2e",
                 ).pack(side=tk.RIGHT, padx=12, pady=8)

        # ── VIDEO GRID (2×2) ────────────────────────────────
        self._video_labels: List[tk.Label] = []
        for row in range(2):
            for col in range(2):
                lbl = tk.Label(self.root, bg="#000000",
                               width=CELL_W, height=CELL_H,
                               relief=tk.SUNKEN, bd=2)
                lbl.grid(row=row + 1, column=col, padx=6, pady=4, sticky="nsew")
                self._video_labels.append(lbl)

        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)
        self.root.rowconfigure(2, weight=1)

        # ── BOTTOM BAR (buttons) ────────────────────────────
        bot = tk.Frame(self.root, bg="#1a1a2e")
        bot.grid(row=3, column=0, columnspan=2, sticky="ew", padx=0, pady=0)

        btn_cfg = dict(font=("Segoe UI", 14, "bold"), fg="#ffffff",
                       activeforeground="#ffffff", bd=0,
                       padx=22, pady=10, cursor="hand2")

        self.prev_btn = tk.Button(bot, text="◀  PREV",
                                  bg="#333355", activebackground="#444466",
                                  command=self._prev_page, **btn_cfg)
        self.prev_btn.pack(side=tk.LEFT, padx=12, pady=10)

        self.stop_btn = tk.Button(bot, text="⏹  STOP",
                                  bg="#e74c3c", activebackground="#c0392b",
                                  command=self._on_stop, **btn_cfg)
        self.stop_btn.pack(side=tk.LEFT, padx=8, pady=10)

        self.page_label = tk.Label(bot, text=self._page_text(),
                                   font=("Segoe UI", 14, "bold"),
                                   fg="#0f9b8e", bg="#1a1a2e")
        self.page_label.pack(side=tk.LEFT, expand=True, padx=10, pady=10)

        self.status_label = tk.Label(bot, text="Starting...",
                                     font=("Consolas", 10),
                                     fg="#888888", bg="#1a1a2e")
        self.status_label.pack(side=tk.LEFT, expand=True, padx=10, pady=10)

        self.next_btn = tk.Button(bot, text="NEXT  ▶",
                                  bg="#333355", activebackground="#444466",
                                  command=self._next_page, **btn_cfg)
        self.next_btn.pack(side=tk.RIGHT, padx=12, pady=10)

        self._update_nav()

        # ── WINDOW SIZE ─────────────────────────────────────
        w = CELL_W * 2 + 30
        h = CELL_H * 2 + 130
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{w}x{h}+{max(0,(sw-w)//2)}+{max(0,(sh-h)//2)}")
        self.root.minsize(800, 650)

        # Force initial render so winfo sizes are correct
        self.root.update_idletasks()

    # ─── Frame Updates ──────────────────────────────────────

    def update_frame(self, stream_id: str, frame: np.ndarray):
        self._frames[stream_id] = frame

    def refresh_display(self):
        if not self.is_running:
            return
        start = self.current_page * CAMS_PER_PAGE
        for i in range(CAMS_PER_PAGE):
            idx = start + i
            if idx < self.total_streams:
                sid = self._stream_ids[idx]
                f = self._frames.get(sid)
                if f is not None:
                    self._show_frame(i, f)
                else:
                    self._show_text(i, sid, "Waiting...")
            else:
                self._show_text(i, "", "")

    def _show_frame(self, slot: int, frame: np.ndarray):
        lbl = self._video_labels[slot]
        lw = lbl.winfo_width()
        lh = lbl.winfo_height()
        if lw < 50: lw = CELL_W
        if lh < 50: lh = CELL_H

        resized = cv2.resize(frame, (lw, lh))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        lbl.configure(image=photo)
        self._photo_refs[slot] = photo

    def _show_text(self, slot: int, line1: str, line2: str):
        lbl = self._video_labels[slot]
        lw = max(lbl.winfo_width(), CELL_W)
        lh = max(lbl.winfo_height(), CELL_H)
        blank = np.zeros((lh, lw, 3), dtype=np.uint8)
        blank[:] = (20, 20, 35)
        if line1:
            cv2.putText(blank, line1, (lw//2-40, lh//2-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100,100,150), 2)
        if line2:
            cv2.putText(blank, line2, (lw//2-50, lh//2+25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80,80,120), 1)
        rgb = cv2.cvtColor(blank, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        lbl.configure(image=photo)
        self._photo_refs[slot] = photo

    # ─── Navigation ─────────────────────────────────────────

    def _next_page(self):
        if self.current_page < self.total_pages - 1:
            self.current_page += 1
            self._update_nav()
            self.refresh_display()

    def _prev_page(self):
        if self.current_page > 0:
            self.current_page -= 1
            self._update_nav()
            self.refresh_display()

    def _update_nav(self):
        self.page_label.configure(text=self._page_text())
        self.prev_btn.configure(
            state=tk.NORMAL if self.current_page > 0 else tk.DISABLED)
        self.next_btn.configure(
            state=tk.NORMAL if self.current_page < self.total_pages - 1 else tk.DISABLED)

    def _page_text(self):
        return f"Page {self.current_page + 1} / {self.total_pages}"

    # ─── Control ────────────────────────────────────────────

    def set_status(self, text: str):
        if self.is_running:
            self.status_label.configure(text=text)

    def _on_stop(self):
        self.is_running = False
        self.status_label.configure(text="Stopping...", fg="#f39c12")
        self.stop_btn.configure(state=tk.DISABLED)

    def _on_close(self):
        self.is_running = False
        self.root.quit()

    def tick(self):
        try:
            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self.is_running = False

    def destroy(self):
        try:
            self.root.quit()
            self.root.destroy()
        except tk.TclError:
            pass
