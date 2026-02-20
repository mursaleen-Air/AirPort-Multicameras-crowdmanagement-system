"""
Zone Drawing Tool
=================
Opens the first frame of the airport video and lets you draw polygon zones
by clicking points.  The zones are saved to config/zones.json.

Controls:
  • LEFT CLICK   – add a point to the current zone
  • RIGHT CLICK  – finish the current zone and move to the next
  • Press  Q     – quit (saves automatically)

The tool will ask for:  queue_area  →  processing_area  (in order).
"""

import json
import cv2
import numpy as np
from pathlib import Path

VIDEO_PATH = "1903279-uhd_1920_1440_30fps.mp4"
OUTPUT_PATH = Path("config/zones.json")
ZONE_NAMES = ["queue_area", "processing_area"]

# ── state ────────────────────────────────────────────────────
current_points: list = []
zones: dict = {}
zone_idx = 0
all_done = False
frame_clean = None

COLORS = [(0, 255, 255), (255, 0, 255)]  # yellow for queue, magenta for processing


def mouse_callback(event, x, y, flags, param):
    """Handle mouse clicks on the display window."""
    global current_points, zone_idx, frame_clean, all_done

    # Ignore all clicks after zones are complete
    if all_done:
        return

    # Scale back to original coordinates (display is 960x720, original is 1920x1440)
    orig_x = int(x * 2)
    orig_y = int(y * 2)

    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append([orig_x, orig_y])
        print(f"  Point added: ({orig_x}, {orig_y})  [{len(current_points)} points]")
        redraw()

    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(current_points) >= 3:
            name = ZONE_NAMES[zone_idx]
            zones[name] = current_points.copy()
            print(f"\n✅ Zone '{name}' saved with {len(current_points)} points.")
            current_points.clear()
            zone_idx_advance()
        else:
            print("  ⚠  Need at least 3 points to form a zone. Keep clicking.")


def zone_idx_advance():
    global zone_idx, all_done
    zone_idx += 1
    if zone_idx < len(ZONE_NAMES):
        print(f"\n🔶 Now draw zone: {ZONE_NAMES[zone_idx]}")
        print("   LEFT CLICK to add points, RIGHT CLICK to finish.\n")
    else:
        all_done = True
        save_and_quit()


def save_and_quit():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(zones, f, indent=2)
    print(f"\n💾 Zones saved to {OUTPUT_PATH}")
    print(json.dumps(zones, indent=2))
    print("\n✅ All zones defined! Window will close automatically.")


def redraw():
    """Redraw the frame with all completed zones + current points."""
    display = frame_clean.copy()

    # Draw completed zones
    for i, (name, pts) in enumerate(zones.items()):
        color = COLORS[i % len(COLORS)]
        poly = np.array(pts, np.int32).reshape((-1, 1, 2))
        overlay = display.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, 0.25, display, 0.75, 0, display)
        cv2.polylines(display, [poly], True, color, 2)
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        cv2.putText(display, name, (cx - 60, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Draw current in-progress zone
    if current_points:
        color = COLORS[zone_idx % len(COLORS)]
        for pt in current_points:
            cv2.circle(display, tuple(pt), 6, color, -1)
        if len(current_points) > 1:
            pts_arr = np.array(current_points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(display, [pts_arr], False, color, 2)

    # Resize for display
    small = cv2.resize(display, (960, 720))
    cv2.imshow("Draw Zones", small)


def main():
    global frame_clean

    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print(f"[ERROR] Cannot read {VIDEO_PATH}")
        return

    frame_clean = frame.copy()

    print("=" * 55)
    print(" ZONE DRAWING TOOL")
    print("=" * 55)
    print(f"\n🔶 Draw zone: {ZONE_NAMES[0]}")
    print("   LEFT CLICK to add points, RIGHT CLICK to finish.\n")

    cv2.namedWindow("Draw Zones")
    cv2.setMouseCallback("Draw Zones", mouse_callback)

    # Initial display
    small = cv2.resize(frame_clean, (960, 720))
    cv2.imshow("Draw Zones", small)

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            if zones:
                save_and_quit()
            break
        if all_done:
            cv2.waitKey(1000)  # brief pause so user sees the final state
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
