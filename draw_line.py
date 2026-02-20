"""
Line Drawing Tool
=================
Opens the first frame and lets you click two points to define
the virtual counting line.  Saves to config.yaml.

Controls:
  • LEFT CLICK (1st) – set start point
  • LEFT CLICK (2nd) – set end point & save
  • Press Q           – quit
"""

import cv2
import yaml

VIDEO_PATH = "1903279-uhd_1920_1440_30fps.mp4"
CONFIG_PATH = "config/config.yaml"

points = []
frame_clean = None


def mouse_callback(event, x, y, flags, param):
    global points, frame_clean
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Scale to original resolution
    orig_x, orig_y = int(x * 2), int(y * 2)
    points.append((orig_x, orig_y))
    print(f"  Point {len(points)}: ({orig_x}, {orig_y})")

    if len(points) == 1:
        # Draw the first point
        display = frame_clean.copy()
        cv2.circle(display, (orig_x, orig_y), 8, (0, 0, 255), -1)
        small = cv2.resize(display, (960, 720))
        cv2.imshow("Draw Line", small)
        print("  Click the END point of the line.")

    elif len(points) == 2:
        # Draw the line
        display = frame_clean.copy()
        cv2.line(display, points[0], points[1], (0, 0, 255), 3)
        cv2.circle(display, points[0], 8, (0, 255, 255), -1)
        cv2.circle(display, points[1], 8, (0, 255, 255), -1)
        small = cv2.resize(display, (960, 720))
        cv2.imshow("Draw Line", small)

        # Save to config
        with open(CONFIG_PATH, "r") as f:
            cfg = yaml.safe_load(f)

        cfg["flow_line"] = {
            "point_a": list(points[0]),
            "point_b": list(points[1]),
        }

        with open(CONFIG_PATH, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

        print(f"\n💾 Line saved to {CONFIG_PATH}")
        print(f"   A: {points[0]}  →  B: {points[1]}")
        print("\n✅ Done! Window will close shortly.")


def main():
    global frame_clean

    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("[ERROR] Cannot read video")
        return

    frame_clean = frame.copy()

    print("=" * 50)
    print(" LINE DRAWING TOOL")
    print("=" * 50)
    print("\n  Click the START point of the counting line.")

    cv2.namedWindow("Draw Line")
    cv2.setMouseCallback("Draw Line", mouse_callback)
    small = cv2.resize(frame_clean, (960, 720))
    cv2.imshow("Draw Line", small)

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q") or len(points) >= 2:
            if len(points) >= 2:
                cv2.waitKey(1500)
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
