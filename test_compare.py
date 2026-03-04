"""Quick test: compare LOCAL vs HOSTED API detection counts."""
import os, cv2, sys, json, base64, requests
os.environ["ROBOFLOW_API_KEY"] = "ZoGNvDQ7Mlczzmm8oVRe"

API_KEY = "ZoGNvDQ7Mlczzmm8oVRe"

# ── Method 1: Local inference (current) ──────────────────
from inference import get_model
local_model = get_model(model_id="airport-luggage/7", api_key=API_KEY)
print("✔ Local model loaded\n")

video_folder = "luggage-congestion videos"
# Test on the video with most luggage
test_video = "18478923-uhd_3840_2160_30fps.mp4"
path = os.path.join(video_folder, test_video)
cap = cv2.VideoCapture(path)
cap.set(cv2.CAP_PROP_POS_FRAMES, 50)
ret, frame = cap.read()
cap.release()

h, w = frame.shape[:2]
print(f"Testing: {test_video} ({w}x{h})\n")

# Local inference - default
res1 = local_model.infer(frame, confidence=0.10)[0]
p1 = res1.predictions if hasattr(res1, 'predictions') else []
print(f"LOCAL (conf=0.10, default NMS):  {len(p1)} detections")
for p in p1:
    print(f"  {p.class_name:12s} conf={p.confidence:.3f}  size={p.width:.0f}x{p.height:.0f}")

# Local inference - relaxed overlap
print()
res2 = local_model.infer(frame, confidence=0.10, iou_threshold=0.8)[0]
p2 = res2.predictions if hasattr(res2, 'predictions') else []
print(f"LOCAL (conf=0.10, iou=0.8):      {len(p2)} detections")
for p in p2:
    print(f"  {p.class_name:12s} conf={p.confidence:.3f}  size={p.width:.0f}x{p.height:.0f}")

# ── Method 2: Roboflow HOSTED API ────────────────────────
print("\n── Trying Roboflow Hosted API ──")
# Save frame to temp for API upload
temp_path = "C:\\tmp\\test_frame.jpg"
os.makedirs("C:\\tmp", exist_ok=True)
cv2.imwrite(temp_path, frame)

# Upload via API
url = f"https://detect.roboflow.com/airport-luggage/7"
with open(temp_path, "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode("utf-8")

resp = requests.post(
    url,
    params={"api_key": API_KEY, "confidence": 10, "overlap": 80},
    data=img_b64,
    headers={"Content-Type": "application/x-www-form-urlencoded"}
)

if resp.status_code == 200:
    result = resp.json()
    preds = result.get("predictions", [])
    print(f"HOSTED API (conf=10%, overlap=80%):  {len(preds)} detections")
    for p in preds:
        print(f"  {p.get('class','?'):12s} conf={p.get('confidence',0):.3f}  size={p.get('width',0):.0f}x{p.get('height',0):.0f}")
else:
    print(f"API Error: {resp.status_code} - {resp.text[:200]}")

print("\nDone.")
