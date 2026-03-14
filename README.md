# 🚗 Vehicle Speed Estimation — YOLOv8x + Custom ROI

Real-time vehicle speed estimation using a **pretrained YOLOv8x** model with a custom **Region of Interest (ROI)** polygon. No custom training required runs out of the box on Kaggle with a free GPU.

![ROI Preview](assests/roi_preview.jpg)


---

## 📋 Table of Contents
- [Features](#-features)
- [Demo Results](#-demo-results)
- [Project Structure](#-project-structure)
- [Step 1 — Extract Frames](#step-1--extract-frames-mainpy)
- [Step 2 — Pick ROI Coordinates](#step-2--pick-roi-coordinates-getframpy)
- [Step 3 — Run on Kaggle](#step-3--run-the-notebook-on-kaggle)
- [Configuration](#️-configuration)
- [Tuning Guide](#-tuning-guide)
- [Tech Stack](#️-tech-stack)

---

## ✨ Features

- **Zero training** — pretrained YOLOv8x on COCO, works immediately
- **Custom ROI polygon** — trapezoid filter keeps only on-road detections, eliminates trees/signs/opposite traffic
- **ByteTrack** — stable vehicle IDs across frames via YOLO built-in tracker
- **Pixel displacement speed** — 10-frame rolling average for smooth readings
- **Live HUD** — white panel (top-left) showing detected, in-ROI, total count + timestamp
- **Live analytics panel** — top-right panel updating every frame: mean, median, max, min, std + mini bar chart
- **Speed report** — histogram, category breakdown, per-vehicle scatter saved as PNG
- **4K ready** — all UI elements auto-scale with video resolution
- **Auto ROI scaling** — if your video differs from the base resolution, ROI coordinates scale automatically

---

## 📊 Demo Results

| Metric | Value |
|--------|-------|
| Model | YOLOv8x (pretrained COCO) |
| Classes | Car + Truck |
| Video Resolution | 3840 × 2160 (4K) |
| FPS | 23.98 |
| Total Frames | 512 (~21 sec) |
| Unique Vehicles Tracked | 41 |
| Average Speed | ~41.9 km/h |

---
![ROI Preview](assests/speed_report.png)

## 📁 Project Structure

```
vehicle-speed-estimation/
│
├── notebooks/
│   └── Vehicle_Speed_Pretrained_ROI.ipynb   # Main Kaggle notebook (run this)
│
├── tools/
│   ├── ExtractFrames.py                              # Step 1 — extract frames from video
│   └── GetCordinates.py                           # Step 2 — interactive ROI coordinate picker
│
├── assets/
│   └── roi_preview.jpg                      # Sample ROI visualization
│   └── speed_report.png                      # Speed Report visualization
│
└── README.md
```

---

## Step 1 — Extract Frames (`ExtractFrames.py`)

Run this locally to pull every frame out of your video. You need at least the first frame to pick ROI coordinates.

```python
# tools/ExtractFrames.py
import cv2
import os

# ── Config ─────────────────────────────────────────────────────
video_path    = "i2.mp4"      # ← path to your input video
output_folder = "frames"      # ← folder where frames will be saved

os.makedirs(output_folder, exist_ok=True)

cap         = cv2.VideoCapture(video_path)
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_filename = os.path.join(output_folder, f"frame_{frame_count:05d}.jpg")
    cv2.imwrite(frame_filename, frame)
    frame_count += 1

cap.release()
print(f"Done! Extracted {frame_count} frames.")
```

**Run:**
```bash
python tools/ExtractFrames.py
```

**Output:** Frames saved as `frames/frame_00000.jpg`, `frames/frame_00001.jpg`, etc.

> Use `frame_00000.jpg` for ROI picking — it gives the cleanest full-road view.

---

## Step 2 — Pick ROI Coordinates (`GetCordinates.py`)

Run this **locally** (requires a monitor — does not work on Kaggle/Colab). Opens your frame in a resizable window. Click 4 points clockwise to draw your road polygon. Coordinates are automatically mapped from display resolution back to original resolution.

```python
# tools/GetCordinates.py
import cv2
import numpy as np

# ── Config ─────────────────────────────────────────────────────────
IMAGE_PATH     = "frames/frame_00000.jpg"    # ← your extracted frame
SAVE_PATH      = "assets/roi_preview.jpg"    # ← annotated preview saved here

DISPLAY_WIDTH  = 1280   # ← reduce if image is too big for your screen
DISPLAY_HEIGHT = 720

# ── Load + compute scale ───────────────────────────────────────────
orig            = cv2.imread(IMAGE_PATH)
OH, OW          = orig.shape[:2]
SCALE_X         = OW / DISPLAY_WIDTH
SCALE_Y         = OH / DISPLAY_HEIGHT
display         = cv2.resize(orig, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
display_clone   = display.copy()
points_orig     = []
points_display  = []

def click(event, x, y, flags, param):
    global display
    if event == cv2.EVENT_LBUTTONDOWN:
        ox, oy = int(x * SCALE_X), int(y * SCALE_Y)
        points_orig.append((ox, oy))
        points_display.append((x, y))
        print(f"  P{len(points_orig)}: display({x},{y})  original({ox},{oy})")
        cv2.circle(display, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(display, f"P{len(points_orig)}({ox},{oy})",
                    (x+8, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        if len(points_display) > 1:
            cv2.line(display, points_display[-2], points_display[-1], (0,255,0), 2)
        if len(points_display) == 4:
            cv2.line(display, points_display[-1], points_display[0], (0,255,0), 2)
            overlay = display.copy()
            cv2.fillPoly(overlay, [np.array(points_display, np.int32)], (0,255,0))
            cv2.addWeighted(overlay, 0.2, display, 0.8, 0, display)
            roi_orig = np.array(points_orig, dtype=np.int32)
            save_img = orig.copy()
            save_ov  = save_img.copy()
            cv2.fillPoly(save_ov, [roi_orig], (0,255,0))
            cv2.addWeighted(save_ov, 0.2, save_img, 0.8, 0, save_img)
            cv2.polylines(save_img, [roi_orig], True, (0,255,0), 4)
            for i,(px,py) in enumerate(points_orig):
                cv2.circle(save_img, (px,py), 12, (0,0,255), -1)
                cv2.putText(save_img, f"P{i+1}({px},{py})", (px+10,py-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.imwrite(SAVE_PATH, save_img)
            print(f"\n✅ Done! Paste this into Cell 2 of the notebook:")
            print(f"\nROI_POINTS = np.array({points_orig}, dtype=np.int32)")
            print(f"\nPreview saved: {SAVE_PATH}")
        cv2.imshow(WIN, display)
    elif event == cv2.EVENT_RBUTTONDOWN:
        if points_orig:
            points_orig.pop()
            points_display.pop()
            display[:] = display_clone.copy()
            for i,(dx,dy) in enumerate(points_display):
                ox,oy = points_orig[i]
                cv2.circle(display,(dx,dy),6,(0,0,255),-1)
                cv2.putText(display,f"P{i+1}({ox},{oy})",(dx+8,dy-8),
                            cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)
                if i > 0:
                    cv2.line(display,points_display[i-1],(dx,dy),(0,255,0),2)
            cv2.imshow(WIN, display)

WIN = "ROI Picker  |  Left click=add  |  Right click=undo  |  Q=quit"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, DISPLAY_WIDTH, DISPLAY_HEIGHT)
print(f"Original: {OW}x{OH}  Display: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}")
print(f"Scale: X={SCALE_X:.3f}  Y={SCALE_Y:.3f}")
print("Click 4 points CLOCKWISE: Top-Left → Top-Right → Bottom-Right → Bottom-Left\n")
cv2.imshow(WIN, display)
cv2.setMouseCallback(WIN, click)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

**Run:**
```bash
python tools/GetCordinates.py
```

**Terminal output after 4 clicks:**
```
✅ Done! Paste this into Cell 2 of the notebook:

ROI_POINTS = np.array([(1228, 604), (2073, 604), (3532, 2095), (806, 2095)], dtype=np.int32)
```

**ROI Picker Controls:**

| Action | Control |
|--------|---------|
| Add point | Left click |
| Undo last point | Right click |
| Quit | Press Q |

> Point order must be **clockwise**: Top-Left → Top-Right → Bottom-Right → Bottom-Left

---

## Step 3 — Run the Notebook on Kaggle

1. Go to [kaggle.com](https://www.kaggle.com) → **Create Notebook**
2. Upload your video: **Add Data → Dataset → Upload** → attach to notebook
3. Enable GPU: **Settings (right sidebar) → Accelerator → GPU P100**
4. Upload `Vehicle_Speed_Pretrained_ROI.ipynb`
5. Edit **Cell 2** only:
   ```python
   VIDEO_PATH       = "/kaggle/input/your-dataset-slug/your_video.mp4"
   ROI_POINTS       = np.array([...paste from getfram.py...], dtype=np.int32)
   PIXELS_PER_METER = 40.0   # calibrate for your camera height
   ```
6. **Run → Restart & Run All**
7. Download results: right sidebar → **Output Files**

---

## ⚙️ Configuration

All settings in **Cell 2** — only this cell needs editing:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `VIDEO_PATH` | — | Path to your input video |
| `OUTPUT_PATH` | `/kaggle/working/output_speed.mp4` | Output video path |
| `MODEL_NAME` | `yolov8x.pt` | YOLOv8 variant: n / s / m / l / x |
| `CONF_THRESHOLD` | `0.35` | Detection confidence (lower = more detections) |
| `IOU_THRESHOLD` | `0.45` | NMS overlap threshold |
| `IMGSZ` | `1280` | Inference resolution |
| `TARGET_CLASSES` | `[2, 7]` | COCO IDs: 2=car, 7=truck |
| `PIXELS_PER_METER` | `40.0` | Speed calibration factor |
| `ROI_POINTS` | trapezoid | 4 clockwise points defining the road zone |

---

## 🔧 Tuning Guide

**Speed reads too high** → increase `PIXELS_PER_METER`

**Speed reads too low** → decrease `PIXELS_PER_METER`

**Calibration method:**
1. Pause on a frame with a fully visible car
2. Measure its pixel length (hood to trunk)
3. Standard car ≈ 4.5m → `PIXELS_PER_METER = pixel_length / 4.5`

**Zero or very few detections** → lower `CONF_THRESHOLD` to `0.25`

**Too many false positives** → raise `CONF_THRESHOLD` to `0.45`

**Want more vehicle types:**
```python
TARGET_CLASSES = [2, 3, 5, 7]
CLASS_NAMES    = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
```

**supervision version conflict on Kaggle (Python 3.12):**
```bash
pip install ultralytics==8.3.40 lap -q
```
Use `model.track()` directly — no supervision needed.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| YOLOv8x | Object detection (pretrained COCO) |
| ByteTrack | Multi-object tracking (Ultralytics built-in) |
| OpenCV | Video I/O, ROI masking, annotation |
| NumPy | Speed computation, smoothing |
| Matplotlib | Speed analysis report charts |
| Kaggle P100 | GPU inference |

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

## 🙋 Author

**Muhammad Qadeer** — Data Scientist & AI/ML Engineer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-qadeerjutt-blue?logo=linkedin)](https://linkedin.com/in/qadeerjutt)
[![GitHub](https://img.shields.io/badge/GitHub-QadeerDev-black?logo=github)](https://github.com/QadeerDev)
