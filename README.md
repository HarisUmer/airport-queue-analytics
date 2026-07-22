<div align="center">

# 🛫 Airport Passenger Queue Analytics

**Computer-vision pipeline for detecting, tracking, and analyzing passenger queues from surveillance video.**

Detect people → track them across frames → project to a ground-plane grid → measure inter-person distances and estimate queue length / density.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-detection-00FFFF?style=flat-square)
![ByteTrack](https://img.shields.io/badge/ByteTrack-tracking-6d28d9?style=flat-square)

</div>

---

## 🧭 Overview

This project turns raw overhead/angled camera footage into **queue analytics**:

1. **Detection & Tracking** (`detection_tracking/`) — run a YOLO detector with **ByteTrack** to get stable per-person IDs across frames.
2. **Post-Processing** (`post_processing/`) — the analytics layer:
   - **Homography / grid projection** — map image pixels onto a real-world ground grid (`grid_dev.py`, ROI + grid JSON).
   - **Hybrid distance calculation** (`HybridDistanceCalculation.py`) — combine bounding-box geometry and the calibrated grid to estimate real inter-person distances.
   - **Queue calculation** (`Queue_Calcualtion.py`) — aggregate tracked people within defined queue regions to estimate queue length and density over time.

## 📂 Structure

```
detection_tracking/
├── script.py            # YOLO + ByteTrack video processing
├── requirements.txt
└── README.md

post_processing/
├── grid_dev.py                    # Ground-plane grid / homography tooling
├── HybridDistanceCalculation.py   # Inter-person distance estimation
├── Queue_Calcualtion.py           # Queue length / density analytics
├── test_bilinear_grid.py          # Grid calibration tests
├── test_complete_grid.py
├── example_grid.json / rois.json  # Sample grid + region-of-interest configs
└── Yaml File/bytetrack.yaml       # Tracker config
```

## 🚀 Usage

```bash
pip install -r detection_tracking/requirements.txt

# 1) Detect + track people in a video
python detection_tracking/script.py --source path/to/video.mp4

# 2) Calibrate a ground grid + define queue ROIs (see example_grid.json / rois.json)

# 3) Run distance + queue analytics on the tracked output
python post_processing/Queue_Calcualtion.py
python post_processing/HybridDistanceCalculation.py
```

> **Models & media are not included.** Provide your own detector weights (`*.pt`) and input video; all such files are git-ignored.

## 🧱 Tech stack

Python · OpenCV · YOLO (Ultralytics/YOLOX) · [ByteTrack](https://github.com/ifzhang/ByteTrack) · NumPy · homography / camera calibration

## 🙏 Credits

Multi-object tracking uses **[ByteTrack](https://github.com/ifzhang/ByteTrack)** (Zhang et al.) as a dependency; the detection wiring, grid projection, distance estimation, and queue analytics in this repo are original work.

---

<sub>Real-world computer-vision analytics: detection, multi-object tracking, ground-plane calibration, and crowd/queue metrics.</sub>
