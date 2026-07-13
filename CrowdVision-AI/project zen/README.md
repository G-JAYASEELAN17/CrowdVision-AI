# CrowdVision AI

### Real-Time Crowd Risk Detection and Early Stampede Warning System

> **HackZen 2026 Open Challenge Project**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-ComputerVision-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-Add--Your--Own-lightgrey)
![Status](https://img.shields.io/badge/Status-Hackathon--Ready-brightgreen)

CrowdVision AI is a real-time computer vision system that monitors live or recorded video feeds to detect overcrowding, track individuals, analyze crowd movement, estimate multi-factor risk, and generate early, predictive warnings before dangerous crowd situations escalate into stampedes.

---

## Team VisionForge — Contributors

| Name         | Role                           |
| ------------ | ------------------------------ |
| Jayaseelan G | AI & Computer Vision Developer |
| Sakthivel S  | Backend & Integration          |
| Dinesh M     | Testing & Documentation        |

---

# Problem Statement

Large public gatherings such as religious festivals, railway stations, concerts, sports events, and political rallies often experience dangerous crowd congestion. Human operators monitoring CCTV footage may fail to detect hazardous situations in time, leading to crowd crushes and stampedes.

CrowdVision AI addresses this problem by automatically analyzing surveillance footage in real time, tracking how the crowd is moving and growing, and providing early — and *predictive* — alerts before crowd density and movement become dangerous.

---

# Features

* Real-time person detection using YOLOv8n
* Multi-object tracking via ByteTrack (Ultralytics built-in), with an automatic centroid-tracker fallback
* Live crowd counting with movement trails and per-person direction
* Crowd density heatmap with adjustable opacity
* Animated Plotly **risk gauge** (LOW/MEDIUM/HIGH/CRITICAL, color-coded, live delta indicator)
* **Explainable AI panel** ("Why was this alert generated?") — density / motion / acceleration / congestion / prediction contribution breakdown
* Zone-wise (3×3 grid) analysis — people / density% / risk% / color per zone, with semi-transparent per-zone risk tint and the hottest zone auto-highlighted
* Dense optical-flow motion analysis — magnitude, dominant direction, direction consistency, vector field overlay
* Multi-factor 0–100 risk engine: density, motion, acceleration, crowd growth rate, zone congestion, direction consistency
* Predictive warning — projects risk 5–10 seconds ahead with a confidence estimate
* LOW / MEDIUM / HIGH / CRITICAL alert system with a blinking critical banner and optional alert sound
* Professional dark-themed Streamlit dashboard with rounded metric cards, status indicators, icons and live Plotly charts
* Consolidated **Project Statistics** panel (current/avg/max people & density, current/max risk, alerts generated, frames processed, processing time)
* Staged **loading experience** (Loading YOLO... → Loading Dashboard... → Loading Complete.) and a live **video progress bar with ETA** for uploaded videos
* On-demand **screenshot capture** (dashboard / heatmap / zone grid / critical alert) saved to `screenshots/`
* Automatic CSV event logging (`risk_log.csv`) and risk-triggered snapshot capture (`critical_events/`)
* **Download Center**: CSV log, TXT report (with auto-generated recommendations), annotated video, snapshots `.zip`, and critical-events `.zip`
* Works with webcams and uploaded videos

---

# System Architecture

```text
                              Video Input
                                   │
                                   ▼
                    YOLOv8n Person Detection + ByteTrack
                                   │
              Bounding Boxes, Track IDs & Centroids
        ┌───────────────┬─────────┴─────────┬───────────────┐
        ▼               ▼                   ▼               ▼
  Density Heatmap   Zone Analysis     Optical Flow      Movement Trails
  (Gaussian Blur)   (3x3 grid)     (magnitude/direction)  (per track)
        └───────────────┴─────────┬─────────┴───────────────┘
                                   ▼
                    Multi-Factor Risk Engine (0-100)
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                              ▼
        LOW/MEDIUM/HIGH/CRITICAL Alerts    Predictive Warning (5-10s)
                    │                              │
                    └──────────────┬───────────────┘
                                   ▼
              Streamlit Dashboard + CSV Log + Snapshots + Export
```

---

# Technologies Used

| Technology              | Purpose                          |
| ------------------------ | --------------------------------- |
| Python 3.9+              | Programming Language              |
| YOLOv8n (Ultralytics)     | Person Detection + ByteTrack      |
| OpenCV                   | Image Processing                  |
| Farneback Optical Flow    | Crowd Motion Analysis             |
| Streamlit                | Dashboard                         |
| Plotly                   | Live Charts                       |
| NumPy                     | Numerical Operations              |
| Pandas                    | Data Processing                   |
| psutil                    | System Health Monitoring          |

---

# Project Structure

```text
project zen/
│
├── app.py                 # Streamlit dashboard (main entry point) — CrowdVision AI risk engine
│                             #   + merged rule-based monitoring modes (zone capacity, proctoring,
│                             #   loitering, inactivity), switchable via a sidebar "Monitoring Mode"
│                             #   selector. universal_app.py's functionality now lives here.
├── cli_process_video.py     # Command-line batch processing
├── crowd_analyzer.py        # Detection, tracking, density, zones, optical flow
├── risk_engine.py           # Multi-factor risk scoring + predictive warning
├── rules_engine.py          # Zones, centroid tracker, face detection, rule presets
├── event_logger.py          # CSV logging, critical snapshots, report/export
├── requirements.txt
├── yolov8n.pt                # Pretrained YOLOv8n weights
├── snapshots/                 # People-count-triggered snapshots
├── critical_events/            # Risk-triggered (HIGH/CRITICAL) snapshots
├── screenshots/                 # On-demand dashboard/heatmap/zone-grid captures
├── outputs/                     # Recorded video / exported report
└── README.md
```

---

# Installation

```bash
git clone <your-repo-url>
cd "project zen"
```

Create and activate a virtual environment (recommended).

```bash
python -m venv venv
```

**Windows**
```bash
venv\Scripts\activate
```

**Linux/macOS**
```bash
source venv/bin/activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

> **Note:** During the first run, Ultralytics automatically downloads/loads the pretrained YOLOv8n model (already bundled as `yolov8n.pt`). ByteTrack ships with `ultralytics` itself — no separate install required beyond the `lap` package already listed in `requirements.txt`.

---

# Usage

## Streamlit Dashboard

```bash
streamlit run app.py
```

1. Pick a **Monitoring Mode** in the sidebar: **CrowdVision AI** (full multi-factor risk engine) or one of the rule-based modes — **Zone Capacity Limit**, **Exam Proctoring**, **Loitering / Restricted Zone**, or **Inactivity / Possible Fall**.
2. Choose **Upload video** or **Webcam** in the sidebar.
3. Tune detection confidence, overlay options (CrowdVision mode) or rule thresholds/zone (rule-based modes), and snapshot settings.
4. Click **Start Analysis**.
5. In CrowdVision mode: watch the risk gauge, explainable-AI breakdown, zone analysis, motion analysis, predictive warnings and live charts update in real time. In a rule-based mode: watch the people/rule-value metrics and chart, with a VIOLATION/OK banner drawn on the video itself.
6. Use the **Export** section to download the CSV log, TXT report, recorded annotated video, or snapshot/critical-event `.zip` bundles — available in every mode.

> **Note:** `universal_app.py` (the former standalone rule-based dashboard) has been merged into `app.py`'s Monitoring Mode selector and is no longer needed to run rule-based monitoring.

## Command Line

```bash
python cli_process_video.py --input sample.mp4 --output annotated.mp4
```

Outputs:
* `annotated.mp4` — annotated video (boxes, heatmap, zone grid, risk banner)
* `risk_log.csv` — per-frame event log
* `critical_events/` — snapshots captured on HIGH/CRITICAL risk
* `report.txt` — session summary

---

# Risk Calculation

The original build scored risk as a straight density + motion blend. The upgraded engine (`risk_engine.py`) keeps that as its core and adds four more signals, all normalized and combined into a single 0–100 score:

| Factor                   | Weight | What it captures                                             |
| ------------------------- | ------ | -------------------------------------------------------------- |
| Density                    | 35     | People per unit area right now                                  |
| Motion                     | 25     | Optical-flow speed/chaos                                         |
| Zone Congestion             | 12     | How unevenly people are distributed across the 3×3 grid            |
| Acceleration                | 10     | How quickly the risk score itself is climbing                       |
| Growth Rate                  | 10     | How quickly the person count is rising (people funnelling in)        |
| Direction Consistency          | 8      | Uniform mass movement — a classic surge/stampede precursor             |

Risk Levels:

| Score   | Status    |
| ------- | --------- |
| 0–29    | LOW       |
| 30–54   | MEDIUM    |
| 55–77   | HIGH      |
| 78–100  | CRITICAL  |

## Predictive Warning

A lightweight linear-trend model (`RiskPredictor`) fits the last ~12 seconds of risk-score history and projects it 5–10 seconds ahead, reporting a confidence percentage based on how well that trend fits the recent samples. This is intentionally simple (no heavyweight ML dependency) but gives operators genuine lead time before a spike fully develops.

---

# Performance

* Multi-object tracking reuses Ultralytics' built-in ByteTrack — no extra per-frame Python-side tracking cost when available.
* Frame-skip control lets you trade smoothness for throughput on slower hardware.
* Heatmap, zone grid and flow-vector overlays are only computed/drawn when their toggles are enabled.
* Rolling deques (bounded history) avoid unbounded memory growth during long sessions.
* CSV logging is append-only (no re-write of the whole file each frame).

---

# Results

Representative numbers from a local test run (960×540, CPU-only, `frame_skip=2`) — re-run and replace with your own demo footage before the final submission:

| Metric              | Observed              |
| -------------------- | ---------------------- |
| Average FPS            | ~12–18 FPS (CPU)         |
| People detected (peak)  | 8 in the bundled sample video |
| Peak risk level          | HIGH (sample video)             |
| Alerts generated          | Logged automatically to `risk_log.csv` and `critical_events/` |

The dashboard's **Project Statistics** panel and the auto-generated `report.txt` compute these live for every session — no manual bookkeeping needed.

---

# Screenshots

> Use the sidebar's **📷 Capture Screenshot** button while a session is running to save the dashboard, heatmap, zone-grid and (if applicable) critical-alert views straight into `screenshots/`. Drop them in below for the final submission.

| Dashboard | Density Heatmap |
| --- | --- |
| `screenshots/dashboard_*.jpg` | `screenshots/heatmap_*.jpg` |

| Critical Alert | Zone Grid |
| --- | --- |
| `screenshots/critical_alert_*.jpg` | `screenshots/zone_grid_*.jpg` |

**Trend graphs** — export any of the Live Trends charts via Plotly's built-in camera icon, or screenshot the **Live Trends** section directly.

---

# Demo

> 🎥 _Add a short demo GIF or video link here before submission — e.g. `screenshots/demo.gif` or a YouTube/Drive link._

```
![CrowdVision AI Demo](screenshots/demo.gif)
```

---

# Future Scope

* Swap Farneback optical flow for a lighter, GPU-accelerated flow model for higher FPS on larger frames.
* Add multi-camera fusion for wide-area venues.
* Train a crowd-specific detector/tracker (vs. general-purpose COCO YOLOv8n) for dense, occluded scenes.
* Replace the linear-trend predictor with a learned short-horizon time-series model once labeled incident data is available.
* Zone definitions configurable as arbitrary polygons (already supported by `rules_engine.Zone`) directly from the main dashboard.

---

# License

Built for the HackZen 2026 Open Challenge. Add your preferred license (e.g. MIT) here before publishing.
