"""
app.py
-------
CrowdVision AI -- professional real-time crowd risk & stampede early-warning
dashboard.

Run with:
    streamlit run app.py

Pipeline: YOLOv8 person detection + ByteTrack tracking -> density heatmap ->
zone analysis -> optical-flow motion analysis -> multi-factor risk engine ->
short-horizon predictive warning -> live charts, alerting, event logging and
export.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import struct
import tempfile
import time
import wave
import zipfile
from collections import deque
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from crowd_analyzer import (
    LEVEL_COLOR_HEX, MovementTracker, PersonDetector, analyze_frame, draw_overlay,
)
from event_logger import EventLogger
from risk_engine import RiskEngine, RiskPredictor
from rules_engine import (
    CentroidTracker, PRESET_RULES, Rule, Zone, detect_faces, evaluate_rule,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("crowdvision.app")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SNAPSHOT_DIR = os.path.join(BASE_DIR, "snapshots")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

ALERT_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
ALERT_EMOJI = {"LOW": "\U0001F7E2", "MEDIUM": "\U0001F7E1", "HIGH": "\U0001F7E0", "CRITICAL": "\U0001F534"}
GAUGE_COLOR = {"LOW": "#22c55e", "MEDIUM": "#eab308", "HIGH": "#f97316", "CRITICAL": "#ef4444"}

# How often (in processed frames) to re-read/re-zip files for the export panel.
EXPORT_REFRESH_EVERY = 15

# Monitoring modes
RULE_MODE_KEYS = ("zone_capacity", "proctoring", "loitering", "inactivity")
MODE_KEYS = ("crowdvision",) + RULE_MODE_KEYS
MODE_LABELS = {"crowdvision": "\U0001F6A8 CrowdVision AI (full multi-factor risk engine)"}
MODE_LABELS.update({k: PRESET_RULES[k].name for k in RULE_MODE_KEYS})

st.set_page_config(page_title="CrowdVision AI", page_icon="\U0001F6A8", layout="wide",
                    initial_sidebar_state="expanded")


# --------------------------------------------------------------------------- #
# Theme / styling
# --------------------------------------------------------------------------- #
def inject_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #0b0f19; color: #e5e7eb; }
        section[data-testid="stSidebar"] { background-color: #10141f; border-right: 1px solid #1f2937; }
        h1, h2, h3 { color: #f8fafc !important; letter-spacing: 0.2px; }
        .cv-card {
            background: linear-gradient(180deg, #131826 0%, #0f1420 100%);
            border: 1px solid #1f2937; border-radius: 10px; padding: 14px 16px;
            margin-bottom: 10px;
        }
        .cv-card .cv-label { font-size: 12px; color: #94a3b8; text-transform: uppercase;
            letter-spacing: 0.6px; margin-bottom: 4px; }
        .cv-card .cv-value { font-size: 26px; font-weight: 700; color: #f8fafc; }
        .cv-card .cv-sub { font-size: 12px; color: #64748b; margin-top: 2px; }
        .cv-status-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }
        .cv-online { background: #22c55e; box-shadow: 0 0 6px #22c55e; }
        .cv-offline { background: #ef4444; box-shadow: 0 0 6px #ef4444; }
        .cv-banner-critical {
            background: #3f0d0d; border: 1px solid #ef4444; color: #fecaca;
            border-radius: 8px; padding: 10px 14px; font-weight: 600;
            animation: cv-blink 1s infinite;
        }
        @keyframes cv-blink { 0% { opacity: 1; } 50% { opacity: 0.45; } 100% { opacity: 1; } }
        .cv-alert-row { border-radius: 6px; padding: 6px 10px; margin-bottom: 4px; font-size: 13px; }
        .cv-zone-cell { border-radius: 6px; padding: 8px; text-align: center; font-size: 12px; }
        div[data-testid="stMetricValue"] { color: #f8fafc; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f"""<div class="cv-card"><div class="cv-label">{label}</div>
        <div class="cv-value">{value}</div>
        <div class="cv-sub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


def status_dot(label: str, online: bool, extra: str = "") -> str:
    cls = "cv-online" if online else "cv-offline"
    return f'<span class="cv-status-dot {cls}"></span>{label} {extra}'


# --------------------------------------------------------------------------- #
# Optional alert sound (synthesized locally -- no network / asset dependency)
# --------------------------------------------------------------------------- #
def _beep_wav_base64(freq: int = 880, duration: float = 0.35, rate: int = 22050) -> str:
    t = np.linspace(0, duration, int(rate * duration), endpoint=False)
    tone = (0.4 * np.sin(2 * np.pi * freq * t) * np.iinfo(np.int16).max).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack(f"<{len(tone)}h", *tone))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def play_alert_sound() -> None:
    b64 = st.session_state.get("_beep_b64")
    if b64 is None:
        b64 = _beep_wav_base64()
        st.session_state["_beep_b64"] = b64
    st.markdown(
        f'<audio autoplay="true"><source src="data:audio/wav;base64,{b64}" type="audio/wav"></audio>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# System status helpers
# --------------------------------------------------------------------------- #
def get_gpu_status() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU ({torch.cuda.get_device_name(0)})"
    except Exception:  # noqa: BLE001
        pass
    return "CPU"


def get_cpu_load() -> Optional[float]:
    try:
        import psutil
        return psutil.cpu_percent(interval=None)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def init_state() -> None:
    defaults = {
        "running": False, "alert_log": [], "history": deque(maxlen=300),
        "last_snapshot_time": 0.0, "snapshot_log": [], "frames_processed": 0,
        "fps_samples": deque(maxlen=30), "peak_people": 0, "risk_engine": RiskEngine(),
        "predictor": RiskPredictor(), "tracker": MovementTracker(),
        "event_logger": EventLogger(base_dir=BASE_DIR), "recording": False,
        "video_writer": None, "video_writer_path": None,
        "alerts_generated": 0, "peak_risk": 0.0, "screenshot_log": [],
        "rule_tracker": CentroidTracker(), "rule_history": deque(maxlen=200),
        "monitoring_mode": "crowdvision",
        "_temp_video_path": None,
        "_export_cache": {}, "_export_cache_tick": -1,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


@st.cache_resource
def load_detector(conf: float) -> PersonDetector:
    return PersonDetector(model_path="yolov8n.pt", conf=conf)


# --------------------------------------------------------------------------- #
# UI setup
# --------------------------------------------------------------------------- #
inject_theme()
init_state()

st.title("\U0001F6A8 CrowdVision AI")
st.caption("Real-time crowd risk detection & early stampede warning — YOLOv8 · ByteTrack · optical flow · "
           "multi-factor risk engine · swappable rule-based safety modes")

with st.sidebar:
    st.header("\U0001F6E1\uFE0F Monitoring Mode")
    monitoring_mode = st.selectbox(
        "What should this feed watch for?", options=list(MODE_KEYS),
        format_func=lambda k: MODE_LABELS[k],
        help="CrowdVision AI = full multi-factor risk engine. The other modes reuse the same "
             "detection pipeline behind a single swappable rule.",
    )
    st.session_state.monitoring_mode = monitoring_mode
    is_crowdvision = monitoring_mode == "crowdvision"
    active_rule: Optional[Rule] = None if is_crowdvision else PRESET_RULES[monitoring_mode]

    st.markdown("---")
    st.header("\u2699\uFE0F Video Source")
    source_type = st.radio("Source", ["Upload video", "Webcam"], label_visibility="collapsed")
    uploaded = None
    if source_type == "Upload video":
        uploaded = st.file_uploader("Upload crowd video", type=["mp4", "avi", "mov", "mkv"])

    st.markdown("---")
    st.header("\U0001F3AF Detection")
    conf_thresh = st.slider("Detection confidence", 0.1, 0.9, 0.35, 0.05)
    frame_skip = st.slider("Process every Nth frame", 1, 5, 2, help="Higher = faster but less smooth")
    resize_w, resize_h = 960, 540

    record_output = False  
    capture_screenshot = False

    if is_crowdvision:
        st.markdown("---")
        st.header("\U0001F5FA\uFE0F Overlay")
        heatmap_opacity = st.slider("Heatmap opacity", 0.0, 0.8, 0.35, 0.05)
        show_trails = st.checkbox("Show movement trails", value=True)
        show_flow_vectors = st.checkbox("Show motion vectors", value=False)
        show_zone_grid = st.checkbox("Show zone grid", value=True)

        st.markdown("---")
        st.header("\U0001F514 Alerts")
        alert_threshold = st.selectbox("Alert trigger level", ["MEDIUM", "HIGH", "CRITICAL"], index=1)
        sound_enabled = st.checkbox("Play sound on CRITICAL alert", value=False)
    else:
        heatmap_opacity, show_trails, show_flow_vectors, show_zone_grid = 0.25, False, False, True
        alert_threshold, sound_enabled = "HIGH", False

        st.markdown("---")
        st.header("\U0001F4CD Zone Settings")
        if active_rule.rule_type == "zone_occupancy":
            active_rule.threshold = st.slider("Max people allowed in zone", 1, 50, int(active_rule.threshold))
        elif active_rule.rule_type == "face_count":
            active_rule.expected_value = st.slider("Expected number of faces", 0, 5, active_rule.expected_value)
        elif active_rule.rule_type == "loitering":
            active_rule.seconds = st.slider("Max seconds allowed in zone", 1, 60, int(active_rule.seconds))
        elif active_rule.rule_type == "no_motion":
            active_rule.seconds = st.slider("Seconds of no motion before alert", 1, 60, int(active_rule.seconds))

        st.markdown("---")
        st.subheader("\U0001F4CD Coordinates")
        use_full_frame = st.checkbox("Use full frame as zone", value=True)
        if not use_full_frame:
            zx1 = st.slider("Zone X1 (%)", 0, 100, 10)
            zy1 = st.slider("Zone Y1 (%)", 0, 100, 10)
            zx2 = st.slider("Zone X2 (%)", 0, 100, 90)
            zy2 = st.slider("Zone Y2 (%)", 0, 100, 90)
        else:
            zx1 = zy1 = 0
            zx2 = zy2 = 100

    st.markdown("---")
    st.header("\U0001F4F8 Snapshots")
    snapshot_enabled = st.checkbox("Save snapshot on crowd threshold", value=True)
    snapshot_people_threshold = st.slider("People count that triggers a snapshot", 2, 20, 4)
    snapshot_cooldown = st.slider("Cooldown between snapshots (s)", 1, 30, 5)
    force_snapshot = st.button("\U0001F4F8 Take test snapshot now", use_container_width=True)

    if is_crowdvision:
        st.markdown("---")
        st.header("\U0001F3AC Recording")
        record_output = st.checkbox("Record annotated output video", value=False)

        st.markdown("---")
        st.header("\U0001F5BC\uFE0F Screenshots")
        capture_screenshot = st.button("\U0001F4F7 Capture Screenshot", use_container_width=True)

    st.markdown("---")
    run = st.button("\u25B6\uFE0F Start Analysis", type="primary", use_container_width=True)
    stop = st.button("\u23F9\uFE0F Stop", use_container_width=True)

if run:
    st.session_state.running = True
    st.session_state.alert_log = []
    st.session_state.history.clear()
    st.session_state.frames_processed = 0
    st.session_state.peak_people = 0
    st.session_state.risk_engine = RiskEngine()
    st.session_state.predictor = RiskPredictor()
    st.session_state.tracker = MovementTracker()
    st.session_state.event_logger = EventLogger(base_dir=BASE_DIR)
    st.session_state.alerts_generated = 0
    st.session_state.peak_risk = 0.0
    st.session_state.screenshot_log = []
    st.session_state.rule_tracker = CentroidTracker()
    st.session_state.rule_history.clear()
    st.session_state._export_cache = {}
    st.session_state._export_cache_tick = -1
if stop:
    st.session_state.running = False

video_path = None
if source_type == "Upload video" and uploaded is not None:
    suffix = os.path.splitext(uploaded.name)[1].lower() or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded.getbuffer())
        video_path = temp_file.name
    st.session_state._temp_video_path = video_path
elif source_type == "Webcam":
    video_path = 0

# --------------------------------------------------------------------------- #
# Layout placeholders (REORDERED to place Webcam/Video Feed at the top)
# --------------------------------------------------------------------------- #
# 1. Video and Sidebar Analysis panels at the absolute top
col_video, col_side = st.columns([2, 1])
frame_placeholder = col_video.empty()
gauge_placeholder = col_side.empty()
zone_placeholder = col_side.empty()
motion_placeholder = col_side.empty()
predict_placeholder = col_side.empty()

# 2. System Status & Metrics 
status_row = st.container()
progress_placeholder = st.empty()
metrics_row1 = st.container()
metrics_row2 = st.container()

# 3. Live Trends & Charts 
st.markdown("### \U0001F4C8 Live Trends")
charts_placeholder = st.empty()

# 4. Project Statistics (Moved right beneath Live Trends as requested)
st.markdown("### \U0001F4CA Project Statistics")
stats_placeholder = st.empty()

# 5. Explainability 
st.markdown("### \U0001F9E0 Why was this alert generated?")
explain_placeholder = st.empty()

# 6. Alerts & Logs 
st.markdown("### \U0001F514 Alert Panel")
alert_placeholder = st.empty()

st.markdown("### \U0001F4F8 Recent Snapshots")
snapshot_gallery_placeholder = st.empty()

st.markdown("### \u2B07\uFE0F Export")
export_placeholder = st.empty()


def render_status_row(model_ok: bool, camera_ok: bool) -> None:
    with status_row:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(status_dot("Model", model_ok, "YOLOv8n"), unsafe_allow_html=True)
        c2.markdown(status_dot("Camera / Source", camera_ok), unsafe_allow_html=True)
        c3.markdown(status_dot("Compute", True, get_gpu_status()), unsafe_allow_html=True)
        cpu = get_cpu_load()
        c4.markdown(status_dot("System Health", True, f"CPU {cpu:.0f}%" if cpu is not None else "n/a"),
                    unsafe_allow_html=True)


def render_metrics(analysis, fps: float, avg_fps: float, processing_ms: float):
    hist = st.session_state.history
    people_series = [h["people"] for h in hist] if hist else [analysis.person_count]
    avg_people = round(sum(people_series) / len(people_series), 1)
    st.session_state.peak_people = max(st.session_state.peak_people, analysis.person_count)
    breakdown = analysis.risk_breakdown
    density_score = breakdown.density if breakdown else 0.0
    motion_score = breakdown.motion if breakdown else 0.0

    prediction = st.session_state.predictor.update(analysis.risk_score)

    with metrics_row1:
        c = st.columns(6)
        metric_card(c[0], "Current People", str(analysis.person_count))
        metric_card(c[1], "Average People", str(avg_people))
        metric_card(c[2], "Maximum People", str(st.session_state.peak_people))
        metric_card(c[3], "Density Score", f"{density_score:.1f}/35")
        metric_card(c[4], "Motion Score", f"{motion_score:.1f}/25")
        metric_card(c[5], "Risk Score", f"{analysis.risk_score:.1f}/100",
                    sub=f"{ALERT_EMOJI.get(analysis.risk_level,'')} {analysis.risk_level}")

    with metrics_row2:
        c = st.columns(6)
        metric_card(c[0], "Predicted Risk", f"{prediction.predicted_risk:.1f}/100",
                    sub=f"{prediction.horizon_seconds:.0f}s ahead \u2022 {prediction.confidence:.0f}% conf.")
        metric_card(c[1], "FPS", f"{fps:.1f}")
        metric_card(c[2], "Average FPS", f"{avg_fps:.1f}")
        metric_card(c[3], "Inference Time", f"{analysis.inference_time_ms:.1f} ms")
        metric_card(c[4], "Processing Time", f"{processing_ms:.1f} ms")
        metric_card(c[5], "Frames Processed", str(st.session_state.frames_processed))

    return prediction


def render_zone_panel(analysis) -> None:
    with zone_placeholder.container():
        st.markdown("**\U0001F9ED Zone Analysis**")
        if analysis.zone_grid:
            for row in analysis.zone_grid:
                cols = st.columns(len(row))
                for cell, c in zip(row, cols):
                    color = LEVEL_COLOR_HEX.get(cell.level, "#334155")
                    c.markdown(
                        f'<div class="cv-zone-cell" style="background:{color}22;border:1px solid {color};">'
                        f'<b>{cell.people}</b> ppl<br/>{cell.risk_pct:.0f}% risk<br/>'
                        f'<span style="color:{color}">{cell.level}</span></div>',
                        unsafe_allow_html=True,
                    )


def render_motion_panel(analysis) -> None:
    with motion_placeholder.container():
        st.markdown("**\U0001F300 Motion Analysis**")
        st.metric("Avg. crowd direction", f"{analysis.flow_direction_deg:.0f}\u00B0")
        st.metric("Movement magnitude", f"{analysis.flow_magnitude:.2f}")
        st.progress(min(analysis.direction_consistency, 1.0),
                    text=f"Direction consistency: {analysis.direction_consistency * 100:.0f}%")


def render_prediction_panel(prediction) -> None:
    with predict_placeholder.container():
        st.markdown("**\U0001F52E Predictive Warning**")
        st.write(f"Current risk: **{prediction.current_risk:.0f}%**")
        st.write(f"Predicted risk ({prediction.horizon_seconds:.0f}s): **{prediction.predicted_risk:.0f}%**")
        st.progress(min(prediction.predicted_risk / 100.0, 1.0),
                    text=f"Confidence: {prediction.confidence:.0f}%")
        st.caption(prediction.message)


def render_risk_gauge(analysis) -> None:
    with gauge_placeholder.container():
        color = GAUGE_COLOR.get(analysis.risk_level, "#64748b")
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=analysis.risk_score,
            number={"suffix": " / 100", "font": {"color": "#f8fafc", "size": 34}},
            delta={"reference": st.session_state.get("_prev_gauge_value", analysis.risk_score),
                   "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#22c55e"}},
            title={"text": f"Current Risk \u2014 {analysis.risk_level}", "font": {"color": color, "size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "#0f1420",
                "borderwidth": 1,
                "bordercolor": "#1f2937",
                "steps": [
                    {"range": [0, 30], "color": "#052e14"},
                    {"range": [30, 55], "color": "#3f2e05"},
                    {"range": [55, 78], "color": "#3f1f05"},
                    {"range": [78, 100], "color": "#3f0d0d"},
                ],
                "threshold": {"line": {"color": "#ef4444", "width": 3}, "thickness": 0.9, "value": 78},
            },
        ))
        fig.update_layout(
            height=230, margin=dict(l=20, r=20, t=50, b=10),
            paper_bgcolor="#0f1420", font=dict(color="#94a3b8"),
            transition={"duration": 400, "easing": "cubic-in-out"},
        )
        st.plotly_chart(fig, use_container_width=True,
                         key=f"gauge_{st.session_state.frames_processed}")
        st.session_state["_prev_gauge_value"] = analysis.risk_score


def render_explainability(analysis, prediction) -> None:
    with explain_placeholder.container():
        breakdown = analysis.risk_breakdown
        if breakdown is None:
            st.caption("Explainability data becomes available once the risk engine has enough history.")
            return

        contributions = {
            "Density Contribution": breakdown.density,
            "Motion Contribution": breakdown.motion,
            "Acceleration Contribution": breakdown.acceleration,
            "Congestion Contribution": breakdown.zone_congestion + breakdown.growth_rate,
            "Prediction Contribution": max(prediction.predicted_risk - analysis.risk_score, 0.0) if prediction else 0.0,
        }
        total_for_pct = sum(contributions.values()) or 1.0

        cols = st.columns(len(contributions) + 1)
        for col, (label, value) in zip(cols[:-1], contributions.items()):
            pct = value / total_for_pct * 100
            col.markdown(
                f"""<div class="cv-card"><div class="cv-label">{label}</div>
                <div class="cv-value" style="font-size:20px;">{pct:.0f}%</div>
                <div class="cv-sub">{value:.1f} pts</div></div>""",
                unsafe_allow_html=True,
            )
        color = GAUGE_COLOR.get(analysis.risk_level, "#64748b")
        cols[-1].markdown(
            f"""<div class="cv-card" style="border-color:{color};"><div class="cv-label">Final Risk</div>
            <div class="cv-value" style="color:{color};font-size:20px;">{analysis.risk_score:.1f}/100</div>
            <div class="cv-sub">{analysis.risk_level}</div></div>""",
            unsafe_allow_html=True,
        )


def render_stats_panel() -> None:
    with stats_placeholder.container():
        hist = list(st.session_state.history)
        people_series = [h["people"] for h in hist] or [0]
        density_series = [h["density"] for h in hist] or [0.0]
        risk_series = [h["risk"] for h in hist] or [0.0]
        total_time_s = sum(1.0 / h["fps"] for h in hist if h.get("fps", 0) > 0)

        c = st.columns(5)
        metric_card(c[0], "Current People", str(people_series[-1]))
        metric_card(c[1], "Maximum People", str(st.session_state.peak_people))
        metric_card(c[2], "Average People", f"{sum(people_series) / len(people_series):.1f}")
        metric_card(c[3], "Current Density", f"{density_series[-1]:.1f}")
        metric_card(c[4], "Maximum Density", f"{max(density_series):.1f}")

        c = st.columns(5)
        metric_card(c[0], "Current Risk", f"{risk_series[-1]:.1f}")
        metric_card(c[1], "Maximum Risk", f"{st.session_state.peak_risk:.1f}")
        metric_card(c[2], "Alerts Generated", str(st.session_state.alerts_generated))
        metric_card(c[3], "Frames Processed", str(st.session_state.frames_processed))
        metric_card(c[4], "Processing Time", f"{total_time_s:.1f}s")


def render_video_progress(frame_idx: int, total_frames: int, elapsed_s: float) -> None:
    with progress_placeholder.container():
        if total_frames > 0:
            pct = min(frame_idx / total_frames, 1.0)
            rate = frame_idx / elapsed_s if elapsed_s > 0 else 0.0
            remaining_frames = max(total_frames - frame_idx, 0)
            eta_s = remaining_frames / rate if rate > 0 else 0.0
            st.progress(pct, text=f"Processing video: frame {frame_idx}/{total_frames} "
                                    f"({pct * 100:.0f}%) \u2022 ETA {eta_s:.0f}s")
        else:
            st.caption(f"\U0001F534 Live source \u2014 {frame_idx} frames processed "
                       f"\u2022 {elapsed_s:.0f}s elapsed")


def render_rule_metrics(analysis, result, active_rule: Rule) -> None:
    st.session_state.peak_people = max(st.session_state.peak_people, analysis.person_count)
    with metrics_row1:
        c = st.columns(4)
        metric_card(c[0], "Monitoring Mode", active_rule.name)
        metric_card(c[1], "People Detected", str(analysis.person_count))
        metric_card(c[2], "Rule Value", f"{result.value:.2f}")
        status = "\U0001F534 VIOLATION" if result.triggered else "\U0001F7E2 OK"
        metric_card(c[3], "Status", status, sub=result.message)


def render_rule_chart(frame_idx: int = 0) -> None:
    hist = list(st.session_state.rule_history)
    if not hist:
        return
    df = pd.DataFrame(hist)
    with charts_placeholder.container():
        cols = st.columns(2)
        specs = [("people", "People vs Time", "#38bdf8"), ("rule_value", "Rule Value vs Time", "#ef4444")]
        for i, (key, title, color) in enumerate(specs):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["frame"], y=df[key], mode="lines", line=dict(color=color, width=2)))
            fig.update_layout(
                title=title, height=240, margin=dict(l=10, r=10, t=35, b=10),
                paper_bgcolor="#0f1420", plot_bgcolor="#0f1420",
                font=dict(color="#94a3b8", size=11),
                xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#1f2937"),
            )
            cols[i % 2].plotly_chart(fig, use_container_width=True, key=f"rule_chart_{key}_{frame_idx}")


def render_charts(frame_idx: int = 0) -> None:
    hist = list(st.session_state.history)
    if not hist:
        return
    df = pd.DataFrame(hist)
    with charts_placeholder.container():
        cols = st.columns(3)
        specs = [
            ("risk", "Risk vs Time", "#ef4444"), ("people", "People vs Time", "#38bdf8"),
            ("density", "Density vs Time", "#f97316"), ("motion", "Motion vs Time", "#a78bfa"),
            ("fps", "FPS vs Time", "#22c55e"),
        ]
        for i, (key, title, color) in enumerate(specs):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["frame"], y=df[key], mode="lines", line=dict(color=color, width=2)))
            fig.update_layout(
                title=title, height=220, margin=dict(l=10, r=10, t=35, b=10),
                paper_bgcolor="#0f1420", plot_bgcolor="#0f1420",
                font=dict(color="#94a3b8", size=11),
                xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#1f2937"),
            )
            cols[i % 3].plotly_chart(fig, use_container_width=True, key=f"chart_{key}_{i}_{frame_idx}")


def render_alerts() -> None:
    with alert_placeholder.container():
        if st.session_state.alert_log:
            latest = st.session_state.alert_log[-1]
            if latest["level"] == "CRITICAL":
                st.markdown(f'<div class="cv-banner-critical">\U0001F6A8 CRITICAL: {latest["message"]}</div>',
                             unsafe_allow_html=True)
                if sound_enabled:
                    play_alert_sound()
            for a in reversed(st.session_state.alert_log[-10:]):
                color = LEVEL_COLOR_HEX.get(a["level"], "#64748b")
                st.markdown(
                    f'<div class="cv-alert-row" style="background:{color}18;border:1px solid {color};">'
                    f'{ALERT_EMOJI.get(a["level"],"")} [{a["time"]}] <b>{a["level"]}</b> — {a["message"]}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No alerts yet.")


def render_snapshot_gallery() -> None:
    with snapshot_gallery_placeholder.container():
        if st.session_state.snapshot_log:
            cols = st.columns(6)
            for i, item in enumerate(reversed(st.session_state.snapshot_log[-6:])):
                with cols[i % 6]:
                    st.image(item["path"], caption=f'{item["ts"]} \u2022 {item["count"]}p \u2022 {item["level"]}',
                              use_container_width=True)
        else:
            st.caption("No snapshots captured yet.")


def _zip_dir_bytes(directory: str) -> Optional[bytes]:
    if not os.path.isdir(directory) or not os.listdir(directory):
        return None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in os.listdir(directory):
            fpath = os.path.join(directory, fname)
            if os.path.isfile(fpath):
                zf.write(fpath, arcname=fname)
    return buf.getvalue()


def _build_export_payload() -> dict:
    payload: dict = {}
    csv_path = st.session_state.event_logger.csv_path
    payload["csv_bytes"] = open(csv_path, "rb").read() if os.path.exists(csv_path) else None

    is_cv_mode = st.session_state.get("monitoring_mode", "crowdvision") == "crowdvision"
    hist = list(st.session_state.history) if is_cv_mode else list(st.session_state.rule_history)
    payload["report_bytes"] = None

    if hist and is_cv_mode:
        peak_risk_val = max(h["risk"] for h in hist)
        if peak_risk_val >= 78:
            recommendation = "CRITICAL risk observed. Immediate action recommended."
        elif peak_risk_val >= 55:
            recommendation = "HIGH risk observed. Increase vigilance."
        elif peak_risk_val >= 30:
            recommendation = "MEDIUM risk observed. Standby monitoring."
        else:
            recommendation = "Risk remains LOW."
        
        report_stats = {
            "Frames processed": st.session_state.frames_processed,
            "Average people count": round(sum(h["people"] for h in hist) / len(hist), 2),
            "Maximum people count": st.session_state.peak_people,
            "Peak risk score": peak_risk_val,
            "Average risk score": round(sum(h["risk"] for h in hist) / len(hist), 2),
            "Alerts generated": st.session_state.alerts_generated,
            "Recommendations": recommendation,
        }
        report_path = os.path.join(OUTPUT_DIR, "report.txt")
        try:
            st.session_state.event_logger.write_report(report_path, report_stats)
            payload["report_bytes"] = open(report_path, "rb").read()
        except OSError as exc:
            logger.warning("Could not write/read report.txt: %s", exc)
            
    elif hist:
        mode_name = MODE_LABELS.get(st.session_state.monitoring_mode, st.session_state.monitoring_mode)
        report_stats = {
            "Monitoring mode": mode_name,
            "Frames processed": st.session_state.frames_processed,
            "Average people count": round(sum(h["people"] for h in hist) / len(hist), 2),
            "Maximum people count": st.session_state.peak_people,
            "Alerts generated": st.session_state.alerts_generated,
            "Recommendations": "Review session data logs.",
        }
        report_path = os.path.join(OUTPUT_DIR, "report.txt")
        try:
            st.session_state.event_logger.write_report(report_path, report_stats)
            payload["report_bytes"] = open(report_path, "rb").read()
        except OSError as exc:
            logger.warning("Could not write/read report.txt: %s", exc)

    video_path = st.session_state.video_writer_path
    payload["video_bytes"] = open(video_path, "rb").read() if video_path and os.path.exists(video_path) else None
    payload["snapshots_zip"] = _zip_dir_bytes(SNAPSHOT_DIR)
    payload["events_zip"] = _zip_dir_bytes(st.session_state.event_logger.snapshot_dir)
    payload["events_count"] = len(st.session_state.event_logger.saved_events)
    payload["screenshots_count"] = len(st.session_state.screenshot_log)
    return payload


def render_export(tick: int) -> None:
    should_rebuild = (
        tick - st.session_state._export_cache_tick >= EXPORT_REFRESH_EVERY
        or not st.session_state._export_cache
    )
    if should_rebuild:
        try:
            st.session_state._export_cache = _build_export_payload()
            st.session_state._export_cache_tick = tick
        except OSError as exc:
            logger.warning("Export panel rebuild failed: %s", exc)

    payload = st.session_state._export_cache
    if not payload:
        return

    with export_placeholder.container():
        c1, c2, c3, c4, c5 = st.columns(5)

        if payload.get("csv_bytes"):
            c1.download_button("\U0001F4C4 Download CSV log", data=payload["csv_bytes"],
                                file_name="risk_log.csv", mime="text/csv", key=f"download_csv_{tick}",
                                use_container_width=True)
        else:
            c1.button("\U0001F4C4 Download CSV log", disabled=True, use_container_width=True, key=f"no_csv_{tick}")

        if payload.get("report_bytes"):
            c2.download_button("\U0001F4DD Download TXT report", data=payload["report_bytes"],
                                file_name="report.txt", key=f"download_report_{tick}",
                                use_container_width=True)
        else:
            c2.button("\U0001F4DD Download TXT report", disabled=True, use_container_width=True, key=f"no_report_{tick}")

        if payload.get("video_bytes"):
            c3.download_button("\U0001F3AC Download annotated video", data=payload["video_bytes"],
                                file_name="annotated_output.mp4", mime="video/mp4",
                                key=f"download_video_{tick}", use_container_width=True)
        else:
            c3.button("\U0001F3AC Download annotated video", disabled=True, use_container_width=True, key=f"no_video_{tick}")

        if payload.get("snapshots_zip"):
            c4.download_button("\U0001F4F8 Download snapshots (.zip)", data=payload["snapshots_zip"],
                                file_name="snapshots.zip", key=f"download_snapshots_{tick}",
                                use_container_width=True)
        else:
            c4.button("\U0001F4F8 Download snapshots (.zip)", disabled=True, use_container_width=True, key=f"no_snapshots_{tick}")

        if payload.get("events_zip"):
            c5.download_button("\u26A0\uFE0F Download critical events (.zip)", data=payload["events_zip"],
                                file_name="critical_events.zip", key=f"download_events_{tick}",
                                use_container_width=True)
        else:
            c5.button("\u26A0\uFE0F Download critical events (.zip)", disabled=True, use_container_width=True, key=f"no_events_{tick}")

        st.caption(f"Critical event snapshots saved to `critical_events/` ({payload.get('events_count', 0)})")


# --------------------------------------------------------------------------- #
# Main processing loop
# --------------------------------------------------------------------------- #
if st.session_state.running:
    if video_path is None:
        st.warning("Please upload a video first (or choose Webcam).")
        st.session_state.running = False
    else:
        try:
            if not st.session_state.get("_detector_warm", False):
                loading_placeholder = st.empty()
                loading_bar = st.progress(0)
                for pct, msg in ((15, "Loading YOLO..."), (60, "Loading Dashboard..."), (100, "Loading Complete.")):
                    loading_placeholder.info(f"\u23F3 {msg}")
                    loading_bar.progress(pct)
                    if pct == 15:
                        detector = load_detector(conf_thresh)
                    time.sleep(0.15)
                loading_placeholder.empty()
                loading_bar.empty()
                st.session_state["_detector_warm"] = True
            else:
                detector = load_detector(conf_thresh)
            model_ok = True
        except ImportError as e:
            st.error(str(e))
            st.stop()

        cap = cv2.VideoCapture(video_path)
        camera_ok = cap.isOpened()
        render_status_row(model_ok, camera_ok)

        if not camera_ok:
            st.error("Could not open video source.")
            st.session_state.running = False
            cap.release()
        else:
            try:
                if record_output and st.session_state.video_writer is None:
                    out_path = os.path.join(OUTPUT_DIR, "annotated_output.mp4")
                    st.session_state.video_writer = cv2.VideoWriter(
                        out_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (resize_w, resize_h))
                    st.session_state.video_writer_path = out_path

                prev_gray = None
                frame_idx = 0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if video_path != 0 else 0
                loop_start_t = time.perf_counter()
                screenshot_pending = capture_screenshot

                while cap.isOpened() and st.session_state.running:
                    loop_t0 = time.perf_counter()
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_idx += 1
                    if frame_idx % frame_skip != 0:
                        continue

                    frame = cv2.resize(frame, (resize_w, resize_h))
                    h, w = frame.shape[:2]

                    if is_crowdvision:
                        analysis, prev_gray = analyze_frame(
                            frame, detector, prev_gray,
                            risk_engine=st.session_state.risk_engine, tracker=st.session_state.tracker,
                        )
                    else:
                        analysis, prev_gray = analyze_frame(frame, detector, prev_gray)

                    annotated = draw_overlay(
                        frame, analysis, heatmap_opacity=heatmap_opacity,
                        show_trails=show_trails, trails=st.session_state.tracker.trails,
                        show_flow_vectors=show_flow_vectors, show_zone_grid=show_zone_grid,
                    )

                    if st.session_state.video_writer is not None:
                        st.session_state.video_writer.write(annotated)

                    st.session_state.frames_processed += 1
                    frame_time_ms = (time.perf_counter() - loop_t0) * 1000.0
                    fps = 1000.0 / frame_time_ms if frame_time_ms > 0 else 0.0
                    st.session_state.fps_samples.append(fps)
                    avg_fps = sum(st.session_state.fps_samples) / len(st.session_state.fps_samples)

                    if is_crowdvision:
                        frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                                  channels="RGB", use_container_width=True)

                        breakdown = analysis.risk_breakdown
                        st.session_state.history.append({
                            "frame": frame_idx, "people": analysis.person_count,
                            "risk": analysis.risk_score, "density": breakdown.density if breakdown else 0.0,
                            "motion": breakdown.motion if breakdown else 0.0, "fps": round(fps, 1),
                        })

                        st.session_state.peak_risk = max(st.session_state.peak_risk, analysis.risk_score)

                        prediction = render_metrics(analysis, fps, avg_fps, frame_time_ms)
                        render_risk_gauge(analysis)
                        render_zone_panel(analysis)
                        render_motion_panel(analysis)
                        render_prediction_panel(prediction)
                        render_charts(frame_idx)
                        render_explainability(analysis, prediction)
                        render_stats_panel()
                        render_video_progress(frame_idx, total_frames, time.perf_counter() - loop_start_t)

                        st.session_state.event_logger.log_row(
                            frame_idx=frame_idx, people_count=analysis.person_count,
                            density_score=breakdown.density if breakdown else 0.0,
                            motion_score=breakdown.motion if breakdown else 0.0,
                            risk_score=analysis.risk_score, risk_level=analysis.risk_level,
                            alert=analysis.risk_level in ("HIGH", "CRITICAL"), fps=fps,
                            inference_time_ms=analysis.inference_time_ms,
                        )

                        st.session_state.event_logger.maybe_save_event(
                            annotated, analysis.risk_level, analysis.risk_score, analysis.person_count)

                        now = time.time()
                        should_capture = snapshot_enabled and analysis.person_count >= snapshot_people_threshold
                        cooldown_ok = (now - st.session_state.last_snapshot_time) >= snapshot_cooldown
                        if (should_capture and cooldown_ok) or force_snapshot:
                            ts = time.strftime("%Y%m%d_%H%M%S")
                            fname = os.path.join(SNAPSHOT_DIR, f"crowd_{ts}_{analysis.person_count}ppl.jpg")
                            if cv2.imwrite(fname, annotated):
                                st.session_state.last_snapshot_time = now
                                st.session_state.snapshot_log.append({
                                    "path": fname, "ts": ts, "count": analysis.person_count,
                                    "level": analysis.risk_level,
                                })
                                st.session_state.snapshot_log = st.session_state.snapshot_log[-12:]
                                st.toast(f"\U0001F4F8 Snapshot saved ({analysis.person_count} people)")
                            force_snapshot = False

                        if ALERT_ORDER[analysis.risk_level] >= ALERT_ORDER[alert_threshold]:
                            st.session_state.alert_log.append({
                                "time": time.strftime("%H:%M:%S"), "level": analysis.risk_level,
                                "message": f"{analysis.person_count} people, risk {analysis.risk_score}/100",
                            })
                            st.session_state.alert_log = st.session_state.alert_log[-50:]
                            st.session_state.alerts_generated += 1
                            st.session_state.event_logger.record_alert(
                                analysis.risk_level, f"{analysis.person_count} people, risk {analysis.risk_score}/100")

                        if screenshot_pending:
                            screenshot_pending = False
                            ts = time.strftime("%Y%m%d_%H%M%S")
                            heatmap_only = draw_overlay(frame, analysis, heatmap_opacity=0.6, show_zone_grid=False, alert_banner=False)
                            zone_only = draw_overlay(frame, analysis, heatmap_opacity=0.0, show_zone_grid=True, alert_banner=False)
                            shots = {"dashboard": annotated, "heatmap": heatmap_only, "zone_grid": zone_only}
                            if analysis.risk_level in ("HIGH", "CRITICAL"):
                                shots["critical_alert"] = annotated
                            for tag, img in shots.items():
                                path = os.path.join(SCREENSHOT_DIR, f"{tag}_{ts}.jpg")
                                cv2.imwrite(path, img)
                                st.session_state.screenshot_log.append(path)
                            st.toast(f"\U0001F4F7 {len(shots)} screenshots saved!")

                    else:
                        zone = None
                        if not use_full_frame:
                            zone = Zone.rectangle(
                                int(w * zx1 / 100), int(h * zy1 / 100),
                                int(w * zx2 / 100), int(h * zy2 / 100), name="Zone",
                            )
                        active_rule.zone = zone

                        tracks = st.session_state.rule_tracker.update(analysis.centroids)
                        faces = detect_faces(frame) if active_rule.rule_type == "face_count" else []
                        result = evaluate_rule(
                            active_rule, risk_score=analysis.risk_score, centroids=analysis.centroids,
                            tracks=tracks, flow_magnitude=analysis.flow_magnitude, faces=faces,
                        )

                        if zone is not None:
                            annotated = zone.draw(annotated)
                        for (fx1, fy1, fx2, fy2) in faces:
                            cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (255, 0, 255), 2)
                        status_color = (0, 0, 255) if result.triggered else (0, 200, 0)
                        status_text = "VIOLATION" if result.triggered else "OK"
                        cv2.rectangle(annotated, (0, h - 35), (w, h), (30, 30, 30), -1)
                        cv2.putText(annotated, f"{active_rule.name}: {status_text}", (10, h - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

                        frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                                  channels="RGB", use_container_width=True)

                        render_rule_metrics(analysis, result, active_rule)
                        st.session_state.rule_history.append({
                            "frame": frame_idx, "people": analysis.person_count, "rule_value": result.value,
                        })
                        render_rule_chart(frame_idx)
                        render_video_progress(frame_idx, total_frames, time.perf_counter() - loop_start_t)

                        st.session_state.event_logger.log_row(
                            frame_idx=frame_idx, people_count=analysis.person_count,
                            density_score=0.0, motion_score=analysis.flow_magnitude,
                            risk_score=result.value, risk_level=status_text,
                            alert=result.triggered, fps=fps, inference_time_ms=analysis.inference_time_ms,
                        )

                        now = time.time()
                        should_capture = snapshot_enabled and analysis.person_count >= snapshot_people_threshold
                        cooldown_ok = (now - st.session_state.last_snapshot_time) >= snapshot_cooldown
                        if (should_capture and cooldown_ok) or force_snapshot:
                            ts = time.strftime("%Y%m%d_%H%M%S")
                            fname = os.path.join(SNAPSHOT_DIR, f"crowd_{ts}_{analysis.person_count}ppl.jpg")
                            if cv2.imwrite(fname, annotated):
                                st.session_state.last_snapshot_time = now
                                st.session_state.snapshot_log.append({
                                    "path": fname, "ts": ts, "count": analysis.person_count,
                                    "level": active_rule.name,
                                })
                                st.session_state.snapshot_log = st.session_state.snapshot_log[-12:]
                                st.toast(f"\U0001F4F8 Snapshot saved ({analysis.person_count} people)")
                            force_snapshot = False

                        if result.triggered:
                            st.session_state.alert_log.append({
                                "time": time.strftime("%H:%M:%S"), "level": "VIOLATION",
                                "message": f"{active_rule.name} \u2014 {result.message}",
                            })
                            st.session_state.alert_log = st.session_state.alert_log[-50:]
                            st.session_state.alerts_generated += 1
                            st.session_state.event_logger.record_alert("VIOLATION", f"{active_rule.name} \u2014 {result.message}")

                    render_alerts()
                    render_snapshot_gallery()
                    render_export(st.session_state.frames_processed)

            finally:
                cap.release()
                if st.session_state.video_writer is not None:
                    st.session_state.video_writer.release()
                    st.session_state.video_writer = None
                temp_path = st.session_state.get("_temp_video_path")
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError as exc:
                        logger.warning("Could not remove temp upload file %s: %s", temp_path, exc)
                    st.session_state._temp_video_path = None

            st.session_state.running = False
            st.info("Video finished / stopped.")
else:
    render_status_row(model_ok=os.path.exists(os.path.join(BASE_DIR, "yolov8n.pt")), camera_ok=False)
    if is_crowdvision:
        st.info("Upload a video (or select Webcam) in the sidebar, then click **Start Analysis**.")
    else:
        st.info(f"Mode: **{active_rule.name}**. Upload a video (or select Webcam) in the sidebar, then click **Start Analysis**.")
        
    if source_type == "Webcam":
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (resize_w, resize_h))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame, caption="Live Webcam Preview", use_container_width=True)
            else:
                frame_placeholder.image(np.zeros((resize_h, resize_w, 3), dtype=np.uint8), caption="Unable to read webcam", use_container_width=True)
            cap.release()
        else:
            frame_placeholder.image(np.zeros((resize_h, resize_w, 3), dtype=np.uint8), caption="Webcam not available", use_container_width=True)
    else:
        frame_placeholder.image(np.zeros((resize_h, resize_w, 3), dtype=np.uint8), caption="Waiting for feed...", use_container_width=True)
        
    if is_crowdvision:
        with gauge_placeholder.container():
            st.markdown("**\U0001F6A6 Risk Gauge** — start analysis to populate")
        with zone_placeholder.container():
            st.markdown("**\U0001F9ED Zone Analysis** — start analysis to populate")
        with motion_placeholder.container():
            st.markdown("**\U0001F300 Motion Analysis** — start analysis to populate")
        with predict_placeholder.container():
            st.markdown("**\U0001F52E Predictive Warning** — start analysis to populate")
        with explain_placeholder.container():
            st.markdown("**\U0001F9E0 Explainable AI** — start analysis to populate")
        with stats_placeholder.container():
            st.markdown("**\U0001F4CA Project Statistics** — start analysis to populate")
    else:
        with metrics_row1:
            st.markdown(f"**\U0001F6E1\uFE0F {active_rule.name}** — start analysis to populate")
            
    render_alerts()
    render_snapshot_gallery()
    render_export(st.session_state.frames_processed)