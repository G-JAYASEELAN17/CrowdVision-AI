"""
cli_process_video.py
---------------------
Standalone CLI tool: reads an input video, runs the full CrowdVision AI
pipeline (detection + tracking + density + motion + the upgraded risk
engine) on every frame, and writes an annotated output video plus a
`risk_log.csv` event log.

Useful for:
- Quickly testing the pipeline without launching Streamlit
- Generating footage / logs for a demo video

Usage:
    python cli_process_video.py --input sample.mp4 --output annotated.mp4
"""

from __future__ import annotations

import argparse
import os
import time

import cv2

from crowd_analyzer import MovementTracker, PersonDetector, analyze_frame, draw_overlay
from event_logger import EventLogger
from risk_engine import RiskEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Process a crowd video and produce an annotated output.")
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument("--output", default="annotated_output.mp4", help="Path to save annotated video")
    parser.add_argument("--csv", default="risk_log.csv", help="Filename for the per-frame risk CSV")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--resize-width", type=int, default=960)
    parser.add_argument("--resize-height", type=int, default=540)
    args = parser.parse_args()

    detector = PersonDetector(model_path="yolov8n.pt", conf=args.conf)
    risk_engine = RiskEngine()
    tracker = MovementTracker()
    logger = EventLogger(base_dir=os.path.dirname(os.path.abspath(args.output)) or ".", csv_path=args.csv)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"Could not open input video: {args.input}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in,
        (args.resize_width, args.resize_height)
    )

    prev_gray = None
    frame_idx = 0
    max_risk = 0.0
    people_counts = []
    t_start = time.time()

    print(f"Processing '{args.input}' ...")
    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        frame = cv2.resize(frame, (args.resize_width, args.resize_height))

        analysis, prev_gray = analyze_frame(frame, detector, prev_gray, risk_engine=risk_engine, tracker=tracker)
        annotated = draw_overlay(frame, analysis, show_zone_grid=True)
        writer.write(annotated)

        frame_time = time.perf_counter() - t0
        fps = 1.0 / frame_time if frame_time > 0 else 0.0
        breakdown = analysis.risk_breakdown

        logger.log_row(
            frame_idx=frame_idx, people_count=analysis.person_count,
            density_score=breakdown.density if breakdown else 0.0,
            motion_score=breakdown.motion if breakdown else 0.0,
            risk_score=analysis.risk_score, risk_level=analysis.risk_level,
            alert=analysis.risk_level in ("HIGH", "CRITICAL"), fps=fps,
            inference_time_ms=analysis.inference_time_ms,
        )
        logger.maybe_save_event(annotated, analysis.risk_level, analysis.risk_score, analysis.person_count)

        max_risk = max(max_risk, analysis.risk_score)
        people_counts.append(analysis.person_count)

        if frame_idx % 30 == 0:
            print(f"  frame {frame_idx}: people={analysis.person_count} "
                  f"risk={analysis.risk_score} ({analysis.risk_level})")

    cap.release()
    writer.release()

    report_path = os.path.join(logger.base_dir, "report.txt")
    logger.write_report(report_path, stats={
        "Input video": args.input,
        "Frames processed": frame_idx,
        "Runtime (s)": round(time.time() - t_start, 1),
        "Average people count": round(sum(people_counts) / max(len(people_counts), 1), 2),
        "Maximum people count": max(people_counts) if people_counts else 0,
        "Peak risk score": max_risk,
    })

    print("\nDone.")
    print(f"  Annotated video : {args.output}")
    print(f"  Risk log CSV    : {logger.csv_path}")
    print(f"  Critical events : {logger.snapshot_dir} ({len(logger.saved_events)} saved)")
    print(f"  Report          : {report_path}")
    print(f"  Peak risk score : {max_risk}")


if __name__ == "__main__":
    main()
