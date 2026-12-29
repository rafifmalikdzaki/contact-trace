"""Offline GPU/CPU CLI for running SOTA pedestrian contact tracing on video files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .contact_tracer import ContactTracer
from .detector import DEFAULT_MODEL_KEY, DetectorManager, MODEL_REGISTRY
from .geometry import Calibration, apply_homography, build_homography


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Contact-Trace SOTA CLI (D-FINE / RT-DETRv2 / RF-DETR + Metric Contact Graph)"
    )
    parser.add_argument("video", type=Path, help="Input video file path")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), default=DEFAULT_MODEL_KEY)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--sample-fps", type=float, default=6.0)
    parser.add_argument("--width-m", type=float, default=18.0)
    parser.add_argument("--height-m", type=float, default=14.0)
    parser.add_argument("--distance-thresh", type=float, default=2.0)
    parser.add_argument("--report", type=Path, default=Path("contact-trace-report.json"))
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(src_fps / max(0.5, args.sample_fps))))

    detector = DetectorManager().get(args.model)
    cal = Calibration(
        image_points=((0.22, 0.14), (0.78, 0.14), (0.96, 0.92), (0.04, 0.92)),
        width_meters=args.width_m,
        height_meters=args.height_m,
    )
    h_fwd, _ = build_homography(cal)
    tracer = ContactTracer(distance_threshold_m=args.distance_thresh)

    frames_out = []
    frame_idx = 0
    dt_sec = stride / src_fps

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            dets, _ = detector.detect(rgb, confidence=args.confidence)
            if dets:
                foot_pts = np.array(
                    [[(d.xmin + d.xmax) * 0.5, d.ymax] for d in dets], dtype=np.float64
                )
                world_pts = apply_homography(h_fwd, foot_pts)
                tracer.step(
                    [(i + 1, float(world_pts[i, 0]), float(world_pts[i, 1])) for i in range(len(dets))],
                    dt_sec,
                )
            frames_out.append(
                {
                    "timeSec": round(frame_idx / src_fps, 3),
                    "detections": [d.to_dict() for d in dets],
                }
            )
        frame_idx += 1

    cap.release()
    payload = {
        "model": detector.model_name,
        "device": detector.device,
        "fps": src_fps,
        "sampledFrames": len(frames_out),
        "contacts": tracer.export_records(),
        "frames": frames_out,
    }
    args.report.write_text(json.dumps(payload, indent=2))
    print(f"Saved report ({len(frames_out)} sampled frames) -> {args.report}")


if __name__ == "__main__":
    main()
