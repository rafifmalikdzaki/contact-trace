"""Server-side annotated H.264 MP4 renderer with Voronoi mesh, ByteTrack, and Tactical HUD."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import supervision as sv

from .contact_tracer import ContactTracer
from .detector import SotaPersonDetector
from .geometry import (
    Calibration,
    apply_homography,
    build_homography,
    classify_proxemic_zone,
    compute_clipped_voronoi_cells,
)


def render_annotated_mp4(
    input_path: Path,
    output_path: Path,
    detector: SotaPersonDetector,
    calibration: Calibration,
    confidence: float = 0.35,
    distance_threshold_m: float = 2.0,
    max_voronoi_radius_m: float = 3.6,
    sample_fps: float = 8.0,
    max_frames: int = 120,
    tile_mode: str = "off",
) -> Dict[str, object]:
    """Processes video with SOTA detector + ByteTrack + Voronoi HUD and exports H.264 MP4."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not decode video: {input_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 768)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 576)
    stride = max(1, int(round(src_fps / max(1.0, min(15.0, sample_fps)))))
    out_fps = max(1.0, src_fps / stride)
    dt_sec = 1.0 / out_fps

    h_fwd, h_inv = build_homography(calibration)
    byte_tracker = sv.ByteTrack(frame_rate=int(round(out_fps)))
    tracer = ContactTracer(distance_threshold_m=distance_threshold_m)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as raw_tmp:
        raw_path = Path(raw_tmp.name)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_path), fourcc, out_fps, (width, height))

    processed = 0
    frame_idx = 0
    focus_id: int | None = None

    while processed < max_frames:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        dets, _ = detector.detect(rgb, confidence=confidence, tile_mode=tile_mode)

        if dets:
            xyxy = np.array(
                [[d.xmin * width, d.ymin * height, d.xmax * width, d.ymax * height] for d in dets],
                dtype=np.float32,
            )
            confs = np.array([d.score for d in dets], dtype=np.float32)
            cids = np.zeros(len(dets), dtype=int)
            sv_dets = sv.Detections(xyxy=xyxy, confidence=confs, class_id=cids)
            tracked = byte_tracker.update_with_detections(sv_dets)
        else:
            tracked = sv.Detections.empty()

        track_ids: List[int] = []
        foot_norm: List[List[float]] = []
        foot_px: Dict[int, Tuple[int, int]] = {}

        if tracked.tracker_id is not None and len(tracked.xyxy) > 0:
            for box, tid in zip(tracked.xyxy, tracked.tracker_id):
                tid_int = int(tid)
                fx = float((box[0] + box[2]) * 0.5)
                fy = float(box[3])
                track_ids.append(tid_int)
                foot_norm.append([fx / width, fy / height])
                foot_px[tid_int] = (int(round(fx)), int(round(fy)))

        canvas = frame_bgr.copy()
        overlay = frame_bgr.copy()

        cells = []
        if track_ids:
            world_pts = apply_homography(h_fwd, np.array(foot_norm, dtype=np.float64))
            tracer.step(
                [(track_ids[i], float(world_pts[i, 0]), float(world_pts[i, 1])) for i in range(len(track_ids))],
                dt_sec,
            )
            cells = compute_clipped_voronoi_cells(
                track_ids=track_ids,
                world_points=world_pts,
                h_inv=h_inv,
                width_m=calibration.width_meters,
                height_m=calibration.height_meters,
                max_radius_m=max_voronoi_radius_m,
            )

            if focus_id is None or focus_id not in track_ids:
                focus_id = track_ids[0]

            chain = tracer.trace_index_case(focus_id)
            first_set = set(chain["first_degree"])
            second_set = set(chain["second_degree"])

            # Draw Voronoi polygons with alpha blend
            for cell in cells:
                if len(cell.image_polygon) < 3:
                    continue
                pts = np.array(
                    [[int(round(p[0] * width)), int(round(p[1] * height))] for p in cell.image_polygon],
                    dtype=np.int32,
                )
                if cell.track_id == focus_id:
                    cv2.fillPoly(overlay, [pts], (72, 85, 232))  # BGR coral-red
                    cv2.polylines(canvas, [pts], True, (86, 98, 239), 2, cv2.LINE_AA)
                elif cell.track_id in first_set:
                    cv2.fillPoly(overlay, [pts], (11, 158, 245))  # BGR amber
                    cv2.polylines(canvas, [pts], True, (11, 158, 245), 1, cv2.LINE_AA)
                elif cell.track_id in second_set:
                    cv2.fillPoly(overlay, [pts], (4, 138, 202))
                    cv2.polylines(canvas, [pts], True, (8, 179, 234), 1, cv2.LINE_AA)
                else:
                    cv2.polylines(canvas, [pts], True, (220, 225, 230), 1, cv2.LINE_AA)

            cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)

            # Draw active contact lines without redundant O(E log E) sorting
            active_recs = tracer.active_records()
            bg_drawn = 0
            for rec in active_recs:
                a_pt = foot_px.get(rec.a_id)
                b_pt = foot_px.get(rec.b_id)
                if not (a_pt and b_pt):
                    continue
                is_focus_edge = focus_id in (rec.a_id, rec.b_id)
                if not is_focus_edge:
                    if bg_drawn >= 120:
                        continue
                    bg_drawn += 1
                color = (68, 68, 239) if is_focus_edge else (11, 158, 245)
                cv2.line(canvas, a_pt, b_pt, color, 2 if is_focus_edge else 1, cv2.LINE_AA)

            # Draw labels (skip tiny sliver polygons < 0.05 m²)
            for cell in cells:
                if len(cell.image_polygon) < 3 or cell.area_sqm < 0.05:
                    continue
                cx = int(round(sum(p[0] for p in cell.image_polygon) / len(cell.image_polygon) * width))
                cy = int(round(sum(p[1] for p in cell.image_polygon) / len(cell.image_polygon) * height))
                color = (88, 101, 240) if cell.track_id == focus_id else (235, 238, 242)
                cv2.putText(canvas, f"#{cell.track_id:04d}", (cx - 22, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"#{cell.track_id:04d}", (cx - 22, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"{cell.area_sqm:.2f}m2", (cx - 22, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"{cell.area_sqm:.2f}m2", (cx - 22, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        # Draw Top-Left Tactical HUD
        n_pop = len(cells)
        avg_area = sum(c.area_sqm for c in cells) / n_pop if n_pop else 0.0
        focus_cell = next((c for c in cells if c.track_id == focus_id), None)
        focus_str = f"#{focus_cell.track_id:04d} {focus_cell.area_sqm:.2f}m2" if focus_cell else "#---- --.--m2"
        r_val = focus_cell.effective_radius_m if focus_cell else (math.sqrt(avg_area / math.pi) if avg_area > 0 else 0.0)
        zone = focus_cell.zone if focus_cell else classify_proxemic_zone(r_val * 2.0)
        active_contacts = len(tracer.active_records())
        bar_idx = min(10.0, (active_contacts / max(1, n_pop)) * 2.2 + max(0.0, (4.2 - avg_area) * 0.65)) if n_pop else 0.0

        hud_bg = canvas.copy()
        cv2.rectangle(hud_bg, (12, 10), (265, 112), (9, 10, 12), -1)
        cv2.addWeighted(hud_bg, 0.62, canvas, 0.38, 0, canvas)
        cv2.putText(canvas, focus_str, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (79, 90, 232), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"N {n_pop}  AVG {avg_area:.2f}m2", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"R {r_val:.2f}m  {zone}", (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"BAR {bar_idx:04.1f}  CONTACTS {active_contacts}", (20, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 205, 215), 1, cv2.LINE_AA)

        writer.write(canvas)
        processed += 1
        frame_idx += 1

    cap.release()
    writer.release()

    # Re-encode with libx264 for universal browser/QuickTime playback
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_path),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        raw_path.replace(output_path)
    else:
        raw_path.unlink(missing_ok=True)

    return {
        "framesRendered": processed,
        "model": detector.model_name,
        "contacts": len(tracer.export_records()),
    }
