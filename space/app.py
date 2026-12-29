"""FastAPI service for Hugging Face Spaces SOTA pedestrian detection, streaming analysis, and MP4 export."""

from __future__ import annotations

import asyncio
import io
import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.background import BackgroundTask

from engine.detector import DEFAULT_MODEL_KEY, DetectorManager
from engine.geometry import Calibration
from engine.renderer import render_annotated_mp4

_manager = DetectorManager(max_loaded=2)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm the default SOTA model so first request is instant
    _manager.get(DEFAULT_MODEL_KEY)
    yield


app = FastAPI(
    title="Contact-Trace SOTA Studio",
    version="3.0.0",
    description="Native Hugging Face Space streaming SOTA vision studio (WebSocket + Batched SAHI + MP4 export).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _parse_calibration(calibration_json: str | None) -> Calibration:
    if not calibration_json:
        return Calibration(
            image_points=((0.04, 0.31), (0.92, 0.24), (0.98, 0.84), (0.02, 0.45)),
            width_meters=22.0,
            height_meters=12.0,
        )
    data = json.loads(calibration_json)
    pts = tuple((float(p["x"]), float(p["y"])) for p in data["imagePoints"])
    return Calibration(
        image_points=pts,
        width_meters=float(data.get("widthMeters", 18.0)),
        height_meters=float(data.get("heightMeters", 14.0)),
    )


@app.get("/api/info")
def api_info() -> dict:
    return {
        "service": "Contact-Trace SOTA Studio",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
        "models": "/api/models",
        "frontend": "https://rafifmalikdzaki.github.io/contact-trace/",
    }


@app.get("/health")
def health() -> dict:
    loaded = _manager.loaded_keys()
    active_key = loaded[-1] if loaded else DEFAULT_MODEL_KEY
    model_name = _manager.get(active_key).model_name if loaded else "initializing"
    return {
        "status": "ok" if loaded else "initializing",
        "model": model_name,
        "defaultModel": DEFAULT_MODEL_KEY,
        "loadedModels": loaded,
        "device": _manager.device,
        "hardware": os.getenv("SPACE_HARDWARE", "cpu-basic"),
        "wsEndpoint": "/ws/stream",
        "version": "3.0.0",
        "models": _manager.list_models(),
    }


@app.get("/api/models")
def list_models() -> dict:
    return {
        "defaultModel": DEFAULT_MODEL_KEY,
        "device": _manager.device,
        "models": _manager.list_models(),
    }


@app.post("/api/analyze-frame")
async def analyze_frame(
    file: UploadFile = File(...),
    confidence: float = Form(0.35),
    model_key: str = Form(DEFAULT_MODEL_KEY),
    tiled: bool = Form(False),
    tile_mode: str = Form(""),
) -> dict:
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    detector = _manager.get(model_key)
    resolved_mode = tile_mode or ("2x2" if tiled else "off")
    dets, inf_ms = detector.detect(
        np.array(img), confidence=confidence, tiled=tiled, tile_mode=resolved_mode
    )
    return {
        "model": detector.model_name,
        "modelKey": detector.spec.key,
        "device": detector.device,
        "tiled": resolved_mode != "off",
        "tileMode": resolved_mode,
        "inferenceMs": round(inf_ms, 1),
        "count": len(dets),
        "detections": [d.to_dict() for d in dets],
    }


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    """Persistent low-latency WebSocket stream accepting binary JPEG frames and live config updates."""
    await websocket.accept()
    model_key = websocket.query_params.get("model_key", DEFAULT_MODEL_KEY)
    confidence = float(websocket.query_params.get("confidence", "0.30"))
    tile_mode = websocket.query_params.get("tile_mode", "off")
    seq = 0

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("text"):
                try:
                    cfg = json.loads(message["text"])
                    if "model_key" in cfg:
                        model_key = str(cfg["model_key"])
                    if "confidence" in cfg:
                        confidence = float(cfg["confidence"])
                    if "tile_mode" in cfg:
                        tile_mode = str(cfg["tile_mode"])
                    await websocket.send_json(
                        {
                            "type": "config_ack",
                            "modelKey": model_key,
                            "confidence": confidence,
                            "tileMode": tile_mode,
                        }
                    )
                except Exception:
                    pass
                continue

            raw_bytes = message.get("bytes")
            if not raw_bytes:
                continue

            seq += 1

            def _infer(data: bytes, mk: str, conf: float, tm: str):
                arr = np.frombuffer(data, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    return [], 0.0, mk
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                det = _manager.get(mk)
                out, ms = det.detect(rgb, confidence=conf, tile_mode=tm)
                return out, ms, det.model_name

            dets, inf_ms, model_name = await asyncio.to_thread(
                _infer, raw_bytes, model_key, confidence, tile_mode
            )
            await websocket.send_json(
                {
                    "type": "detections",
                    "seq": seq,
                    "model": model_name,
                    "inferenceMs": round(inf_ms, 1),
                    "count": len(dets),
                    "detections": [d.to_dict() for d in dets],
                }
            )
    except WebSocketDisconnect:
        return


@app.post("/api/analyze-video")
async def analyze_video(
    file: UploadFile = File(...),
    sample_fps: float = Form(6.0),
    confidence: float = Form(0.35),
    max_frames: int = Form(120),
    model_key: str = Form(DEFAULT_MODEL_KEY),
    tiled: bool = Form(False),
) -> dict:
    raw = await file.read()
    if len(raw) > 80 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video exceeds 80 MB limit")

    detector = _manager.get(model_key)
    suffix = os.path.splitext(file.filename or "clip.mp4")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(raw)
        tmp.flush()

        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Unable to decode video file")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(round(src_fps / max(0.5, min(15.0, sample_fps)))))

        frames = []
        idx = 0
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                dets, _ = detector.detect(rgb, confidence=confidence, tiled=tiled)
                frames.append(
                    {
                        "timeSec": round(idx / src_fps, 3),
                        "detections": [d.to_dict() for d in dets],
                    }
                )
            idx += 1

        cap.release()

    return {
        "fps": round(src_fps, 2),
        "totalFrames": total_frames,
        "sampledFrames": len(frames),
        "model": detector.model_name,
        "modelKey": detector.spec.key,
        "tiled": tiled,
        "frames": frames,
    }


@app.post("/api/analyze-video-stream")
async def analyze_video_stream(
    file: UploadFile = File(...),
    sample_fps: float = Form(6.0),
    confidence: float = Form(0.35),
    max_frames: int = Form(120),
    model_key: str = Form(DEFAULT_MODEL_KEY),
    tiled: bool = Form(False),
    tile_mode: str = Form(""),
) -> StreamingResponse:
    """Streams NDJSON frame-by-frame SOTA detections with real-time progress telemetry."""
    raw = await file.read()
    if len(raw) > 80 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video exceeds 80 MB limit")

    resolved_mode = tile_mode or ("2x2" if tiled else "off")
    suffix = os.path.splitext(file.filename or "clip.mp4")[1] or ".mp4"
    tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_file.write(raw)
    tmp_file.close()
    tmp_path = Path(tmp_file.name)

    def event_stream() -> Iterator[bytes]:
        try:
            mode_tag = (
                "SAHI 3x2 Ultra"
                if resolved_mode == "3x2"
                else "SAHI 2x2"
                if resolved_mode == "2x2"
                else "Standard"
            )
            yield (
                json.dumps({"type": "status", "message": f"Loading {model_key} ({mode_tag}) on {_manager.device.upper()}..."})
                + "\n"
            ).encode()

            detector = _manager.get(model_key)
            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                yield (json.dumps({"type": "error", "message": "Unable to decode video"}) + "\n").encode()
                return

            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(1, int(round(src_fps / max(0.5, min(15.0, sample_fps)))))
            expected = (
                min(max_frames, max(1, (total_frames + stride - 1) // stride))
                if total_frames > 0
                else max_frames
            )

            model_label = (
                f"{detector.model_name} • {mode_tag}"
                if resolved_mode != "off"
                else detector.model_name
            )
            yield (
                json.dumps(
                    {
                        "type": "meta",
                        "fps": round(src_fps, 2),
                        "totalFrames": total_frames,
                        "expectedSamples": expected,
                        "model": model_label,
                        "modelKey": detector.spec.key,
                    }
                )
                + "\n"
            ).encode()

            idx = 0
            sampled = 0
            while sampled < max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    dets, inf_ms = detector.detect(
                        rgb, confidence=confidence, tile_mode=resolved_mode
                    )
                    sampled += 1
                    yield (
                        json.dumps(
                            {
                                "type": "frame",
                                "index": sampled,
                                "total": expected,
                                "timeSec": round(idx / src_fps, 3),
                                "inferenceMs": round(inf_ms, 1),
                                "count": len(dets),
                                "detections": [d.to_dict() for d in dets],
                            }
                        )
                        + "\n"
                    ).encode()
                idx += 1

            cap.release()
            yield (
                json.dumps(
                    {
                        "type": "done",
                        "sampledFrames": sampled,
                        "model": model_label,
                        "modelKey": detector.spec.key,
                    }
                )
                + "\n"
            ).encode()
        finally:
            tmp_path.unlink(missing_ok=True)

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.post("/api/render-video")
async def render_video(
    file: UploadFile = File(...),
    calibration_json: str = Form(""),
    sample_fps: float = Form(8.0),
    confidence: float = Form(0.35),
    distance_threshold_m: float = Form(2.0),
    max_voronoi_radius_m: float = Form(3.6),
    model_key: str = Form(DEFAULT_MODEL_KEY),
    tile_mode: str = Form("off"),
) -> FileResponse:
    """Renders and returns a downloadable H.264 MP4 with Voronoi mesh & Tactical HUD."""
    raw = await file.read()
    if len(raw) > 80 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video exceeds 80 MB limit")

    cal = _parse_calibration(calibration_json or None)
    detector = _manager.get(model_key)

    suffix = os.path.splitext(file.filename or "clip.mp4")[1] or ".mp4"
    in_tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    in_tmp.write(raw)
    in_tmp.close()
    in_path = Path(in_tmp.name)

    out_tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_tmp.close()
    out_path = Path(out_tmp.name)

    try:
        render_annotated_mp4(
            input_path=in_path,
            output_path=out_path,
            detector=detector,
            calibration=cal,
            confidence=confidence,
            distance_threshold_m=distance_threshold_m,
            max_voronoi_radius_m=max_voronoi_radius_m,
            sample_fps=sample_fps,
            max_frames=120,
            tile_mode=tile_mode,
        )
    except Exception as exc:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Render failed: {exc}") from exc
    finally:
        in_path.unlink(missing_ok=True)

    return FileResponse(
        path=str(out_path),
        media_type="video/mp4",
        filename="contact-trace-annotated.mp4",
        background=BackgroundTask(lambda p: Path(p).unlink(missing_ok=True), str(out_path)),
    )


_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
