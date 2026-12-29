"""FastAPI service for Hugging Face Spaces SOTA pedestrian detection & contact tracing."""

from __future__ import annotations

import io
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from engine.detector import SotaPersonDetector

_detector: Optional[SotaPersonDetector] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _detector
    _detector = SotaPersonDetector(backend=os.getenv("MODEL_BACKEND", "dfine"))
    yield


app = FastAPI(
    title="Contact-Trace SOTA API",
    version="1.0.0",
    description="SOTA RF-DETR & D-FINE pedestrian detection API for Contact-Trace GitHub Pages",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/info")
def api_info() -> dict:
    return {
        "service": "Contact-Trace SOTA Web + API",
        "docs": "/docs",
        "health": "/health",
        "frontend": "https://rafifmalikdzaki.github.io/contact-trace/",
    }


@app.get("/health")
def health() -> dict:
    if _detector is None:
        return {"status": "initializing", "model": "loading", "device": "cpu", "version": "1.0.0"}
    return {
        "status": "ok",
        "model": _detector.model_name,
        "device": _detector.device,
        "version": "1.0.0",
    }


@app.post("/api/analyze-frame")
async def analyze_frame(
    file: UploadFile = File(...),
    confidence: float = Form(0.35),
) -> dict:
    if _detector is None:
        raise HTTPException(status_code=503, detail="Detector still initializing")

    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    dets = _detector.detect(np.array(img), confidence=confidence)
    return {
        "model": _detector.model_name,
        "count": len(dets),
        "detections": [d.to_dict() for d in dets],
    }


@app.post("/api/analyze-video")
async def analyze_video(
    file: UploadFile = File(...),
    sample_fps: float = Form(6.0),
    confidence: float = Form(0.35),
    max_frames: int = Form(120),
) -> dict:
    if _detector is None:
        raise HTTPException(status_code=503, detail="Detector still initializing")

    raw = await file.read()
    if len(raw) > 80 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video exceeds 80 MB limit")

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
                dets = _detector.detect(rgb, confidence=confidence)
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
        "model": _detector.model_name,
        "frames": frames,
    }


_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")

