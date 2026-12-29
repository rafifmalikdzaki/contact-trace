"""SOTA pedestrian object detectors supporting D-FINE (ICLR 2025), RT-DETRv2, and RF-DETR (ICLR 2026)."""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class SpaceModelSpec:
    key: str
    name: str
    hf_id: str
    paper: str
    params: str
    coco_ap: str
    backend: str  # "hf" or "rfdetr"
    description: str


MODEL_REGISTRY: Dict[str, SpaceModelSpec] = {
    "dfine-nano": SpaceModelSpec(
        key="dfine-nano",
        name="D-FINE Nano",
        hf_id="ustc-community/dfine-nano-coco",
        paper="ICLR 2025 Spotlight",
        params="3.8M",
        coco_ap="42.8 AP",
        backend="hf",
        description="Ultra-fast NMS-free Fine-Grained Distribution Refinement transformer (default CPU/GPU).",
    ),
    "dfine-small": SpaceModelSpec(
        key="dfine-small",
        name="D-FINE Small O365",
        hf_id="ustc-community/dfine-small-obj2coco",
        paper="ICLR 2025 + Objects365",
        params="10.2M",
        coco_ap="48.5 AP",
        backend="hf",
        description="Objects365-pretrained D-FINE Small for sharper recall in dense overhead crowds.",
    ),
    "rtdetr-v2-r18": SpaceModelSpec(
        key="rtdetr-v2-r18",
        name="RT-DETRv2 R18",
        hf_id="PekingU/rtdetr_v2_r18vd",
        paper="RT-DETRv2",
        params="20.0M",
        coco_ap="47.9 AP",
        backend="hf",
        description="Improved multi-scale deformable attention DETR with ResNet-18vd backbone.",
    ),
    "rfdetr-base": SpaceModelSpec(
        key="rfdetr-base",
        name="RF-DETR Base",
        hf_id="roboflow/rf-detr-base",
        paper="ICLR 2026 (DINOv2 NAS)",
        params="29.0M",
        coco_ap="53.3 AP",
        backend="rfdetr",
        description="DINOv2-backed NAS Detection Transformer from Roboflow/CMU.",
    ),
}

DEFAULT_MODEL_KEY = os.getenv("DEFAULT_MODEL_KEY", "dfine-nano")


@dataclass
class PersonDetection:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    score: float

    def to_dict(self) -> dict:
        return {
            "label": "person",
            "score": round(float(self.score), 4),
            "bbox": {
                "xmin": round(float(self.xmin), 5),
                "ymin": round(float(self.ymin), 5),
                "xmax": round(float(self.xmax), 5),
                "ymax": round(float(self.ymax), 5),
            },
        }


class SotaPersonDetector:
    """Single loaded SOTA detector instance."""

    def __init__(self, spec: SpaceModelSpec, device: str) -> None:
        self.spec = spec
        self.device = device
        self.model_name = f"{spec.name} ({spec.hf_id})"
        self._model = None
        self._processor = None
        self._load()

    def _load(self) -> None:
        if self.spec.backend == "rfdetr":
            from rfdetr import RFDETRBase

            self._model = RFDETRBase(device=self.device)
            return

        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self._processor = AutoImageProcessor.from_pretrained(self.spec.hf_id)
        self._model = AutoModelForObjectDetection.from_pretrained(self.spec.hf_id).to(
            self.device
        )
        self._model.eval()

    def _detect_single(
        self, image_rgb: np.ndarray, confidence: float
    ) -> List[PersonDetection]:
        h, w = image_rgb.shape[:2]
        if h == 0 or w == 0:
            return []

        pil_img = Image.fromarray(image_rgb)
        out: List[PersonDetection] = []

        if self.spec.backend == "rfdetr" and self._model is not None:
            sv_dets = self._model.predict(pil_img, threshold=confidence)
            for box, score, cid in zip(
                sv_dets.xyxy, sv_dets.confidence, sv_dets.class_id
            ):
                if int(cid) not in (0, 1):
                    continue
                out.append(
                    PersonDetection(
                        xmin=max(0.0, min(1.0, float(box[0]) / w)),
                        ymin=max(0.0, min(1.0, float(box[1]) / h)),
                        xmax=max(0.0, min(1.0, float(box[2]) / w)),
                        ymax=max(0.0, min(1.0, float(box[3]) / h)),
                        score=float(score),
                    )
                )
            return out

        assert self._processor is not None and self._model is not None
        inputs = self._processor(images=pil_img, return_tensors="pt").to(self.device)
        outputs = self._model(**inputs)
        results = self._processor.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([(h, w)], device=self.device),
            threshold=confidence,
        )[0]

        id2label = self._model.config.id2label
        for score, label_id, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            if str(id2label.get(int(label_id), "")).lower() != "person":
                continue
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            out.append(
                PersonDetection(
                    xmin=max(0.0, min(1.0, x1 / w)),
                    ymin=max(0.0, min(1.0, y1 / h)),
                    xmax=max(0.0, min(1.0, x2 / w)),
                    ymax=max(0.0, min(1.0, y2 / h)),
                    score=float(score),
                )
            )
        return out

    @staticmethod
    def _nms_merge(dets: List[PersonDetection], iou_thresh: float = 0.5) -> List[PersonDetection]:
        if len(dets) <= 1:
            return dets
        ordered = sorted(dets, key=lambda d: d.score, reverse=True)
        kept: List[PersonDetection] = []
        for cand in ordered:
            ca = max(0.0, cand.xmax - cand.xmin) * max(0.0, cand.ymax - cand.ymin)
            suppressed = False
            for k in kept:
                ix1 = max(cand.xmin, k.xmin)
                iy1 = max(cand.ymin, k.ymin)
                ix2 = min(cand.xmax, k.xmax)
                iy2 = min(cand.ymax, k.ymax)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                ka = max(0.0, k.xmax - k.xmin) * max(0.0, k.ymax - k.ymin)
                union = ca + ka - inter
                # Suppress if IoU is high OR candidate is almost fully contained inside a stronger box
                if (union > 0 and inter / union >= iou_thresh) or (ca > 0 and inter / ca >= 0.85):
                    suppressed = True
                    break
            if not suppressed:
                kept.append(cand)
        return kept

    @torch.inference_mode()
    def detect(
        self,
        image_rgb: np.ndarray,
        confidence: float = 0.35,
        tiled: bool = False,
    ) -> Tuple[List[PersonDetection], float]:
        """Runs SOTA person detection (optionally with SAHI 2x2 overlapping tiles for dense crowds)."""
        t0 = time.perf_counter()
        h, w = image_rgb.shape[:2]
        if h == 0 or w == 0:
            return [], 0.0

        dets = self._detect_single(image_rgb, confidence)

        if tiled and w >= 480 and h >= 270:
            # SAHI 2x2 overlapping tiles (20% overlap) to recover small distant pedestrians in dense scrambles
            overlap = 0.20
            tw = int(round(w * (0.5 + overlap * 0.5)))
            th = int(round(h * (0.5 + overlap * 0.5)))
            xs = [0, max(0, w - tw)]
            ys = [0, max(0, h - th)]
            merged = list(dets)
            for y0 in ys:
                for x0 in xs:
                    crop = image_rgb[y0 : y0 + th, x0 : x0 + tw]
                    ch, cw = crop.shape[:2]
                    tile_dets = self._detect_single(crop, confidence)
                    for td in tile_dets:
                        merged.append(
                            PersonDetection(
                                xmin=(x0 + td.xmin * cw) / w,
                                ymin=(y0 + td.ymin * ch) / h,
                                xmax=(x0 + td.xmax * cw) / w,
                                ymax=(y0 + td.ymax * ch) / h,
                                score=td.score,
                            )
                        )
            dets = self._nms_merge(merged, iou_thresh=0.48)

        return dets, (time.perf_counter() - t0) * 1000.0


class DetectorManager:
    """Thread-safe LRU cache managing up to 2 SOTA models on Hugging Face Spaces."""

    def __init__(self, max_loaded: int = 2) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_loaded = max_loaded
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, SotaPersonDetector]" = OrderedDict()

    def get(self, model_key: str | None = None) -> SotaPersonDetector:
        key = (model_key or DEFAULT_MODEL_KEY).strip().lower()
        if key not in MODEL_REGISTRY:
            key = DEFAULT_MODEL_KEY

        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

            spec = MODEL_REGISTRY[key]
            try:
                detector = SotaPersonDetector(spec, self.device)
            except Exception:
                # Fall back cleanly to dfine-nano if an optional model fails to load
                if key != "dfine-nano":
                    key = "dfine-nano"
                    if key in self._cache:
                        return self._cache[key]
                    detector = SotaPersonDetector(MODEL_REGISTRY[key], self.device)
                else:
                    raise

            self._cache[key] = detector
            while len(self._cache) > self.max_loaded:
                self._cache.popitem(last=False)
            return detector

    def list_models(self) -> List[dict]:
        with self._lock:
            loaded = set(self._cache.keys())
        return [
            {**asdict(spec), "loaded": spec.key in loaded}
            for spec in MODEL_REGISTRY.values()
        ]

    def loaded_keys(self) -> List[str]:
        with self._lock:
            return list(self._cache.keys())
