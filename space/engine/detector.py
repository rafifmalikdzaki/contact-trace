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

    def _detect_batch(
        self, crops_rgb: List[np.ndarray], confidence: float
    ) -> List[List[PersonDetection]]:
        """Runs a single batched neural forward pass across all full-frame + SAHI tiles."""
        if not crops_rgb:
            return []

        pil_imgs = [Image.fromarray(c) for c in crops_rgb]
        sizes = [(c.shape[0], c.shape[1]) for c in crops_rgb]

        if self.spec.backend == "rfdetr" and self._model is not None:
            batch_out: List[List[PersonDetection]] = []
            for pil_img, (h, w) in zip(pil_imgs, sizes):
                dets: List[PersonDetection] = []
                sv_dets = self._model.predict(pil_img, threshold=confidence)
                for box, score, cid in zip(
                    sv_dets.xyxy, sv_dets.confidence, sv_dets.class_id
                ):
                    if int(cid) not in (0, 1):
                        continue
                    dets.append(
                        PersonDetection(
                            xmin=max(0.0, min(1.0, float(box[0]) / w)),
                            ymin=max(0.0, min(1.0, float(box[1]) / h)),
                            xmax=max(0.0, min(1.0, float(box[2]) / w)),
                            ymax=max(0.0, min(1.0, float(box[3]) / h)),
                            score=float(score),
                        )
                    )
                batch_out.append(dets)
            return batch_out

        assert self._processor is not None and self._model is not None
        inputs = self._processor(images=pil_imgs, return_tensors="pt").to(self.device)
        outputs = self._model(**inputs)
        target_sizes = torch.tensor(sizes, device=self.device)
        results_list = self._processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=confidence,
        )

        id2label = self._model.config.id2label
        batch_out = []
        for results, (h, w) in zip(results_list, sizes):
            dets = []
            for score, label_id, box in zip(
                results["scores"], results["labels"], results["boxes"]
            ):
                if str(id2label.get(int(label_id), "")).lower() != "person":
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                dets.append(
                    PersonDetection(
                        xmin=max(0.0, min(1.0, x1 / w)),
                        ymin=max(0.0, min(1.0, y1 / h)),
                        xmax=max(0.0, min(1.0, x2 / w)),
                        ymax=max(0.0, min(1.0, y2 / h)),
                        score=float(score),
                    )
                )
            batch_out.append(dets)
        return batch_out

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
        tile_mode: str = "",
    ) -> Tuple[List[PersonDetection], float]:
        """Runs batched SOTA person detection (off / 2x2 SAHI / 3x2 Ultra Crowd SAHI)."""
        t0 = time.perf_counter()
        h, w = image_rgb.shape[:2]
        if h == 0 or w == 0:
            return [], 0.0

        mode = tile_mode.strip().lower() if tile_mode else ("2x2" if tiled else "off")
        if mode not in ("2x2", "3x2") or w < 480 or h < 270:
            dets = self._detect_batch([image_rgb], confidence)[0]
            return dets, (time.perf_counter() - t0) * 1000.0

        cols, rows = (3, 2) if mode == "3x2" else (2, 2)
        overlap = 0.22
        tw = int(round(w / (cols - overlap * (cols - 1))))
        th = int(round(h / (rows - overlap * (rows - 1))))
        xs = [
            int(round(c * (w - tw) / max(1, cols - 1))) for c in range(cols)
        ]
        ys = [
            int(round(r * (h - th) / max(1, rows - 1))) for r in range(rows)
        ]

        crops: List[np.ndarray] = [image_rgb]
        offsets: List[Tuple[int, int, int, int]] = [(0, 0, w, h)]
        for y0 in ys:
            for x0 in xs:
                crop = image_rgb[y0 : y0 + th, x0 : x0 + tw]
                crops.append(crop)
                offsets.append((x0, y0, crop.shape[1], crop.shape[0]))

        # Single batched tensor forward pass across full frame + all tiles
        batch_dets = self._detect_batch(crops, confidence)
        merged: List[PersonDetection] = []
        for det_list, (x0, y0, cw, ch) in zip(batch_dets, offsets):
            for td in det_list:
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
