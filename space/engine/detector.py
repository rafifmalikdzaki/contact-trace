"""SOTA pedestrian object detector supporting RF-DETR (ICLR 2026) and D-FINE (ICLR 2025)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from PIL import Image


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
    """Unified wrapper for RF-DETR (ICLR 2026) and D-FINE (ICLR 2025) person detection."""

    def __init__(self, backend: str | None = None) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        requested = (backend or os.getenv("MODEL_BACKEND", "dfine")).lower()
        self.model_name = ""
        self._backend = requested
        self._model = None
        self._processor = None
        self._load(requested)

    def _load(self, requested: str) -> None:
        if requested == "rfdetr":
            try:
                from rfdetr import RFDETRBase

                self._model = RFDETRBase(device=self.device)
                self.model_name = "RF-DETR Base (ICLR 2026)"
                self._backend = "rfdetr"
                return
            except Exception:
                # Fall back cleanly to D-FINE Nano if rfdetr weights fail in restricted env
                requested = "dfine"

        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        hf_id = os.getenv("DFINE_MODEL_ID", "ustc-community/dfine-nano-coco")
        self._processor = AutoImageProcessor.from_pretrained(hf_id)
        self._model = AutoModelForObjectDetection.from_pretrained(hf_id).to(self.device)
        self._model.eval()
        self.model_name = f"D-FINE ({hf_id})"
        self._backend = "dfine"

    @torch.inference_mode()
    def detect(self, image_rgb: np.ndarray, confidence: float = 0.35) -> List[PersonDetection]:
        """Runs SOTA person detection on an HxWx3 RGB numpy array and returns normalized boxes."""
        h, w = image_rgb.shape[:2]
        if h == 0 or w == 0:
            return []

        pil_img = Image.fromarray(image_rgb)
        out: List[PersonDetection] = []

        if self._backend == "rfdetr" and self._model is not None:
            sv_dets = self._model.predict(pil_img, threshold=confidence)
            xyxy = sv_dets.xyxy
            confs = sv_dets.confidence
            class_ids = sv_dets.class_id
            for box, score, cid in zip(xyxy, confs, class_ids):
                # COCO person class is 1 in RF-DETR (1-indexed COCO) or 0 depending on build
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
            outputs, target_sizes=torch.tensor([(h, w)], device=self.device), threshold=confidence
        )[0]

        id2label = self._model.config.id2label
        for score, label_id, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            label_name = str(id2label.get(int(label_id), "")).lower()
            if label_name != "person":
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
