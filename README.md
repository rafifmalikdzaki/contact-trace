# Contact-Trace

**SOTA Vision-Based Spatial Proxemics & Epidemiological Contact Tracing**

[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-e85a4f?style=for-the-badge&logo=github)](https://rafifmalikdzaki.github.io/contact-trace/)
[![HF Space API](https://img.shields.io/badge/HF_Space-Contact_Trace_API-ffd21e?style=for-the-badge&logo=huggingface)](https://huggingface.co/spaces/pytholove/contact-trace-api)
[![CI](https://github.com/rafifmalikdzaki/contact-trace/actions/workflows/ci.yml/badge.svg)](https://github.com/rafifmalikdzaki/contact-trace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Real-time overhead pedestrian **Voronoi personal-space tessellation**, **Hall's Proxemics classification**, and **spatio-temporal 1st/2nd-degree contact tracing** powered by **2025–2026 SOTA NMS-free Detection Transformers** (**RF-DETR**, **D-FINE**, **RT-DETR O365**) running client-side via **WebGPU/WASM** and server-side on **Hugging Face Spaces**.

---

## Key Capabilities

- **Perspective-Accurate Metric Voronoi Cells ($\text{m}^2$)**: Projects pedestrian ground-contact foot-points through a calibrated $3\times 3$ planar homography, computes Delaunay/Voronoi tessellation in true metric space (meters), clips each cell via Sutherland-Hodgman to Hall's Public Space radius ($R_{\max} = 3.6\text{m}$) and ROI bounds, and re-projects polygons cleanly onto the camera perspective.
- **Tactical Proxemics HUD**: Live monospace telemetry for focused subject (`#0143 3.77m²`), crowd population (`N`), mean personal area (`AVG`), effective radius (`R`), Hall's proxemic zone (`INTIMATE` / `PERSONAL` / `SOCIAL` / `PUBLIC`), and crowd pressure bar (`BAR`).
- **Real Spatio-Temporal Contact Tracing**: Two-stage ByteTrack-style multi-object tracking + pairwise metric proximity accumulation with occlusion hysteresis and exponential-decay exposure scoring ($E_{ij}$). Click any pedestrian to trace **1st-degree (direct)** and **2nd-degree (secondary)** exposure chains, inspect the radial contact network, and export **JSON / CSV** reports.
- **Interactive 4-Point Ground-Plane Calibrator**: Drag 4 corners onto any crosswalk, lane, or floor grid with live 2m perspective grid feedback.
- **3 Execution Modes**:
  1. **Instant 60fps Simulator** — Helbing social-force overhead crossing simulation (zero download).
  2. **Browser SOTA Vision (WebGPU / WASM)** — Runs **D-FINE Nano**, **RF-DETR Medium**, or **RT-DETR R18 O365** locally in a dedicated Web Worker on uploaded videos or live webcam (video never leaves the browser).
  3. **Hugging Face Space Cloud SOTA** — Offloads uploaded CCTV/street footage to [`pytholove/contact-trace-api`](https://huggingface.co/spaces/pytholove/contact-trace-api) for server-side PyTorch **RF-DETR / D-FINE** inference.

---

## SOTA Object Detection Stack (2025–2026)

All detectors are **NMS-free Detection Transformers**, eliminating post-processing heuristic bottlenecks in dense, occluded pedestrian crowds:

| Model | Venue / Origin | Params | COCO AP | Runtime Target |
| :--- | :--- | :---: | :---: | :--- |
| **RF-DETR Medium** (`onnx-community/rfdetr_medium-ONNX`) | ICLR 2026 (Roboflow + CMU, DINOv2 NAS) | 33.7M | **54.7 AP** | Browser WebGPU / WASM & HF Space |
| **D-FINE Nano** (`onnx-community/dfine_n_coco-ONNX`) | ICLR 2025 Spotlight (USTC, FDR + GO-LSD) | 3.8M | **42.8 AP** | Browser WebGPU / WASM (default fast) & HF Space |
| **RT-DETR R18 O365** (`onnx-community/rtdetr_r18vd_coco_o365`) | Objects365 + COCO Pretrained | 20.0M | **49.2 AP** | Browser WebGPU / WASM |
| **RF-DETR Base / Large** (`rfdetr`) | ICLR 2026 (PyTorch) | 32–34M | **52.8–56.6 AP** | HF Space & Local GPU CLI |

---

## Architecture

```mermaid
flowchart LR
    subgraph GH["GitHub Pages (Client-Side)"]
        UI["Tactical HUD & 60fps Canvas\n(React 19 + TypeScript + Tailwind v4)"]
        GEO["Metric Engine\n(4-Pt DLT Homography + Clipped Voronoi\n+ ByteTrack + 2-Hop Contact Graph)"]
        SIM["Social-Force Crossing Simulator"]
        WORKER["Web Worker (Transformers.js)\nD-FINE Nano / RF-DETR Medium (WebGPU/WASM)"]
    end

    subgraph HF["Hugging Face Docker Space"]
        API["FastAPI Backend (pytholove/contact-trace-api)"]
        PY["PyTorch SOTA Detector (RF-DETR / D-FINE)"]
    end

    SIM --> GEO
    WORKER --> GEO
    UI -- "POST /api/analyze-video" --> API
    API --> PY
    PY -- "Normalized Detections JSON" --> GEO
    GEO --> UI
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete mathematical specification (DLT Homography, Sutherland-Hodgman Voronoi Clipping, Hall's Proxemics, and Exponential Exposure Integral).

---

## Quickstart

### 1. Web App (Local Development)

```bash
cd web
npm install
npm run dev
```

Run tests and production build:

```bash
cd web
npm run typecheck
npm run test
npm run build
```

### 2. Python SOTA Engine & Offline GPU CLI

```bash
cd space
pip install -r requirements.txt

# Run FastAPI backend locally on port 7860
uvicorn app:app --host 0.0.0.0 --port 7860

# Or process a high-res CCTV video offline on GPU/CPU
python -m engine.cli path/to/crossing.mp4 --backend rfdetr --report trace.json
```

Run Python unit tests:

```bash
cd space
PYTHONPATH=. pytest -v
```

---

## License

MIT © 2026 Rafif Malik Dzaki. See [LICENSE](LICENSE).
