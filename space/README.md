---
title: Contact-Trace
emoji: 🛰️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
fullWidth: true
pinned: false
license: mit
models:
  - ustc-community/dfine-nano-coco
  - ustc-community/dfine-small-obj2coco
  - PekingU/rtdetr_v2_r18vd
short_description: SOTA RF-DETR & D-FINE Voronoi contact tracing studio
---

# Contact-Trace — SOTA Spatial Proxemics & Contact Tracing Studio

Native Hugging Face Space running **2025–2026 NMS-free Detection Transformers** (**D-FINE Nano / Small O365**, **RT-DETRv2 R18**, **RF-DETR Base**) with ground-plane homography, radius-clipped metric Voronoi personal-space tessellation ($\text{m}^2$), Hall's Proxemics HUD, 1st/2nd-degree epidemiological contact tracing, streaming video analysis, and server-side annotated H.264 MP4 export.

- **GitHub Repository**: https://github.com/rafifmalikdzaki/contact-trace
- **GitHub Pages Mirror**: https://rafifmalikdzaki.github.io/contact-trace/
- **OpenAPI Docs**: `/docs` | **Health**: `/health`
