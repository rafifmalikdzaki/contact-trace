---
title: Contact-Trace SOTA API
emoji: 🛰️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: SOTA RF-DETR & D-FINE pedestrian contact tracing API
---

# Contact-Trace SOTA Inference API

FastAPI backend powering server-side SOTA pedestrian detection (**RF-DETR / D-FINE**) and spatio-temporal Voronoi contact tracing for the [Contact-Trace GitHub Pages App](https://rafifmalikdzaki.github.io/contact-trace/).

## Endpoints
- `GET /health` — Model status, active SOTA architecture, and compute device (`cuda` / `cpu`)
- `POST /api/analyze-frame` — Single-frame SOTA person detection
- `POST /api/analyze-video` — Sampled multi-frame video detection + metric contact-trace summary
