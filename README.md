# VISION AI — Exterior Object Detection Platform

An Apple-inspired, 3D-enhanced web platform for **2D image & video object detection** powered by Ultralytics YOLO and FastAPI.

## Features
- **Cinematic 3D Hero (Three.js)** — Interactive optical AI camera lens with floating geometry, holographic scanning rings, subtle particles, and mouse parallax.
- **Detection Studio (`#101827`)** —
  - **Image Detection**: Drag-and-drop / browse (`PNG`, `JPG`, `JPEG`, `WEBP`), genuine **2D HTML5 Canvas** bounding-box rendering, hover-to-highlight object list, Original vs. Annotated toggle, Reset, and Download.
  - **Video Detection**: Supports `MP4`, `MKV`, `AVI`, and `MOV` with CPU-optimized frame-skipping presets (`Turbo`, `Fast`, `Balanced`, `Ultra`), live frame preview & ETA progress, playback controls, and downloadable MP4/WebM output.
- **23 Exterior Classes (default)** + optional toggle for all 80 COCO classes:
  - *Vehicles*: car, bus, truck, motorcycle, bicycle, train, airplane, boat
  - *People & Animals*: human (`person`), dog, cat, horse, cow, sheep, bird
  - *Street & Outdoor*: traffic light, stop sign, bench, fire hydrant, parking meter, chair, suitcase, backpack
- **Real Backend Analytics (`/api/analytics`)** — Live KPIs and Chart.js visualizations persisted locally from real inference runs (no simulated metrics).
- **Light / Dark Theme** — Toggleable across the entire interface.

## Security Practices
- Zero API keys or secrets in the frontend or repository.
- Environment-driven configuration via `.env` (gitignored); see `.env.example`.
- Strict CORS defaults (no wildcard `*` with credentials).
- Security HTTP headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
- Filename sanitization against path traversal & header injection, plus upload size limits.
- `.gitignore` excludes `.env`, model weights (`*.pt`), uploads, outputs, and local analytics data.

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```bash
   copy .env.example .env
   ```
   Place your YOLO model file (`best (2).pt`) at the path specified by `MODEL_PATH` in `.env` (for example `models/best (2).pt`).

3. **Run the server**
   ```bash
   python app.py
   ```
   Open **http://127.0.0.1:8000** in your browser.
