import os
import re
import cv2
import json
import time
import uuid
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv(env_path: Path):
    """Minimal zero-dependency .env loader (never overwrites existing env vars)."""
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


_load_dotenv(BASE_DIR / ".env")

_configured_model = os.getenv("MODEL_PATH", "").strip()
if _configured_model:
    MODEL_PATH = Path(_configured_model)
elif (BASE_DIR / "best (2).pt").exists():
    MODEL_PATH = BASE_DIR / "best (2).pt"
else:
    MODEL_PATH = BASE_DIR / "models" / "best (2).pt"

STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
ANALYTICS_FILE = BASE_DIR / "analytics.json"

MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_MB", "25")) * 1024 * 1024
MAX_VIDEO_BYTES = int(os.getenv("MAX_VIDEO_MB", "250")) * 1024 * 1024
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
    if o.strip()
]

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov"}

CPU_THREADS = max(1, min(8, os.cpu_count() or 6))
torch.set_num_threads(CPU_THREADS)

# Exact 23 exterior classes requested (mapped to COCO IDs in best (2).pt)
EXTERIOR_CLASSES: List[Dict] = [
    # Vehicles (8)
    {"id": 2, "key": "car", "label": "car", "group": "vehicle", "color": [235, 99, 37]},           # #2563EB blue (BGR)
    {"id": 5, "key": "bus", "label": "bus", "group": "vehicle", "color": [246, 130, 59]},          # #3B82F6
    {"id": 7, "key": "truck", "label": "truck", "group": "vehicle", "color": [212, 182, 6]},       # #06B6D4 cyan
    {"id": 3, "key": "motorcycle", "label": "motorcycle", "group": "vehicle", "color": [241, 102, 99]}, # #6366F1 indigo
    {"id": 1, "key": "bicycle", "label": "bicycle", "group": "vehicle", "color": [233, 165, 14]},  # #0EA5E9 sky
    {"id": 6, "key": "train", "label": "train", "group": "vehicle", "color": [229, 70, 79]},       # #4F46E5
    {"id": 4, "key": "airplane", "label": "airplane", "group": "vehicle", "color": [250, 189, 56]}, # #38BDF8
    {"id": 8, "key": "boat", "label": "boat", "group": "vehicle", "color": [166, 184, 20]},        # #14B8A6 teal
    # People & Animals (7)
    {"id": 0, "key": "person", "label": "human", "group": "living", "color": [74, 163, 22]},       # #16A34A green
    {"id": 16, "key": "dog", "label": "dog", "group": "living", "color": [129, 185, 16]},          # #10B981 emerald
    {"id": 15, "key": "cat", "label": "cat", "group": "living", "color": [153, 72, 236]},          # #EC4899 rose
    {"id": 17, "key": "horse", "label": "horse", "group": "living", "color": [94, 197, 34]},       # #22C55E
    {"id": 19, "key": "cow", "label": "cow", "group": "living", "color": [22, 204, 132]},          # #84CC16
    {"id": 18, "key": "sheep", "label": "sheep", "group": "living", "color": [167, 194, 45]},      # #2DC2A7
    {"id": 14, "key": "bird", "label": "bird", "group": "living", "color": [247, 85, 168]},        # #A855F7 purple
    # Street & Outdoor Objects (8)
    {"id": 9, "key": "traffic light", "label": "traffic light", "group": "street", "color": [11, 158, 245]}, # #F59E0B amber
    {"id": 11, "key": "stop sign", "label": "stop sign", "group": "street", "color": [68, 68, 239]},         # #EF4444 red
    {"id": 13, "key": "bench", "label": "bench", "group": "street", "color": [22, 115, 249]},                 # #F97316 orange
    {"id": 10, "key": "fire hydrant", "label": "fire hydrant", "group": "street", "color": [94, 63, 244]},   # #F43F5E
    {"id": 12, "key": "parking meter", "label": "parking meter", "group": "street", "color": [237, 58, 124]}, # #7C3AED
    {"id": 56, "key": "chair", "label": "chair", "group": "street", "color": [6, 119, 217]},                  # #D97706
    {"id": 28, "key": "suitcase", "label": "suitcase", "group": "street", "color": [246, 92, 139]},          # #8B5CF6
    {"id": 24, "key": "backpack", "label": "backpack", "group": "street", "color": [239, 70, 217]},          # #D946EF
]

EXTERIOR_BY_ID: Dict[int, Dict] = {c["id"]: c for c in EXTERIOR_CLASSES}
EXTERIOR_IDS: List[int] = [c["id"] for c in EXTERIOR_CLASSES]


def bgr_to_hex(bgr: List[int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def get_class_meta(cls_id: int) -> Tuple[str, List[int]]:
    if cls_id in EXTERIOR_BY_ID:
        c = EXTERIOR_BY_ID[cls_id]
        return c["label"], c["color"]
    name = model.names.get(cls_id, f"class_{cls_id}")
    hue = (cls_id * 37) % 180
    hsv = np.uint8([[[hue, 200, 235]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0].tolist()
    return name, bgr


# ---------- Real Persistent Analytics ----------
analytics_lock = threading.Lock()


def _default_analytics() -> Dict:
    return {
        "total_images": 0,
        "total_videos": 0,
        "total_objects": 0,
        "confidence_sum": 0.0,
        "confidence_count": 0,
        "total_processing_ms": 0.0,
        "last_fps": None,
        "class_counts": {},
        "confidence_buckets": {"50-65%": 0, "65-80%": 0, "80-90%": 0, "90-100%": 0, "<50%": 0},
        "history": [],
    }


def load_analytics() -> Dict:
    if ANALYTICS_FILE.exists():
        try:
            with open(ANALYTICS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                base = _default_analytics()
                base.update(data)
                return base
        except Exception:
            pass
    return _default_analytics()


ANALYTICS: Dict = load_analytics()


def record_analytics(
    media_type: str,
    filename: str,
    objects_count: int,
    confidences: List[float],
    class_counts_delta: Dict[str, int],
    processing_ms: float,
    fps: Optional[float] = None,
):
    with analytics_lock:
        if media_type == "image":
            ANALYTICS["total_images"] += 1
        else:
            ANALYTICS["total_videos"] += 1
        ANALYTICS["total_objects"] += objects_count
        ANALYTICS["total_processing_ms"] += processing_ms
        if fps is not None:
            ANALYTICS["last_fps"] = round(fps, 1)

        for c in confidences:
            ANALYTICS["confidence_sum"] += c
            ANALYTICS["confidence_count"] += 1
            pct = c * 100.0
            if pct < 50:
                ANALYTICS["confidence_buckets"]["<50%"] += 1
            elif pct < 65:
                ANALYTICS["confidence_buckets"]["50-65%"] += 1
            elif pct < 80:
                ANALYTICS["confidence_buckets"]["65-80%"] += 1
            elif pct < 90:
                ANALYTICS["confidence_buckets"]["80-90%"] += 1
            else:
                ANALYTICS["confidence_buckets"]["90-100%"] += 1

        for lbl, cnt in class_counts_delta.items():
            ANALYTICS["class_counts"][lbl] = ANALYTICS["class_counts"].get(lbl, 0) + cnt

        avg_c = (sum(confidences) / len(confidences) * 100.0) if confidences else 0.0
        ANALYTICS["history"].append(
            {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "type": media_type,
                "filename": filename[:32],
                "objects": objects_count,
                "avg_conf": round(avg_c, 1),
                "processing_ms": round(processing_ms, 1),
                "fps": round(fps, 1) if fps is not None else None,
            }
        )
        ANALYTICS["history"] = ANALYTICS["history"][-20:]

        try:
            with open(ANALYTICS_FILE, "w", encoding="utf-8") as f:
                json.dump(ANALYTICS, f, indent=2)
        except Exception:
            pass


# ---------- Load & Warm Up Model ----------
print(f"[INFO] Loading model from {MODEL_PATH} on CPU ({CPU_THREADS} threads)...")
if not MODEL_PATH.exists():
    _model_url = os.getenv("MODEL_URL", "").strip()
    if _model_url:
        import urllib.request

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Model not found locally. Downloading from MODEL_URL into {MODEL_PATH}...")
        urllib.request.urlretrieve(_model_url, str(MODEL_PATH))
        print("[INFO] Model download complete.")
    else:
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Set MODEL_PATH to your local weights or provide MODEL_URL in environment variables."
        )

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO(str(MODEL_PATH))


def warmup_model():
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    with torch.inference_mode():
        model.predict(dummy, imgsz=480, verbose=False, device=DEVICE)
    print(
        f"[INFO] VISION AI ready on {DEVICE.upper()} "
        f"({len(model.names)} total classes, {len(EXTERIOR_CLASSES)} exterior default)."
    )


warmup_model()

model_lock = threading.Lock()
jobs_lock = threading.Lock()
JOBS: Dict[str, Dict] = {}


def parse_class_filter(classes_param: Optional[str], include_all_coco: bool) -> Optional[List[int]]:
    if include_all_coco and (not classes_param or classes_param.strip() == ""):
        return None
    if classes_param and classes_param.strip():
        try:
            parsed = [int(x.strip()) for x in classes_param.split(",") if x.strip().isdigit()]
            if parsed:
                return parsed
        except Exception:
            pass
    return EXTERIOR_IDS


def draw_detections(frame: np.ndarray, detections: List[Dict], draw_labels: bool = True) -> np.ndarray:
    """Clean, high-precision Apple-style 2D bounding boxes."""
    annotated = frame.copy()
    if not detections:
        return annotated

    h, w = annotated.shape[:2]
    scale = max(0.45, min(1.15, min(w, h) / 720.0))
    thickness = max(2, int(round(2.3 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.54 * scale
    font_thick = max(1, int(round(1.5 * scale)))

    overlay = annotated.copy()
    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), tuple(det["bgr"]), -1)
    cv2.addWeighted(overlay, 0.08, annotated, 0.92, 0, annotated)

    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        color = tuple(det["bgr"])
        label_text = f"{det['label']} {det['confidence'] * 100:.0f}%"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        if draw_labels:
            (tw, th), _ = cv2.getTextSize(label_text, font, font_scale, font_thick)
            pad_x = int(7 * scale)
            pad_y = int(5 * scale)
            pill_w = tw + pad_x * 2
            pill_h = th + pad_y * 2
            py1 = max(0, y1 - pill_h - 2)
            py2 = py1 + pill_h
            px1 = max(0, min(w - pill_w, x1))
            px2 = px1 + pill_w

            cv2.rectangle(annotated, (px1, py1), (px2, py2), color, -1)
            lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            txt_color = (16, 24, 39) if lum > 155 else (255, 255, 255)
            cv2.putText(
                annotated,
                label_text,
                (px1 + pad_x, py2 - pad_y - 1),
                font,
                font_scale,
                txt_color,
                font_thick,
                cv2.LINE_AA,
            )

    return annotated


def run_yolo_on_frame(
    frame: np.ndarray,
    conf: float,
    iou: float,
    imgsz: int,
    allowed_ids: Optional[List[int]],
) -> List[Dict]:
    with model_lock:
        with torch.inference_mode():
            results = model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                classes=allowed_ids,
                device=DEVICE,
                verbose=False,
                max_det=150,
            )

    detections: List[Dict] = []
    if not results:
        return detections
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return detections

    xyxy_arr = boxes.xyxy.cpu().numpy()
    conf_arr = boxes.conf.cpu().numpy()
    cls_arr = boxes.cls.cpu().numpy().astype(int)

    h, w = frame.shape[:2]
    for i in range(len(cls_arr)):
        cls_id = int(cls_arr[i])
        label, bgr = get_class_meta(cls_id)
        x1, y1, x2, y2 = [int(round(v)) for v in xyxy_arr[i].tolist()]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        detections.append(
            {
                "id": i,
                "class_id": cls_id,
                "label": label,
                "confidence": float(conf_arr[i]),
                "xyxy": [x1, y1, x2, y2],
                "xyxy_norm": [
                    round(x1 / w, 5),
                    round(y1 / h, 5),
                    round(x2 / w, 5),
                    round(y2 / h, 5),
                ],
                "bgr": bgr,
                "color": bgr_to_hex(bgr),
            }
        )
    return detections


app = FastAPI(title="VISION AI — Object Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.get("/api/info")
def api_info():
    classes_out = [
        {
            "id": c["id"],
            "key": c["key"],
            "label": c["label"],
            "group": c["group"],
            "color": bgr_to_hex(c["color"]),
        }
        for c in EXTERIOR_CLASSES
    ]
    return {
        "model_file": MODEL_PATH.name,
        "task": model.task,
        "device": DEVICE.upper(),
        "cpu_threads": CPU_THREADS,
        "total_model_classes": len(model.names),
        "exterior_classes": classes_out,
        "supported_images": sorted(ALLOWED_IMAGE_EXTS),
        "supported_videos": sorted(ALLOWED_VIDEO_EXTS),
    }


@app.get("/api/analytics")
def get_analytics():
    with analytics_lock:
        total_runs = ANALYTICS["total_images"] + ANALYTICS["total_videos"]
        avg_conf = (
            (ANALYTICS["confidence_sum"] / ANALYTICS["confidence_count"] * 100.0)
            if ANALYTICS["confidence_count"] > 0
            else 0.0
        )
        avg_ms = (ANALYTICS["total_processing_ms"] / total_runs) if total_runs > 0 else 0.0
        sorted_classes = sorted(
            ANALYTICS["class_counts"].items(), key=lambda kv: -kv[1]
        )[:12]
        return {
            "total_images": ANALYTICS["total_images"],
            "total_videos": ANALYTICS["total_videos"],
            "total_objects": ANALYTICS["total_objects"],
            "avg_confidence": round(avg_conf, 1),
            "avg_processing_ms": round(avg_ms, 1),
            "last_fps": ANALYTICS["last_fps"],
            "class_distribution": [{"label": k, "count": v} for k, v in sorted_classes],
            "confidence_distribution": ANALYTICS["confidence_buckets"],
            "history": ANALYTICS["history"],
        }


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    imgsz: int = Form(640),
    classes: Optional[str] = Form(None),
    include_all_coco: bool = Form(False),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{ext}'. Allowed: png, jpg, jpeg, webp.",
        )

    conf = max(0.05, min(0.95, float(conf)))
    iou = max(0.1, min(0.95, float(iou)))
    imgsz = int(max(320, min(1280, (imgsz // 32) * 32)))
    allowed_ids = parse_class_filter(classes, include_all_coco)

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large. Max allowed is {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")

    job_id = uuid.uuid4().hex[:12]
    stem = Path(file.filename or "image").stem
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)[:40]

    orig_ext = ext if ext in (".png", ".jpg", ".jpeg", ".webp") else ".jpg"
    orig_path = OUTPUT_DIR / f"{job_id}_orig{orig_ext}"
    with open(orig_path, "wb") as f:
        f.write(raw_bytes)

    t0 = time.perf_counter()
    detections = run_yolo_on_frame(frame, conf=conf, iou=iou, imgsz=imgsz, allowed_ids=allowed_ids)
    annotated = draw_detections(frame, detections)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out_ext = ".png" if ext == ".png" else (".webp" if ext == ".webp" else ".jpg")
    out_filename = f"{job_id}_{safe_stem}_detected{out_ext}"
    out_path = OUTPUT_DIR / out_filename

    if out_ext == ".png":
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    elif out_ext == ".webp":
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_WEBP_QUALITY, 92])
    else:
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 93])

    counts: Dict[str, Dict] = {}
    delta_counts: Dict[str, int] = {}
    confs: List[float] = []
    for d in detections:
        lbl = d["label"]
        confs.append(d["confidence"])
        delta_counts[lbl] = delta_counts.get(lbl, 0) + 1
        if lbl not in counts:
            counts[lbl] = {"label": lbl, "count": 0, "color": d["color"], "max_conf": 0.0}
        counts[lbl]["count"] += 1
        counts[lbl]["max_conf"] = max(counts[lbl]["max_conf"], d["confidence"])

    record_analytics(
        media_type="image",
        filename=file.filename or out_filename,
        objects_count=len(detections),
        confidences=confs,
        class_counts_delta=delta_counts,
        processing_ms=elapsed_ms,
        fps=None,
    )

    summary = sorted(counts.values(), key=lambda x: (-x["count"], x["label"]))
    h, w = frame.shape[:2]

    return {
        "job_id": job_id,
        "filename": file.filename,
        "width": w,
        "height": h,
        "inference_ms": round(elapsed_ms, 1),
        "imgsz": imgsz,
        "conf": conf,
        "total_detections": len(detections),
        "summary": summary,
        "detections": [
            {
                "id": d["id"],
                "label": d["label"],
                "class_id": d["class_id"],
                "confidence": round(d["confidence"], 4),
                "xyxy_norm": d["xyxy_norm"],
                "color": d["color"],
            }
            for d in detections
        ],
        "original_url": f"/api/files/{orig_path.name}",
        "annotated_url": f"/api/files/{out_filename}",
        "download_url": f"/api/download/{out_filename}?name={safe_stem}_detected{out_ext}",
        "download_name": f"{safe_stem}_detected{out_ext}",
    }


def _process_video_worker(
    job_id: str,
    filename: str,
    input_path: Path,
    safe_stem: str,
    conf: float,
    iou: float,
    imgsz: int,
    frame_skip: int,
    max_width: int,
    allowed_ids: Optional[List[int]],
):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        with jobs_lock:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = "Failed to open uploaded video file."
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if src_fps <= 1 or src_fps > 120:
        src_fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    out_w, out_h = src_w, src_h
    if src_w > max_width:
        scale = max_width / float(src_w)
        out_w = int((src_w * scale) // 2 * 2)
        out_h = int((src_h * scale) // 2 * 2)

    mp4_name = f"{job_id}_{safe_stem}_detected.mp4"
    mp4_path = OUTPUT_DIR / mp4_name
    webm_name = f"{job_id}_{safe_stem}_preview.webm"
    webm_path = OUTPUT_DIR / webm_name
    live_preview_name = f"{job_id}_live.jpg"
    live_preview_path = OUTPUT_DIR / live_preview_name

    mp4_writer = cv2.VideoWriter(
        str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (out_w, out_h)
    )
    webm_writer = cv2.VideoWriter(
        str(webm_path), cv2.VideoWriter_fourcc(*"vp80"), src_fps, (out_w, out_h)
    )
    use_webm = webm_writer.isOpened()

    with jobs_lock:
        JOBS[job_id].update(
            {
                "status": "processing",
                "total_frames": total_frames,
                "width": out_w,
                "height": out_h,
                "fps": round(src_fps, 2),
                "preview_img_url": f"/api/files/{live_preview_name}",
            }
        )

    last_detections: List[Dict] = []
    class_totals: Dict[str, Dict] = {}
    delta_counts: Dict[str, int] = {}
    all_confs: List[float] = []
    unique_frame_hits = 0
    processed = 0
    inferred_count = 0
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            if processed % frame_skip == 0:
                last_detections = run_yolo_on_frame(
                    frame, conf=conf, iou=iou, imgsz=imgsz, allowed_ids=allowed_ids
                )
                inferred_count += 1
                if last_detections:
                    unique_frame_hits += 1
                for d in last_detections:
                    lbl = d["label"]
                    all_confs.append(d["confidence"])
                    delta_counts[lbl] = delta_counts.get(lbl, 0) + 1
                    if lbl not in class_totals:
                        class_totals[lbl] = {
                            "label": lbl,
                            "count": 0,
                            "color": d["color"],
                            "max_conf": 0.0,
                        }
                    class_totals[lbl]["count"] += 1
                    class_totals[lbl]["max_conf"] = max(
                        class_totals[lbl]["max_conf"], d["confidence"]
                    )

            annotated = draw_detections(frame, last_detections)
            mp4_writer.write(annotated)
            if use_webm:
                webm_writer.write(annotated)

            processed += 1

            if processed == 1 or processed % max(3, frame_skip) == 0:
                prev = annotated
                if prev.shape[1] > 800:
                    sc = 800.0 / prev.shape[1]
                    prev = cv2.resize(prev, (800, int(prev.shape[0] * sc)))
                cv2.imwrite(str(live_preview_path), prev, [cv2.IMWRITE_JPEG_QUALITY, 74])

                elapsed = max(0.001, time.perf_counter() - t_start)
                proc_fps = processed / elapsed
                progress = (processed / total_frames * 100.0) if total_frames > 0 else 0.0
                eta = (
                    ((total_frames - processed) / proc_fps)
                    if (total_frames > 0 and proc_fps > 0)
                    else 0.0
                )
                summary = sorted(class_totals.values(), key=lambda x: (-x["count"], x["label"]))

                with jobs_lock:
                    JOBS[job_id].update(
                        {
                            "processed_frames": processed,
                            "inferred_frames": inferred_count,
                            "progress": round(min(99.5, progress), 1),
                            "processing_fps": round(proc_fps, 1),
                            "elapsed_s": round(elapsed, 1),
                            "eta_s": round(max(0.0, eta), 1),
                            "summary": summary,
                            "live_ts": time.time(),
                        }
                    )
    except Exception as exc:
        with jobs_lock:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)
        return
    finally:
        cap.release()
        mp4_writer.release()
        if use_webm:
            webm_writer.release()
        try:
            input_path.unlink(missing_ok=True)
        except Exception:
            pass

    elapsed = max(0.001, time.perf_counter() - t_start)
    proc_fps = processed / elapsed
    summary = sorted(class_totals.values(), key=lambda x: (-x["count"], x["label"]))
    total_det_sum = sum(x["count"] for x in summary)
    webm_ok = use_webm and webm_path.exists() and webm_path.stat().st_size > 1000
    mp4_size = mp4_path.stat().st_size if mp4_path.exists() else 0

    record_analytics(
        media_type="video",
        filename=filename,
        objects_count=total_det_sum,
        confidences=all_confs,
        class_counts_delta=delta_counts,
        processing_ms=elapsed * 1000.0,
        fps=proc_fps,
    )

    with jobs_lock:
        JOBS[job_id].update(
            {
                "status": "done",
                "progress": 100.0,
                "processed_frames": processed,
                "inferred_frames": inferred_count,
                "total_frames": processed,
                "processing_fps": round(proc_fps, 1),
                "elapsed_s": round(elapsed, 2),
                "eta_s": 0.0,
                "summary": summary,
                "total_detections_sum": total_det_sum,
                "frames_with_objects": unique_frame_hits,
                "video_preview_url": f"/api/files/{webm_name}" if webm_ok else f"/api/files/{mp4_name}",
                "video_preview_type": "video/webm" if webm_ok else "video/mp4",
                "download_url": f"/api/download/{mp4_name}?name={safe_stem}_detected.mp4",
                "download_name": f"{safe_stem}_detected.mp4",
                "download_webm_url": (
                    f"/api/download/{webm_name}?name={safe_stem}_detected.webm" if webm_ok else None
                ),
                "download_webm_name": f"{safe_stem}_detected.webm" if webm_ok else None,
                "output_size_mb": round(mp4_size / (1024 * 1024), 2),
            }
        )


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    imgsz: int = Form(480),
    frame_skip: int = Form(4),
    max_width: int = Form(960),
    classes: Optional[str] = Form(None),
    include_all_coco: bool = Form(False),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: mp4, mkv, avi, mov.",
        )

    conf = max(0.05, min(0.95, float(conf)))
    iou = max(0.1, min(0.95, float(iou)))
    imgsz = int(max(320, min(960, (imgsz // 32) * 32)))
    frame_skip = max(1, min(10, int(frame_skip)))
    max_width = max(480, min(1920, int(max_width)))
    allowed_ids = parse_class_filter(classes, include_all_coco)

    job_id = uuid.uuid4().hex[:12]
    stem = Path(file.filename or "video").stem
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)[:40]
    input_path = UPLOAD_DIR / f"{job_id}_{safe_stem}{ext}"

    total_bytes = 0
    with open(input_path, "wb") as out_f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_VIDEO_BYTES:
                out_f.close()
                input_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Video too large. Max allowed is {MAX_VIDEO_BYTES // (1024 * 1024)} MB.",
                )
            out_f.write(chunk)

    with jobs_lock:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": file.filename,
            "status": "queued",
            "progress": 0.0,
            "processed_frames": 0,
            "total_frames": 0,
            "inferred_frames": 0,
            "processing_fps": 0.0,
            "elapsed_s": 0.0,
            "eta_s": 0.0,
            "summary": [],
            "imgsz": imgsz,
            "frame_skip": frame_skip,
            "max_width": max_width,
        }

    thread = threading.Thread(
        target=_process_video_worker,
        args=(
            job_id,
            file.filename or f"{safe_stem}{ext}",
            input_path,
            safe_stem,
            conf,
            iou,
            imgsz,
            frame_skip,
            max_width,
            allowed_ids,
        ),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(job)


@app.get("/api/files/{filename}")
def serve_output_file(filename: str):
    safe = Path(filename).name
    path = OUTPUT_DIR / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    media_type = None
    ext = path.suffix.lower()
    if ext == ".webm":
        media_type = "video/webm"
    elif ext == ".mp4":
        media_type = "video/mp4"
    elif ext == ".webp":
        media_type = "image/webp"
    return FileResponse(path, media_type=media_type)


@app.get("/api/download/{filename}")
def download_output_file(filename: str, name: Optional[str] = None):
    safe = Path(filename).name
    path = OUTPUT_DIR / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    download_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name) if name else safe
    return FileResponse(path, filename=download_name, media_type="application/octet-stream")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="root_static")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
