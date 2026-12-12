# Production Dockerfile for VISION AI Python YOLO Backend
# Deploy to Hugging Face Spaces (Docker), Render, Railway, or Fly.io
# (PyTorch + Ultralytics + OpenCV + best (2).pt exceed Vercel's 250 MB serverless limit.)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOST=0.0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY static ./static

# Mount or copy your trained YOLO weights into /app/models/best (2).pt
# and set MODEL_PATH=/app/models/best (2).pt as an environment variable.
RUN mkdir -p /app/models /app/uploads /app/outputs

EXPOSE 7860

CMD ["python", "app.py"]
