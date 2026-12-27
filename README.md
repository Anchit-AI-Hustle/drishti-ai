# Drishti AI

**Advanced Visual Intelligence, Environmental Understanding & Situational Awareness Platform**

Production domain target: `https://drishti-ai.anchit-tandon.com`

## Overview
Drishti AI is a standalone, multi-tenant intelligence engine exposing versioned REST APIs (`/api/v1/...`), signed HMAC-SHA256 webhooks, and a 17-module enterprise dashboard. Downstream platforms such as **Make India Safe** consume Drishti AI's visual, temporal, audio, and geospatial intelligence via authenticated API keys without duplicating AI infrastructure.

## Key Capabilities
- **Visual & Temporal Intelligence (`backend/app/engines/vision_engine.py`)**: Real CPU-executable OpenCV HOG + contour detection, persistent IoU/centroid multi-object tracking, dense Farneback optical flow wrong-way detection, HSV flame-band/plume analysis, proactive Time-to-Collision (TTC) precursor risk assessment, temporal event sequence reconstruction, and grounded Visual Q&A.
- **Audio Intelligence (`backend/app/engines/audio_engine.py`)**: Real WAV/PCM FFT spectral analysis, RMS/ZCR VAD, impact/distress/siren event classification, and an honest `faster-whisper` STT adapter that never fabricates dialogue.
- **Visual Speech Recognition Research (`backend/app/engines/vsr_engine.py`)**: Real face/mouth ROI pixel-height, Laplacian sharpness, lighting, and consent policy gate (blocks covert private speech reconstruction and low-resolution CCTV lip-reading).
- **Geospatial Intelligence (`backend/app/engines/geospatial_engine.py`)**: Haversine distance, spatial hotspot clustering, multi-camera spatio-temporal correlation, and GeoJSON export.
- **Evaluation Centre (`backend/app/engines/evaluation_engine.py`)**: Multi-condition benchmark measuring Precision, Recall, FPR, FNR, Latency (ms), FPS, and ECE calibration across daylight, low-light night, fog, and crowded scenes.

## Quick Start
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8001
```
Open `http://127.0.0.1:8001/` for the 17-module dashboard and `http://127.0.0.1:8001/api/docs` for interactive OpenAPI documentation.

## Running Tests
```bash
python3 -m unittest discover -s tests -v
```

## Environment Variables
| Variable | Purpose | Default |
|---|---|---|
| `DRISHTI_DB_PATH` | SQLite WAL file path | `backend/data/drishti_ai.db` |
| `DRISHTI_JWT_SECRET` | HMAC-SHA256 signing secret for user tokens | Dev default (override in prod) |
| `DRISHTI_ADMIN_PASSWORD` | Initial admin password | Dev default (override in prod) |
| `DRISHTI_MIS_SERVICE_KEY` | Service API key for Make India Safe | Dev default (override in prod) |
| `DRISHTI_CORS_ORIGINS` | Comma-separated CORS origins | Localhost + production domains |

## Hardware & Limitations
- CPU-only hosts execute OpenCV + NumPy pipelines in real time for single-stream or batched sequences.
- Multi-stream 1080p YOLO/RT-DETR/Qwen-VL/Whisper/AV-HuBERT inference requires dedicated GPU workers.
- Facial recognition, demographic profiling, emotion-based mental state inference, and covert lip-reading are disabled by design.
