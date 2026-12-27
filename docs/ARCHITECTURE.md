# Drishti AI - System Architecture

## Overview

Drishti AI (`https://drishti-ai.anchit-tandon.com`) is a standalone, multi-tenant Visual Intelligence, Environmental Understanding, and Situational Awareness platform. It exposes authenticated, versioned REST APIs (`/api/v1/...`) and signed webhooks so downstream platforms such as **Make India Safe** can consume observable visual, temporal, spatial, audio, and geospatial intelligence without duplicating AI processing infrastructure.

## Core Design Principles

1. **Observable Facts vs. Interpretations**: Every API response separates raw observable detections/trajectories from higher-level risk interpretations and includes explicit confidence, uncertainty, quality limitations, and `requires_human_verification: true`.
2. **Temporal Sequence Understanding**: Multi-frame tracking (IoU + velocity association) and sequence state machines analyze how objects move and interact over time (approach, convergence, collision/fall, wrong-way flow, dwell, plume growth) rather than treating frames independently.
3. **Zero-Cost-First Local Inference**: Runs real CPU-executable OpenCV + NumPy computer vision, optical flow, spectral audio analysis, and lip-ROI VSR quality gating out of the box, with pluggable adapters for ONNX/YOLO, Whisper, and AV-HuBERT when GPU/model weights are provisioned.
4. **Privacy & Legal Safeguards**:
   - No covert facial recognition or identity tracking.
   - No emotion-based mental state inference or demographic/appearance-based criminal profiling.
   - Visual speech recognition strictly enforces resolution/occlusion/authorization gates and never fabricates transcripts.
   - Tenant isolation (`org_id`), RBAC, SHA-256 evidence integrity, and hash-chained immutable audit logs.

## Architecture Diagram

```
+-------------------------------------------------------------------+
|                        DRISHTI AI PLATFORM                        |
|                                                                   |
|  [Web Dashboard - 17 Modules]  <--->  [FastAPI /api/v1 Gateway]   |
|                                        |  Auth (JWT + API Keys)   |
|                                        |  Rate Limit & Idempotency|
|                                        v                          |
|  +-------------------------------------------------------------+  |
|  |                  INTELLIGENCE ENGINES                       |  |
|  |  1. Vision Engine (OpenCV HOG/Contours, IoU Tracker, Flow)  |  |
|  |  2. Temporal & Precursor Engine (TTC, Sequence State Mach.) |  |
|  |  3. Audio Engine (WAV FFT/STFT VAD, Distress/Impulse/Siren) |  |
|  |  4. VSR Research Engine (Mouth ROI Quality & Occlusion Gate)|  |
|  |  5. Geospatial Engine (Haversine, Clustering, Correlation)  |  |
|  |  6. Evaluation Engine (Synthetic Stress & Calibration)      |  |
|  +-------------------------------------------------------------+  |
|                                        |                          |
|                                        v                          |
|  [SQLite WAL / PostgreSQL]   [Signed Webhook Dispatcher (HMAC)]   |
+-------------------------------------------------------------------+
                                         |
                     Authenticated API + Signed Webhooks
                                         v
+-------------------------------------------------------------------+
|                        MAKE INDIA SAFE                            |
|   Incident Triage -> Mandatory Human Review -> Emergency Ops      |
+-------------------------------------------------------------------+
```

## Inter-Service Contract (Drishti AI <-> Make India Safe)

- **Authentication**: Service API key in `X-Drishti-API-Key` header + API version `X-Drishti-API-Version: v1`.
- **Idempotency**: `Idempotency-Key` header prevents duplicate job or incident creation on retries.
- **Webhook Security**: Outbound webhooks from Drishti AI include:
  - `X-Drishti-Event`: e.g. `event.detected`
  - `X-Drishti-Delivery`: unique delivery UUID
  - `X-Drishti-Timestamp`: ISO-8601 UTC timestamp
  - `X-Drishti-Signature`: `sha256=<HMAC-SHA256(secret, timestamp + "." + raw_body)>`
- **Retry Policy**: Failed deliveries are recorded in `webhook_deliveries` with status code, latency, and retry counter, supporting automatic retry and manual replay.

## Hardware & Throughput Honesty

On a 4-vCPU CPU-only host (no GPU):
- OpenCV HOG + contour + optical flow + tracking runs at ~15 to 90 FPS depending on resolution (320x240 to 640x480) for single-stream or batched frame-sequence analysis.
- Real-time multi-camera 1080p YOLO/Qwen-VL/Whisper inference requires dedicated GPU nodes (e.g. NVIDIA L4/T4/A10G). CPU fallback is clearly surfaced in `/api/v1/system/health` and `/api/v1/models`.
