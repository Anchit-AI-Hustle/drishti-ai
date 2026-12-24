"""FastAPI entrypoint for Drishti AI - Visual Intelligence & Situational Awareness Platform."""

import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .db import init_db
from .routers import auth, intelligence, platform

app = FastAPI(
    title="Drishti AI Intelligence API",
    version="1.0.0",
    description="Standalone Visual Intelligence, Temporal Event Understanding, Audio/VSR Research & Geospatial Awareness Platform.",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

allowed_origins = [
    o.strip()
    for o in os.environ.get(
        "DRISHTI_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8001,http://127.0.0.1:8001,http://localhost:8000,http://127.0.0.1:8000,https://drishti-ai.anchit-tandon.com,https://make-india-safe.anchit-tandon.com",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)
_RATE_LIMIT = int(os.environ.get("DRISHTI_RATE_LIMIT_PER_MIN", "240"))


@app.middleware("http")
async def security_and_rate_limit(request: Request, call_next):
    if request.url.path not in ("/health", "/api/v1/health"):
        ip = request.client.host if request.client else "local"
        now = time.time()
        bucket = _RATE_BUCKETS[ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= _RATE_LIMIT:
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})
        bucket.append(now)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Drishti-API-Version"] = "v1"
    return response


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/health")
@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "service": "drishti-ai",
        "api_version": "v1",
        "inference_runtime": "opencv_numpy_cpu",
        "gpu_available": False,
        "privacy_guardrails": "active",
    }


app.include_router(auth.router)
app.include_router(intelligence.router)
app.include_router(platform.router)

web_dir = Path(__file__).resolve().parent.parent.parent / "web"
if web_dir.exists():
    app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")
