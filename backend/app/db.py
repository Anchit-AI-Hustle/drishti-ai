"""SQLite WAL database layer, schema, migrations, seeding, and immutable audit logging for Drishti AI."""

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "drishti_ai.db"
_DB_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path() -> str:
    return os.environ.get("DRISHTI_DB_PATH", str(DEFAULT_DB_PATH))


def get_connection() -> sqlite3.Connection:
    db_path = get_db_path()
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def compute_sha256(payload: Any) -> str:
    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS organisations (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    slug TEXT UNIQUE NOT NULL,
    plan_tier TEXT NOT NULL DEFAULT 'open_source_local',
    retention_days INTEGER NOT NULL DEFAULT 90,
    privacy_policy_ref TEXT NOT NULL DEFAULT 'DPDP-2023-STANDARD',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    permissions_json TEXT NOT NULL DEFAULT '[]',
    mfa_enabled INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS api_clients (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT UNIQUE NOT NULL,
    scopes_json TEXT NOT NULL DEFAULT '["read","analyze","webhooks"]',
    rate_limit_per_min INTEGER NOT NULL DEFAULT 120,
    request_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT,
    revoked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS data_sources (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    legal_basis TEXT NOT NULL,
    owner_verified INTEGER NOT NULL DEFAULT 1,
    retention_days INTEGER NOT NULL DEFAULT 90,
    status TEXT NOT NULL DEFAULT 'active',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cameras (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    data_source_id TEXT,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    stream_protocol TEXT NOT NULL DEFAULT 'RTSP',
    legal_auth_ref TEXT NOT NULL,
    calibrated_homography INTEGER NOT NULL DEFAULT 0,
    expected_flow_dx REAL NOT NULL DEFAULT 1.0,
    expected_flow_dy REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'awaiting_authorized_credentials',
    created_at TEXT NOT NULL,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS media_assets (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    camera_id TEXT,
    media_type TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    duration_sec REAL,
    width INTEGER,
    height INTEGER,
    legal_basis TEXT NOT NULL DEFAULT 'authorized_analysis',
    retention_days INTEGER NOT NULL DEFAULT 90,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS processing_jobs (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    asset_id TEXT,
    pipeline_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    model_id TEXT,
    latency_ms REAL,
    fps REAL,
    result_summary_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_jobs_org_status ON processing_jobs(org_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS detection_results (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    frame_index INTEGER NOT NULL DEFAULT 0,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_json TEXT NOT NULL,
    attributes_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES processing_jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_detections_job ON detection_results(job_id, frame_index);

CREATE TABLE IF NOT EXISTS object_tracks (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    track_uid TEXT NOT NULL,
    label TEXT NOT NULL,
    first_frame INTEGER NOT NULL,
    last_frame INTEGER NOT NULL,
    velocity_x REAL NOT NULL,
    velocity_y REAL NOT NULL,
    speed_px_per_frame REAL NOT NULL,
    trajectory_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES processing_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    job_id TEXT,
    camera_id TEXT,
    event_category TEXT NOT NULL,
    event_type TEXT NOT NULL,
    observed_event TEXT NOT NULL,
    ai_interpretation TEXT NOT NULL,
    confidence REAL NOT NULL,
    uncertainty_note TEXT NOT NULL,
    severity TEXT NOT NULL,
    is_precursor_risk INTEGER NOT NULL DEFAULT 0,
    sequence_steps_json TEXT NOT NULL DEFAULT '[]',
    supporting_evidence_json TEXT NOT NULL DEFAULT '{}',
    evidence_sha256 TEXT NOT NULL,
    lat REAL,
    lon REAL,
    city TEXT,
    verification_status TEXT NOT NULL DEFAULT 'pending_human_verification',
    created_at TEXT NOT NULL,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_org_cat ON events(org_id, event_category, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_geo ON events(lat, lon);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    modality TEXT NOT NULL,
    runtime TEXT NOT NULL,
    license TEXT NOT NULL,
    status TEXT NOT NULL,
    hardware_requirement TEXT NOT NULL,
    description TEXT NOT NULL,
    limitations TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    version TEXT NOT NULL,
    weights_source TEXT NOT NULL,
    quantization TEXT NOT NULL DEFAULT 'fp32_cpu',
    is_active INTEGER NOT NULL DEFAULT 1,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    name TEXT NOT NULL,
    modality TEXT NOT NULL,
    license TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'synthetic_authorized',
    sample_count INTEGER NOT NULL DEFAULT 0,
    conditions_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    condition TEXT NOT NULL,
    precision_score REAL NOT NULL,
    recall_score REAL NOT NULL,
    fpr REAL NOT NULL,
    fnr REAL NOT NULL,
    avg_latency_ms REAL NOT NULL,
    throughput_fps REAL NOT NULL,
    ece_calibration REAL NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS webhooks (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    name TEXT NOT NULL,
    target_url TEXT NOT NULL,
    secret TEXT NOT NULL,
    events_json TEXT NOT NULL DEFAULT '["event.detected","precursor.risk"]',
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    FOREIGN KEY (org_id) REFERENCES organisations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id TEXT PRIMARY KEY,
    webhook_id TEXT NOT NULL,
    event_id TEXT,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL,
    http_status INTEGER,
    attempts INTEGER NOT NULL DEFAULT 1,
    latency_ms REAL,
    payload_json TEXT NOT NULL,
    response_body TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (webhook_id) REFERENCES webhooks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    idem_key TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT,
    detail_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_org_time ON audit_logs(org_id, created_at DESC);
"""


def append_audit(
    conn: sqlite3.Connection,
    org_id: str,
    actor_id: str,
    actor_role: str,
    action: str,
    target_type: str,
    target_id: Optional[str],
    detail: Dict[str, Any],
) -> str:
    row = conn.execute(
        "SELECT entry_hash FROM audit_logs ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    prev_hash = row["entry_hash"] if row else "0" * 64
    now = utc_now()
    detail_str = json.dumps(detail, sort_keys=True)
    entry_id = f"aud_{uuid.uuid4().hex[:12]}"
    entry_hash = compute_sha256(
        f"{prev_hash}|{entry_id}|{org_id}|{actor_id}|{action}|{target_type}|{target_id}|{detail_str}|{now}"
    )
    conn.execute(
        """
        INSERT INTO audit_logs
            (id, org_id, actor_id, actor_role, action, target_type, target_id, detail_json, prev_hash, entry_hash, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (entry_id, org_id, actor_id, actor_role, action, target_type, target_id, detail_str, prev_hash, entry_hash, now),
    )
    return entry_id


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt = salt or os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def init_db() -> None:
    with _DB_LOCK:
        conn = get_connection()
        try:
            conn.executescript(SCHEMA_SQL)
            now = utc_now()

            # 1. Default Organisation
            org_id = "org_drishti_default"
            conn.execute(
                """
                INSERT OR IGNORE INTO organisations (id, name, slug, plan_tier, retention_days, privacy_policy_ref, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (org_id, "Drishti AI Core Research & Safety Org", "drishti-core", "open_source_local", 90, "DPDP-2023-STANDARD", now),
            )

            # 2. Seed Users (override defaults via env in production)
            admin_pw = os.environ.get("DRISHTI_ADMIN_PASSWORD", "DrishtiAdmin@2026")
            analyst_pw = os.environ.get("DRISHTI_ANALYST_PASSWORD", "DrishtiAnalyst@2026")
            users = [
                ("usr_admin_01", org_id, "admin@drishti-ai.anchit-tandon.com", "Drishti Platform Admin", _hash_password(admin_pw), "admin", '["*"]'),
                ("usr_analyst_01", org_id, "analyst@drishti-ai.anchit-tandon.com", "Drishti Intelligence Analyst", _hash_password(analyst_pw), "analyst", '["read","analyze","evaluate"]'),
            ]
            for uid, oid, email, name, pwh, role, perms in users:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO users (id, org_id, email, full_name, password_hash, role, permissions_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (uid, oid, email, name, pwh, role, perms, now),
                )

            # 3. Seed Service API Client for Make India Safe integration
            mis_api_key = os.environ.get("DRISHTI_MIS_SERVICE_KEY", "drishti_live_mis_integration_key_2026")
            conn.execute(
                """
                INSERT OR IGNORE INTO api_clients (id, org_id, name, key_prefix, key_hash, scopes_json, rate_limit_per_min, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "cli_make_india_safe",
                    org_id,
                    "Make India Safe Platform Integration",
                    mis_api_key[:14],
                    compute_sha256(mis_api_key),
                    '["read","analyze","geospatial","webhooks","events"]',
                    300,
                    now,
                ),
            )

            # 4. Seed Models Registry (honest runtime & hardware declarations)
            models = [
                (
                    "mdl_opencv_vision_v1",
                    "Drishti-Vision-CPU-v1 (OpenCV HOG + Contour + Farneback Flow)",
                    "vision",
                    "opencv_cpu_active",
                    "Apache-2.0 / BSD-3",
                    "active",
                    "CPU (4+ cores, 15-90 FPS @ 320x240-640x480)",
                    "Local CPU-executable object detection, IoU multi-object tracking, optical flow wrong-way detection, HSV fire/smoke detection, and temporal sequence reconstruction.",
                    "Lower recall on heavily occluded small objects compared to GPU YOLO/RT-DETR; speed estimates require calibrated homography.",
                ),
                (
                    "mdl_yolo_onnx_adapter",
                    "YOLOv8 / RT-DETR ONNX Adapter",
                    "vision",
                    "onnx_optional_weights",
                    "AGPL-3.0 / Apache-2.0",
                    "awaiting_weights_or_gpu",
                    "GPU recommended (NVIDIA T4/L4) or ONNX Runtime CPU",
                    "Pluggable adapter for multi-class vehicle/pedestrian/helmet detection when local ONNX weights are mounted via DRISHTI_YOLO_ONNX_PATH.",
                    "Requires model weight download and GPU for multi-stream real-time 1080p inference.",
                ),
                (
                    "mdl_spectral_audio_v1",
                    "Drishti-Audio-Spectral-v1 (FFT/STFT VAD + Acoustic Event)",
                    "audio",
                    "numpy_cpu_active",
                    "MIT",
                    "active",
                    "CPU (real-time > 20x audio duration)",
                    "Real WAV/PCM voice activity detection, impulse/impact detection, distress frequency band energy analysis, and siren harmonic sweep detection.",
                    "Does not perform speech-to-text without faster-whisper weights; requires authorized audio input.",
                ),
                (
                    "mdl_whisper_stt_adapter",
                    "faster-whisper Multilingual Indian STT Adapter",
                    "audio",
                    "optional_local_weights",
                    "MIT",
                    "awaiting_weights_or_gpu",
                    "CPU (small/base quantized) or GPU (large-v3)",
                    "Supports Indian English and Indian languages transcription with speaker diarisation metadata when faster-whisper is installed.",
                    "Never fabricates transcripts when weights are absent or audio SNR is below threshold.",
                ),
                (
                    "mdl_vsr_gate_v1",
                    "Drishti-VSR-QualityGate-v1 (Lip ROI + AV-HuBERT Research Adapter)",
                    "visual_speech",
                    "opencv_cpu_active",
                    "MIT / Academic Research",
                    "research_gated",
                    "CPU for quality gating; GPU required for AV-HuBERT / Auto-AVSR inference",
                    "Evaluates face/mouth ROI pixel height, sharpness, lighting, and occlusion before permitting authorized visual speech recognition.",
                    "Ordinary distant CCTV cannot reliably reconstruct speech; covert private conversation reconstruction is strictly disabled.",
                ),
                (
                    "mdl_temporal_precursor_v1",
                    "Drishti-Precursor-Temporal-v1 (TTC & Sequence State Machine)",
                    "multimodal_temporal",
                    "python_numpy_active",
                    "MIT",
                    "active",
                    "CPU (< 2 ms per tracked frame)",
                    "Trajectory-based Time-to-Collision (TTC), confrontation escalation cues, crowd bottleneck velocity drop, and fire plume growth rate estimation.",
                    "Outputs risk assessments with explicit uncertainty, never guaranteed predictions or legal conclusions.",
                ),
            ]
            for m in models:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO models
                        (id, name, modality, runtime, license, status, hardware_requirement, description, limitations, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (*m, now),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO model_versions (id, model_id, version, weights_source, quantization, is_active, created_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (f"mv_{m[0]}", m[0], "1.0.0", m[3], "fp32_cpu", now),
                )

            # 5. Seed Authorised Data Sources & Cameras
            conn.execute(
                """
                INSERT OR IGNORE INTO data_sources (id, org_id, name, source_type, legal_basis, owner_verified, retention_days, status, created_at)
                VALUES (?, ?, ?, ?, ?, 1, 90, 'active', ?)
                """,
                ("ds_synth_eval", org_id, "Drishti Authorized Synthetic Validation Suite", "synthetic_benchmark", "INTERNAL-QA-AUTH-2026", now),
            )
            cameras = [
                ("dcam_ncr_01", org_id, "ds_synth_eval", "DND Flyway Gantry Cam 04", "Noida", 28.5701, 77.3112, "RTSP", "UP-ICCC-2026-041", 1, 1.0, 0.0),
                ("dcam_blr_01", org_id, "ds_synth_eval", "Silk Board Arterial Cam 02", "Bengaluru", 12.9177, 77.6238, "RTSP", "BTP-BLR-2026-205", 0, 1.0, 0.0),
                ("dcam_mum_01", org_id, "ds_synth_eval", "Western Express Highway Km 14", "Mumbai", 19.1136, 72.8697, "RTSP", "MMRDA-MH-2026-088", 1, 0.0, 1.0),
                ("dcam_del_01", org_id, "ds_synth_eval", "Connaught Place Outer Circle 07", "Delhi", 28.6315, 77.2167, "RTSP", "DP-ICCC-2026-112", 0, 1.0, 0.0),
            ]
            for c in cameras:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO cameras
                        (id, org_id, data_source_id, name, city, lat, lon, stream_protocol, legal_auth_ref, calibrated_homography, expected_flow_dx, expected_flow_dy, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (*c, now),
                )

            # 6. Seed Dataset Registry
            conn.execute(
                """
                INSERT OR IGNORE INTO datasets (id, org_id, name, modality, license, source_type, sample_count, conditions_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "dset_synthetic_multicond_v1",
                    org_id,
                    "Drishti Multi-Condition Synthetic Vision Suite v1",
                    "video_sequence",
                    "MIT (Synthetic)",
                    "synthetic_authorized",
                    10,
                    json.dumps(["daylight_clear", "low_light_night", "fog_low_contrast", "crowded_scene", "normal_benign"]),
                    now,
                ),
            )

            conn.commit()
        finally:
            conn.close()
