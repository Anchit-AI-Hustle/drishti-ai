"""Platform management routes for Drishti AI: Overview, Models, Datasets, Evaluations, Pipelines, Cameras, API Clients, Webhooks, System & Security."""

import json
import os
import platform
import secrets
import uuid
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException

from ..auth import authenticate_principal, require_roles
from ..db import append_audit, compute_sha256, get_connection, utc_now
from ..engines.evaluation_engine import run_multi_condition_evaluation
from ..schemas import ApiClientCreateRequest, CameraCreateRequest, DatasetCreateRequest, WebhookCreateRequest

router = APIRouter(prefix="/api/v1", tags=["platform"])
admin_only = require_roles(["admin", "service_client"])


@router.get("/overview")
def intelligence_overview(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    org_id = principal["org_id"]
    try:
        jobs_total = conn.execute("SELECT COUNT(*) AS c FROM processing_jobs WHERE org_id = ?", (org_id,)).fetchone()["c"]
        events_total = conn.execute("SELECT COUNT(*) AS c FROM events WHERE org_id = ?", (org_id,)).fetchone()["c"]
        precursors_total = conn.execute("SELECT COUNT(*) AS c FROM events WHERE org_id = ? AND is_precursor_risk = 1", (org_id,)).fetchone()["c"]
        tracks_total = conn.execute("SELECT COUNT(*) AS c FROM object_tracks WHERE org_id = ?", (org_id,)).fetchone()["c"]
        cameras_total = conn.execute("SELECT COUNT(*) AS c FROM cameras WHERE org_id = ?", (org_id,)).fetchone()["c"]
        active_models = conn.execute("SELECT COUNT(*) AS c FROM models WHERE status = 'active'").fetchone()["c"]
        webhooks_total = conn.execute("SELECT COUNT(*) AS c FROM webhooks WHERE org_id = ? AND active = 1", (org_id,)).fetchone()["c"]
        avg_lat_row = conn.execute("SELECT AVG(latency_ms) AS avg_l FROM processing_jobs WHERE org_id = ? AND latency_ms IS NOT NULL", (org_id,)).fetchone()
        avg_latency = round(float(avg_lat_row["avg_l"] or 0.0), 2)

        recent_events = [
            dict(r)
            for r in conn.execute(
                "SELECT id, event_category, event_type, observed_event, confidence, severity, is_precursor_risk, city, created_at FROM events WHERE org_id = ? ORDER BY created_at DESC LIMIT 8",
                (org_id,),
            ).fetchall()
        ]
        return {
            "kpis": {
                "processing_jobs": jobs_total,
                "events_detected": events_total,
                "precursor_risks": precursors_total,
                "object_tracks": tracks_total,
                "cameras_registered": cameras_total,
                "active_local_models": active_models,
                "active_webhooks": webhooks_total,
                "avg_latency_ms": avg_latency,
            },
            "recent_events": recent_events,
            "runtime_mode": "cpu_local_zero_cost",
        }
    finally:
        conn.close()


@router.get("/models")
def list_models(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    try:
        models = [dict(r) for r in conn.execute("SELECT * FROM models ORDER BY status, modality").fetchall()]
        versions = [dict(r) for r in conn.execute("SELECT * FROM model_versions").fetchall()]
        return {"models": models, "versions": versions}
    finally:
        conn.close()


@router.get("/datasets")
def list_datasets(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM datasets WHERE org_id = ? ORDER BY created_at DESC", (principal["org_id"],)).fetchall()]
        for r in rows:
            r["conditions"] = json.loads(r.pop("conditions_json", "[]"))
        return {"datasets": rows}
    finally:
        conn.close()


@router.post("/datasets", status_code=201)
def create_dataset(body: DatasetCreateRequest, principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    now = utc_now()
    did = f"dset_{uuid.uuid4().hex[:10]}"
    try:
        conn.execute(
            """
            INSERT INTO datasets (id, org_id, name, modality, license, source_type, sample_count, conditions_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (did, principal["org_id"], body.name, body.modality, body.license, body.source_type, body.sample_count, json.dumps(body.conditions), now),
        )
        append_audit(conn, principal["org_id"], principal["sub"], principal["role"], "create_dataset", "dataset", did, {"name": body.name})
        conn.commit()
        return {"id": did, "name": body.name, "created_at": now}
    finally:
        conn.close()


@router.get("/evaluations")
def list_evaluations(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM evaluations WHERE org_id = ? ORDER BY created_at DESC LIMIT 50", (principal["org_id"],)).fetchall()]
        for r in rows:
            r["details"] = json.loads(r.pop("details_json", "{}"))
        return {"evaluations": rows}
    finally:
        conn.close()


@router.post("/evaluations/run")
def run_evaluation_suite(principal: Dict[str, Any] = Depends(authenticate_principal)):
    report = run_multi_condition_evaluation()
    conn = get_connection()
    now = utc_now()
    org_id = principal["org_id"]
    try:
        for cond in report["by_condition"]:
            eid = f"eval_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO evaluations
                    (id, org_id, model_id, dataset_name, condition, precision_score, recall_score, fpr, fnr, avg_latency_ms, throughput_fps, ece_calibration, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    org_id,
                    report["model_id"],
                    report["dataset"],
                    cond["condition"],
                    cond["precision"],
                    cond["recall"],
                    cond["fpr"],
                    cond["fnr"],
                    cond["avg_latency_ms"],
                    cond["throughput_fps"],
                    cond["ece_calibration"],
                    json.dumps(cond["cases"]),
                    now,
                ),
            )
        append_audit(conn, org_id, principal["sub"], principal["role"], "run_evaluation", "model", report["model_id"], report["overall"])
        conn.commit()
    finally:
        conn.close()
    return report


@router.get("/pipelines/jobs")
def list_processing_jobs(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, asset_id, pipeline_type, status, model_id, latency_ms, fps, error_message, created_at, completed_at FROM processing_jobs WHERE org_id = ? ORDER BY created_at DESC LIMIT 60",
                (principal["org_id"],),
            ).fetchall()
        ]
        return {"jobs": rows}
    finally:
        conn.close()


@router.get("/cameras")
def list_cameras(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM cameras WHERE org_id = ? ORDER BY created_at DESC", (principal["org_id"],)).fetchall()]
        return {"cameras": rows}
    finally:
        conn.close()


@router.post("/cameras", status_code=201)
def create_camera(body: CameraCreateRequest, principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    now = utc_now()
    cid = f"dcam_{uuid.uuid4().hex[:8]}"
    try:
        conn.execute(
            """
            INSERT INTO cameras (id, org_id, name, city, lat, lon, stream_protocol, legal_auth_ref, calibrated_homography, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (cid, principal["org_id"], body.name, body.city, body.lat, body.lon, body.stream_protocol, body.legal_auth_ref, 1 if body.calibrated_homography else 0, now),
        )
        append_audit(conn, principal["org_id"], principal["sub"], principal["role"], "register_camera", "camera", cid, {"legal_auth_ref": body.legal_auth_ref})
        conn.commit()
        return {"id": cid, "status": "awaiting_authorized_credentials", "created_at": now}
    finally:
        conn.close()


@router.get("/evidence")
def list_evidence(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    try:
        assets = [dict(r) for r in conn.execute("SELECT * FROM media_assets WHERE org_id = ? ORDER BY created_at DESC LIMIT 50", (principal["org_id"],)).fetchall()]
        return {"evidence_assets": assets}
    finally:
        conn.close()


@router.get("/api-clients")
def list_api_clients(principal: Dict[str, Any] = Depends(admin_only)):
    conn = get_connection()
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, org_id, name, key_prefix, scopes_json, rate_limit_per_min, request_count, last_used_at, revoked, created_at FROM api_clients WHERE org_id = ? ORDER BY created_at DESC",
                (principal["org_id"],),
            ).fetchall()
        ]
        for r in rows:
            r["scopes"] = json.loads(r.pop("scopes_json", "[]"))
        return {"api_clients": rows}
    finally:
        conn.close()


@router.post("/api-clients", status_code=201)
def create_api_client(body: ApiClientCreateRequest, principal: Dict[str, Any] = Depends(admin_only)):
    conn = get_connection()
    now = utc_now()
    cid = f"cli_{uuid.uuid4().hex[:10]}"
    raw_key = f"drishti_live_{secrets.token_hex(16)}"
    try:
        conn.execute(
            """
            INSERT INTO api_clients (id, org_id, name, key_prefix, key_hash, scopes_json, rate_limit_per_min, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (cid, principal["org_id"], body.name, raw_key[:16], compute_sha256(raw_key), json.dumps(body.scopes), body.rate_limit_per_min, now),
        )
        append_audit(conn, principal["org_id"], principal["sub"], principal["role"], "create_api_client", "api_client", cid, {"name": body.name})
        conn.commit()
        return {"id": cid, "name": body.name, "api_key_once": raw_key, "scopes": body.scopes, "created_at": now}
    finally:
        conn.close()


@router.get("/webhooks")
def list_webhooks(principal: Dict[str, Any] = Depends(admin_only)):
    conn = get_connection()
    try:
        hooks = [
            dict(r)
            for r in conn.execute(
                "SELECT id, org_id, name, target_url, events_json, active, created_at FROM webhooks WHERE org_id = ? ORDER BY created_at DESC",
                (principal["org_id"],),
            ).fetchall()
        ]
        for h in hooks:
            h["events"] = json.loads(h.pop("events_json", "[]"))
        deliveries = [
            dict(r)
            for r in conn.execute(
                "SELECT id, webhook_id, event_id, event_type, status, http_status, attempts, latency_ms, created_at FROM webhook_deliveries ORDER BY created_at DESC LIMIT 40"
            ).fetchall()
        ]
        return {"webhooks": hooks, "deliveries": deliveries}
    finally:
        conn.close()


@router.post("/webhooks", status_code=201)
def register_webhook(body: WebhookCreateRequest, principal: Dict[str, Any] = Depends(admin_only)):
    if not (body.target_url.startswith("http://") or body.target_url.startswith("https://")):
        raise HTTPException(status_code=400, detail="target_url must start with http:// or https://")
    conn = get_connection()
    now = utc_now()
    wid = f"whk_{uuid.uuid4().hex[:10]}"
    try:
        conn.execute(
            """
            INSERT INTO webhooks (id, org_id, name, target_url, secret, events_json, active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (wid, principal["org_id"], body.name, body.target_url, body.secret, json.dumps(body.events), now),
        )
        append_audit(conn, principal["org_id"], principal["sub"], principal["role"], "register_webhook", "webhook", wid, {"target_url": body.target_url})
        conn.commit()
        return {"id": wid, "name": body.name, "target_url": body.target_url, "events": body.events, "created_at": now}
    finally:
        conn.close()


@router.get("/system/monitoring")
def system_monitoring(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    try:
        job_stats = conn.execute(
            "SELECT COUNT(*) AS total, AVG(latency_ms) AS avg_ms, AVG(fps) AS avg_fps FROM processing_jobs WHERE org_id = ?",
            (principal["org_id"],),
        ).fetchone()
        return {
            "service": "drishti-ai",
            "api_version": "v1",
            "host": {
                "os": platform.system(),
                "arch": platform.machine(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count() or 1,
                "gpu_available": False,
                "inference_mode": "cpu_fallback_opencv_numpy",
            },
            "throughput_telemetry": {
                "jobs_completed": job_stats["total"],
                "avg_latency_ms": round(float(job_stats["avg_ms"] or 0.0), 2),
                "avg_fps": round(float(job_stats["avg_fps"] or 0.0), 2),
            },
            "hardware_guidance": "CPU-only host supports single-stream/batched OpenCV + spectral audio analysis. Multi-stream 1080p YOLO/Qwen-VL/Whisper requires GPU workers.",
        }
    finally:
        conn.close()


@router.get("/security/audit-logs")
def get_audit_logs(principal: Dict[str, Any] = Depends(authenticate_principal)):
    conn = get_connection()
    try:
        logs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM audit_logs WHERE org_id = ? ORDER BY rowid DESC LIMIT 60",
                (principal["org_id"],),
            ).fetchall()
        ]
        # Verify hash chain integrity
        all_rows = conn.execute("SELECT id, prev_hash, entry_hash FROM audit_logs ORDER BY rowid ASC").fetchall()
        chain_valid = True
        prev = "0" * 64
        for row in all_rows:
            if row["prev_hash"] != prev:
                chain_valid = False
                break
            prev = row["entry_hash"]
        return {
            "audit_logs": logs,
            "hash_chain_verified": chain_valid,
            "privacy_controls": {
                "facial_recognition_enabled": False,
                "covert_lip_reading_enabled": False,
                "emotion_profiling_enabled": False,
                "tenant_isolation": "enforced_by_org_id",
                "human_verification_required": True,
            },
        }
    finally:
        conn.close()
