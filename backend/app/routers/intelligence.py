"""Core Visual, Video, Audio, VSR, Tracking, Spatial, VQA & Geospatial Intelligence API v1."""

import base64
import json
import uuid
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile

from ..auth import authenticate_principal
from ..db import append_audit, compute_sha256, get_connection, utc_now
from ..engines.audio_engine import analyze_wav_bytes, generate_synthetic_audio_wav
from ..engines.geospatial_engine import cluster_hotspots, correlate_multicamera_events, events_to_geojson
from ..engines.vision_engine import (
    analyze_frame_sequence,
    analyze_image_bytes,
    answer_visual_question,
    generate_synthetic_scenario_frames,
)
from ..engines.vsr_engine import VSR_ARCHITECTURE_MATRIX, evaluate_vsr_suitability
from ..schemas import SyntheticAudioRequest, SyntheticVideoAnalysisRequest, VisualQuestionRequest
from ..webhooks import dispatch_webhooks_for_event

router = APIRouter(prefix="/api/v1", tags=["intelligence"])


def _persist_events(
    conn,
    org_id: str,
    job_id: str,
    camera_id: Optional[str],
    city: str,
    lat: Optional[float],
    lon: Optional[float],
    events: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    stored: List[Dict[str, Any]] = []
    now = utc_now()
    for ev in events:
        eid = f"ev_{uuid.uuid4().hex[:12]}"
        evidence_obj = {
            "job_id": job_id,
            "camera_id": camera_id,
            "observed_event": ev["observed_event"],
            "sequence_steps": ev.get("sequence_steps", []),
        }
        ev_sha = compute_sha256(evidence_obj)
        conn.execute(
            """
            INSERT INTO events
                (id, org_id, job_id, camera_id, event_category, event_type, observed_event, ai_interpretation,
                 confidence, uncertainty_note, severity, is_precursor_risk, sequence_steps_json,
                 supporting_evidence_json, evidence_sha256, lat, lon, city, verification_status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_human_verification', ?)
            """,
            (
                eid,
                org_id,
                job_id,
                camera_id,
                ev["event_category"],
                ev["event_type"],
                ev["observed_event"],
                ev["ai_interpretation"],
                float(ev["confidence"]),
                ev.get("uncertainty_note", "Requires human verification."),
                ev["severity"],
                1 if ev.get("is_precursor_risk") else 0,
                json.dumps(ev.get("sequence_steps", [])),
                json.dumps(evidence_obj),
                ev_sha,
                lat,
                lon,
                city,
                now,
            ),
        )
        stored.append({
            "id": eid,
            "job_id": job_id,
            "camera_id": camera_id,
            "city": city,
            "lat": lat,
            "lon": lon,
            "evidence_sha256": ev_sha,
            "verification_status": "pending_human_verification",
            "created_at": now,
            **ev,
        })
    return stored


@router.post("/analyze/image")
async def analyze_image_endpoint(
    file: UploadFile = File(...),
    camera_id: Optional[str] = Form(default=None),
    city: str = Form(default="Noida"),
    lat: float = Form(default=28.5701),
    lon: float = Form(default=77.3112),
    dispatch_webhooks: bool = Form(default=True),
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    raw = await file.read()
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image must be non-empty and <= 15 MB")

    try:
        analysis = analyze_image_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    conn = get_connection()
    now = utc_now()
    org_id = principal["org_id"]
    asset_id = f"ast_{uuid.uuid4().hex[:10]}"
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    sha = compute_sha256(raw)

    try:
        conn.execute(
            """
            INSERT INTO media_assets (id, org_id, camera_id, media_type, filename, sha256_hash, size_bytes, width, height, created_at)
            VALUES (?, ?, ?, 'image', ?, ?, ?, ?, ?, ?)
            """,
            (asset_id, org_id, camera_id, file.filename or "upload.jpg", sha, len(raw), analysis["width"], analysis["height"], now),
        )
        conn.execute(
            """
            INSERT INTO processing_jobs (id, org_id, asset_id, pipeline_type, status, model_id, latency_ms, fps, result_summary_json, created_at, completed_at)
            VALUES (?, ?, ?, 'image_intelligence', 'completed', 'mdl_opencv_vision_v1', ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                org_id,
                asset_id,
                analysis["latency_ms"],
                round(1000.0 / max(analysis["latency_ms"], 0.1), 2),
                json.dumps(analysis),
                now,
                now,
            ),
        )
        for det in analysis["detections"]:
            conn.execute(
                """
                INSERT INTO detection_results (id, org_id, job_id, frame_index, label, confidence, bbox_json, attributes_json, created_at)
                VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?)
                """,
                (f"det_{uuid.uuid4().hex[:10]}", org_id, job_id, det["label"], det["confidence"], json.dumps(det["bbox"]), json.dumps({"detector": det["detector"]}), now),
            )

        stored_events = _persist_events(conn, org_id, job_id, camera_id, city, lat, lon, analysis["events"])
        append_audit(conn, org_id, principal["sub"], principal["role"], "analyze_image", "processing_job", job_id, {"asset_id": asset_id, "detections": len(analysis["detections"]), "events": len(stored_events)})
        conn.commit()
    finally:
        conn.close()

    webhook_results = []
    if dispatch_webhooks and stored_events:
        for ev in stored_events:
            webhook_results.extend(dispatch_webhooks_for_event(org_id, "event.detected", ev))

    return {
        "job_id": job_id,
        "asset_id": asset_id,
        "evidence_sha256": sha,
        "analysis": analysis,
        "events": stored_events,
        "webhook_deliveries": webhook_results,
    }


@router.post("/analyze/video/synthetic")
def analyze_synthetic_video_sequence(
    body: SyntheticVideoAnalysisRequest,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    """Run real OpenCV multi-frame tracking, trajectory, and temporal event analysis on a deterministic synthetic scenario."""
    conn = get_connection()
    org_id = principal["org_id"]
    try:
        if idempotency_key:
            cached = conn.execute(
                "SELECT response_json FROM idempotency_keys WHERE idem_key = ? AND org_id = ?",
                (idempotency_key, org_id),
            ).fetchone()
            if cached:
                return json.loads(cached["response_json"])

        bg, frames = generate_synthetic_scenario_frames(
            scenario=body.scenario,
            condition=body.condition,
            num_frames=body.num_frames,
        )
        analysis = analyze_frame_sequence(frames_bgr=frames, background_bgr=bg)

        now = utc_now()
        asset_id = f"ast_{uuid.uuid4().hex[:10]}"
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        sha = compute_sha256(f"{body.scenario}|{body.condition}|{body.num_frames}|{now}")

        # Encode last frame preview JPEG for visual inspection in Studio
        ok, enc = cv2.imencode(".jpg", frames[-1], [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        preview_b64 = base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""

        conn.execute(
            """
            INSERT INTO media_assets (id, org_id, camera_id, media_type, filename, sha256_hash, size_bytes, width, height, legal_basis, created_at)
            VALUES (?, ?, ?, 'video_sequence', ?, ?, ?, ?, ?, 'synthetic_authorized_eval', ?)
            """,
            (asset_id, org_id, body.camera_id, f"synthetic_{body.scenario}_{body.condition}.seq", sha, len(frames) * 320 * 240 * 3, analysis["width"], analysis["height"], now),
        )
        conn.execute(
            """
            INSERT INTO processing_jobs (id, org_id, asset_id, pipeline_type, status, model_id, latency_ms, fps, result_summary_json, created_at, completed_at)
            VALUES (?, ?, ?, 'video_temporal_intelligence', 'completed', 'mdl_opencv_vision_v1', ?, ?, ?, ?, ?)
            """,
            (job_id, org_id, asset_id, analysis["latency_ms"], analysis["fps"], json.dumps(analysis), now, now),
        )
        for tr in analysis["tracks"]:
            conn.execute(
                """
                INSERT INTO object_tracks (id, org_id, job_id, track_uid, label, first_frame, last_frame, velocity_x, velocity_y, speed_px_per_frame, trajectory_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"otk_{uuid.uuid4().hex[:10]}",
                    org_id,
                    job_id,
                    tr["track_uid"],
                    tr["label"],
                    tr["first_frame"],
                    tr["last_frame"],
                    tr["velocity_x"],
                    tr["velocity_y"],
                    tr["speed_px_per_frame"],
                    json.dumps(tr["trajectory"]),
                    now,
                ),
            )
        for det in analysis["detections"][:40]:
            conn.execute(
                """
                INSERT INTO detection_results (id, org_id, job_id, frame_index, label, confidence, bbox_json, attributes_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (f"det_{uuid.uuid4().hex[:10]}", org_id, job_id, det["frame_index"], det["label"], det["confidence"], json.dumps(det["bbox"]), json.dumps({"track_uid": det.get("track_uid")}), now),
            )

        stored_events = _persist_events(conn, org_id, job_id, body.camera_id, body.city, body.lat, body.lon, analysis["events"])
        append_audit(conn, org_id, principal["sub"], principal["role"], "analyze_video_sequence", "processing_job", job_id, {"scenario": body.scenario, "condition": body.condition, "events": len(stored_events)})

        response = {
            "job_id": job_id,
            "asset_id": asset_id,
            "evidence_sha256": sha,
            "scenario": body.scenario,
            "condition": body.condition,
            "preview_jpeg_b64": preview_b64,
            "analysis": analysis,
            "events": stored_events,
            "webhook_deliveries": [],
        }
        if idempotency_key:
            conn.execute(
                "INSERT OR REPLACE INTO idempotency_keys (idem_key, org_id, endpoint, response_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (idempotency_key, org_id, "/api/v1/analyze/video/synthetic", json.dumps(response), now),
            )
        conn.commit()
    finally:
        conn.close()

    if body.dispatch_webhooks and stored_events:
        deliveries = []
        for ev in stored_events:
            ev_type = "precursor.risk" if ev.get("is_precursor_risk") else "event.detected"
            deliveries.extend(dispatch_webhooks_for_event(org_id, ev_type, ev))
        response["webhook_deliveries"] = deliveries

    return response


@router.post("/analyze/vqa")
def visual_question_answering(
    body: VisualQuestionRequest,
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT result_summary_json FROM processing_jobs WHERE id = ? AND org_id = ?",
            (body.job_id, principal["org_id"]),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Processing job not found")
        analysis = json.loads(row["result_summary_json"] or "{}")
        return answer_visual_question(analysis, body.question)
    finally:
        conn.close()


@router.post("/analyze/audio")
async def analyze_audio_upload(
    file: UploadFile = File(...),
    language_hint: str = Form(default="en-IN"),
    camera_id: Optional[str] = Form(default=None),
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    raw = await file.read()
    if not raw or len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Audio WAV must be non-empty and <= 20 MB")
    try:
        result = analyze_wav_bytes(raw, source_ref=file.filename or "upload.wav", language_hint=language_hint)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid WAV audio: {exc}")

    conn = get_connection()
    now = utc_now()
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    org_id = principal["org_id"]
    try:
        conn.execute(
            """
            INSERT INTO processing_jobs (id, org_id, pipeline_type, status, model_id, latency_ms, result_summary_json, created_at, completed_at)
            VALUES (?, ?, 'audio_intelligence', 'completed', 'mdl_spectral_audio_v1', ?, ?, ?, ?)
            """,
            (job_id, org_id, result["latency_ms"], json.dumps(result), now, now),
        )
        append_audit(conn, org_id, principal["sub"], principal["role"], "analyze_audio", "processing_job", job_id, {"camera_id": camera_id, "events": len(result["audio_events"])})
        conn.commit()
    finally:
        conn.close()
    return {"job_id": job_id, "evidence_sha256": compute_sha256(raw), "audio_analysis": result}


@router.post("/analyze/audio/synthetic")
def analyze_synthetic_audio(
    body: SyntheticAudioRequest,
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    wav = generate_synthetic_audio_wav(kind=body.kind, duration_sec=body.duration_sec)
    result = analyze_wav_bytes(wav, source_ref=f"synthetic_{body.kind}.wav", language_hint=body.language_hint)
    conn = get_connection()
    now = utc_now()
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    org_id = principal["org_id"]
    try:
        conn.execute(
            """
            INSERT INTO processing_jobs (id, org_id, pipeline_type, status, model_id, latency_ms, result_summary_json, created_at, completed_at)
            VALUES (?, ?, 'audio_intelligence', 'completed', 'mdl_spectral_audio_v1', ?, ?, ?, ?)
            """,
            (job_id, org_id, result["latency_ms"], json.dumps(result), now, now),
        )
        append_audit(conn, org_id, principal["sub"], principal["role"], "analyze_audio_synthetic", "processing_job", job_id, {"kind": body.kind})
        conn.commit()
    finally:
        conn.close()
    return {"job_id": job_id, "evidence_sha256": compute_sha256(wav), "kind": body.kind, "audio_analysis": result}


@router.get("/vsr/research")
def vsr_research_matrix(principal: Dict[str, Any] = Depends(authenticate_principal)):
    return {
        "module": "visual_speech_recognition_research",
        "policy": "Authorized clinical/assistive or consented high-resolution footage only. Covert street CCTV lip-reading is disabled and technically unreliable.",
        "architectures": VSR_ARCHITECTURE_MATRIX,
    }


@router.post("/vsr/evaluate-frame")
async def vsr_evaluate_frame(
    file: UploadFile = File(...),
    authorized_consent_ref: str = Form(default=""),
    fps: float = Form(default=15.0),
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    raw = await file.read()
    try:
        report = evaluate_vsr_suitability(raw, authorized_consent_ref=authorized_consent_ref, fps=fps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    conn = get_connection()
    try:
        append_audit(conn, principal["org_id"], principal["sub"], principal["role"], "vsr_quality_gate", "vsr", None, {"suitable": report["vsr_suitable"], "reasons": len(report["blocking_reasons"])})
        conn.commit()
    finally:
        conn.close()
    return report


@router.get("/events")
def list_events(
    category: Optional[str] = Query(default=None),
    precursor_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    conn = get_connection()
    try:
        sql = "SELECT * FROM events WHERE org_id = ?"
        params: List[Any] = [principal["org_id"]]
        if category:
            sql += " AND event_category = ?"
            params.append(category)
        if precursor_only:
            sql += " AND is_precursor_risk = 1"
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        for r in rows:
            r["sequence_steps"] = json.loads(r.pop("sequence_steps_json", "[]"))
            r["supporting_evidence"] = json.loads(r.pop("supporting_evidence_json", "{}"))
        return {"events": rows, "count": len(rows)}
    finally:
        conn.close()


@router.get("/tracks")
def list_tracks(
    job_id: Optional[str] = Query(default=None),
    limit: int = Query(default=60, ge=1, le=200),
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    conn = get_connection()
    try:
        if job_id:
            rows = conn.execute(
                "SELECT * FROM object_tracks WHERE org_id = ? AND job_id = ? ORDER BY created_at DESC LIMIT ?",
                (principal["org_id"], job_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM object_tracks WHERE org_id = ? ORDER BY created_at DESC LIMIT ?",
                (principal["org_id"], limit),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["trajectory"] = json.loads(d.pop("trajectory_json", "[]"))
            out.append(d)
        return {"tracks": out, "count": len(out)}
    finally:
        conn.close()


@router.get("/geospatial/intelligence")
def geospatial_intelligence(
    radius_km: float = Query(default=2.5, ge=0.2, le=50.0),
    principal: Dict[str, Any] = Depends(authenticate_principal),
):
    conn = get_connection()
    try:
        events = [
            dict(r)
            for r in conn.execute(
                "SELECT id, camera_id, event_category, event_type, severity, confidence, lat, lon, city, created_at FROM events WHERE org_id = ? ORDER BY created_at DESC LIMIT 200",
                (principal["org_id"],),
            ).fetchall()
        ]
        cameras = [
            dict(r)
            for r in conn.execute("SELECT * FROM cameras WHERE org_id = ?", (principal["org_id"],)).fetchall()
        ]
        hotspots = cluster_hotspots(events, radius_km=radius_km)
        correlations = correlate_multicamera_events(events)
        geojson = events_to_geojson(events)
        return {
            "cameras": cameras,
            "hotspots": hotspots,
            "multicamera_correlations": correlations,
            "geojson": geojson,
        }
    finally:
        conn.close()
