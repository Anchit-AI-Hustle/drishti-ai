"""Signed HMAC-SHA256 webhook dispatcher with retry and delivery audit log for Drishti AI."""

import hashlib
import hmac
import json
import time
import uuid
from typing import Any, Dict, List, Optional

import httpx

from .db import get_connection, utc_now


def sign_webhook_payload(secret: str, timestamp: str, raw_body: str) -> str:
    mac = hmac.new(
        secret.encode("utf-8"),
        f"{timestamp}.{raw_body}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"sha256={mac}"


def dispatch_webhooks_for_event(
    org_id: str,
    event_type: str,
    event_record: Dict[str, Any],
    max_retries: int = 2,
) -> List[Dict[str, Any]]:
    """Deliver an observable event to all active webhooks subscribed to event_type."""
    conn = get_connection()
    deliveries: List[Dict[str, Any]] = []
    try:
        hooks = conn.execute(
            "SELECT * FROM webhooks WHERE org_id = ? AND active = 1",
            (org_id,),
        ).fetchall()
        for hook in hooks:
            subscribed = json.loads(hook["events_json"] or "[]")
            if event_type not in subscribed and "*" not in subscribed:
                continue
            delivery = _send_single_webhook(
                conn=conn,
                webhook_id=hook["id"],
                target_url=hook["target_url"],
                secret=hook["secret"],
                event_id=event_record.get("id"),
                event_type=event_type,
                payload=event_record,
                max_retries=max_retries,
            )
            deliveries.append(delivery)
        conn.commit()
    finally:
        conn.close()
    return deliveries


def _send_single_webhook(
    conn,
    webhook_id: str,
    target_url: str,
    secret: str,
    event_id: Optional[str],
    event_type: str,
    payload: Dict[str, Any],
    max_retries: int = 2,
) -> Dict[str, Any]:
    delivery_id = f"whd_{uuid.uuid4().hex[:12]}"
    timestamp = utc_now()
    envelope = {
        "delivery_id": delivery_id,
        "event_type": event_type,
        "api_version": "v1",
        "timestamp": timestamp,
        "source_service": "drishti-ai",
        "data": payload,
    }
    raw_body = json.dumps(envelope, sort_keys=True, separators=(",", ":"))
    signature = sign_webhook_payload(secret, timestamp, raw_body)
    headers = {
        "Content-Type": "application/json",
        "X-Drishti-Event": event_type,
        "X-Drishti-Delivery": delivery_id,
        "X-Drishti-Timestamp": timestamp,
        "X-Drishti-Signature": signature,
        "X-Drishti-API-Version": "v1",
    }

    http_status: Optional[int] = None
    response_body = ""
    status_label = "failed"
    attempts = 0
    t0 = time.perf_counter()

    for attempt in range(1, max_retries + 1):
        attempts = attempt
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(target_url, content=raw_body.encode("utf-8"), headers=headers)
                http_status = resp.status_code
                response_body = resp.text[:500]
                if 200 <= resp.status_code < 300:
                    status_label = "delivered"
                    break
        except Exception as exc:
            response_body = str(exc)[:500]
        if attempt < max_retries:
            time.sleep(0.15 * attempt)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    conn.execute(
        """
        INSERT INTO webhook_deliveries
            (id, webhook_id, event_id, event_type, status, http_status, attempts, latency_ms, payload_json, response_body, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            delivery_id,
            webhook_id,
            event_id,
            event_type,
            status_label,
            http_status,
            attempts,
            latency_ms,
            raw_body,
            response_body,
            utc_now(),
        ),
    )
    return {
        "delivery_id": delivery_id,
        "webhook_id": webhook_id,
        "status": status_label,
        "http_status": http_status,
        "attempts": attempts,
        "latency_ms": latency_ms,
    }
