"""Authentication, RBAC, and Service API Key verification for Drishti AI."""

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, List, Optional

from fastapi import Depends, Header, HTTPException, status

from .db import compute_sha256, get_connection, utc_now

TOKEN_SECRET = os.environ.get("DRISHTI_JWT_SECRET", "drishti-ai-dev-secret-change-in-prod-2026")
TOKEN_TTL_SECONDS = int(os.environ.get("DRISHTI_TOKEN_TTL", "43200"))


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, salt, digest = stored_hash.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
        return hmac.compare_digest(dk, digest)
    except Exception:
        return False


def hash_password(password: str) -> str:
    salt = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"pbkdf2_sha256${salt}${dk}"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def issue_token(user: Dict[str, Any]) -> str:
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": "drishti-ai",
        "sub": user["id"],
        "org_id": user["org_id"],
        "email": user["email"],
        "role": user["role"],
        "iat": now,
        "exp": now + TOKEN_TTL_SECONDS,
    }
    h_b64 = _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(TOKEN_SECRET.encode("utf-8"), f"{h_b64}.{p_b64}".encode("utf-8"), hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url(sig)}"


def decode_token(token: str) -> Dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed bearer token")
    h_b64, p_b64, s_b64 = parts
    expected = hmac.new(TOKEN_SECRET.encode("utf-8"), f"{h_b64}.{p_b64}".encode("utf-8"), hashlib.sha256).digest()
    if not hmac.compare_digest(_b64url(expected), s_b64):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token signature")
    payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
    if payload.get("iss") != "drishti-ai":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token issuer")
    if int(time.time()) > int(payload.get("exp", 0)):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    return payload


def authenticate_principal(
    authorization: Optional[str] = Header(default=None),
    x_drishti_api_key: Optional[str] = Header(default=None, alias="X-Drishti-API-Key"),
) -> Dict[str, Any]:
    """Authenticate either a human user via Bearer JWT or a service client via X-Drishti-API-Key."""
    if x_drishti_api_key:
        key_hash = compute_sha256(x_drishti_api_key.strip())
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT id, org_id, name, scopes_json, revoked FROM api_clients WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
            if not row or row["revoked"]:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or revoked API key")
            conn.execute(
                "UPDATE api_clients SET request_count = request_count + 1, last_used_at = ? WHERE id = ?",
                (utc_now(), row["id"]),
            )
            conn.commit()
            return {
                "auth_type": "api_key",
                "sub": row["id"],
                "org_id": row["org_id"],
                "role": "service_client",
                "name": row["name"],
                "scopes": json.loads(row["scopes_json"] or "[]"),
            }
        finally:
            conn.close()

    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        claims = decode_token(token)
        claims["auth_type"] = "bearer"
        return claims

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required (Bearer token or X-Drishti-API-Key)",
    )


def require_roles(allowed_roles: List[str]):
    def _dep(principal: Dict[str, Any] = Depends(authenticate_principal)) -> Dict[str, Any]:
        if principal["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{principal['role']}' lacks permission; allowed: {allowed_roles}",
            )
        return principal

    return _dep
