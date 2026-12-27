"""Authentication and session routes for Drishti AI."""

import uuid
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status

from ..auth import authenticate_principal, hash_password, issue_token, verify_password
from ..db import append_audit, get_connection, utc_now
from ..schemas import LoginRequest, RegisterRequest

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.post("/login")
def login(body: LoginRequest):
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id, org_id, email, full_name, password_hash, role, active FROM users WHERE lower(email) = lower(?)",
            (body.email.strip(),),
        ).fetchone()
        if not row or not row["active"] or not verify_password(body.password, row["password_hash"]):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
        user = dict(row)
        token = issue_token(user)
        append_audit(conn, user["org_id"], user["id"], user["role"], "user_login", "user", user["id"], {"email": user["email"]})
        conn.commit()
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user["id"],
                "org_id": user["org_id"],
                "email": user["email"],
                "full_name": user["full_name"],
                "role": user["role"],
            },
        }
    finally:
        conn.close()


@router.post("/register", status_code=201)
def register(body: RegisterRequest):
    conn = get_connection()
    try:
        exists = conn.execute("SELECT id FROM users WHERE lower(email) = lower(?)", (body.email.strip(),)).fetchone()
        if exists:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")
        uid = f"usr_{uuid.uuid4().hex[:10]}"
        org_id = "org_drishti_default"
        now = utc_now()
        role = "analyst" if body.role == "admin" else body.role
        conn.execute(
            """
            INSERT INTO users (id, org_id, email, full_name, password_hash, role, permissions_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (uid, org_id, body.email.strip().lower(), body.full_name.strip(), hash_password(body.password), role, '["read","analyze"]', now),
        )
        append_audit(conn, org_id, uid, role, "user_register", "user", uid, {"email": body.email.strip().lower()})
        conn.commit()
        user = {"id": uid, "org_id": org_id, "email": body.email.strip().lower(), "full_name": body.full_name.strip(), "role": role}
        return {"access_token": issue_token(user), "token_type": "bearer", "user": user}
    finally:
        conn.close()


@router.get("/me")
def me(principal: Dict[str, Any] = Depends(authenticate_principal)):
    return {"principal": principal}
