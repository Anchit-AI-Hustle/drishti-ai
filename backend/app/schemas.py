"""Pydantic v2 request and response schemas for Drishti AI API v1."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=4, max_length=200)


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=200)
    role: str = Field(default="analyst", pattern="^(analyst|viewer|admin)$")


class SyntheticVideoAnalysisRequest(BaseModel):
    scenario: str = Field(
        default="collision_course",
        pattern="^(collision_course|fire_plume|wrong_way|crowd_surge|unattended_object|normal_benign)$",
    )
    condition: str = Field(
        default="daylight_clear",
        pattern="^(daylight_clear|low_light_night|fog_low_contrast|crowded_scene)$",
    )
    num_frames: int = Field(default=6, ge=2, le=20)
    camera_id: Optional[str] = None
    city: str = Field(default="Noida", max_length=80)
    lat: float = Field(default=28.5701, ge=-90.0, le=90.0)
    lon: float = Field(default=77.3112, ge=-180.0, le=180.0)
    dispatch_webhooks: bool = True


class VisualQuestionRequest(BaseModel):
    job_id: str = Field(min_length=4, max_length=64)
    question: str = Field(min_length=3, max_length=400)


class SyntheticAudioRequest(BaseModel):
    kind: str = Field(
        default="distress_tone",
        pattern="^(distress_tone|impact_impulse|siren_sweep|ambient_normal)$",
    )
    duration_sec: float = Field(default=1.5, ge=0.5, le=5.0)
    language_hint: str = Field(default="en-IN", max_length=20)
    camera_id: Optional[str] = None


class ApiClientCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    scopes: List[str] = Field(default=["read", "analyze", "geospatial", "webhooks"])
    rate_limit_per_min: int = Field(default=120, ge=10, le=2000)


class WebhookCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    target_url: str = Field(min_length=8, max_length=500)
    secret: str = Field(min_length=12, max_length=200)
    events: List[str] = Field(default=["event.detected", "precursor.risk"])


class CameraCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    city: str = Field(min_length=2, max_length=80)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    legal_auth_ref: str = Field(min_length=3, max_length=120)
    stream_protocol: str = Field(default="RTSP", max_length=30)
    calibrated_homography: bool = False


class DatasetCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    modality: str = Field(default="video_sequence", max_length=40)
    license: str = Field(default="MIT (Synthetic)", max_length=80)
    source_type: str = Field(default="synthetic_authorized", max_length=40)
    sample_count: int = Field(default=10, ge=0, le=1000000)
    conditions: List[str] = Field(default=["daylight_clear"])
