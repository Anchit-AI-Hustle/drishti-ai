"""Drishti AI Visual Speech Recognition (VSR) Research & Quality Gate Module.

Evaluates whether an authorized video frame/image meets the strict optical,
resolution, sharpness, and policy requirements for Visual Speech Recognition
(e.g. AV-HuBERT / Auto-AVSR). Never fabricates transcripts and strictly blocks
covert private conversation reconstruction.
"""

import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


VSR_ARCHITECTURE_MATRIX: List[Dict[str, Any]] = [
    {
        "architecture": "AV-HuBERT (Meta Research)",
        "license": "MIT",
        "modality": "Audio-Visual / Visual-Only Speech Recognition",
        "min_mouth_roi_px": 64,
        "min_fps": 25,
        "reported_wer_lrs3_visual_only": "26.9% - 32.5% (clean frontal lab/TED footage)",
        "cctv_suitability": "Not suitable for distant, angled, or low-light street CCTV",
        "hardware": "GPU required (NVIDIA T4/A10G+)",
    },
    {
        "architecture": "Auto-AVSR (Imperial / Meta)",
        "license": "Academic / Research",
        "modality": "Audio-Visual Speech Recognition",
        "min_mouth_roi_px": 64,
        "min_fps": 25,
        "reported_wer_lrs3_visual_only": "~19.1% (clean frontal English benchmarks)",
        "cctv_suitability": "Severe degradation under motion blur, occlusion, or >30 deg yaw",
        "hardware": "GPU required",
    },
    {
        "architecture": "LipNet (Oxford)",
        "license": "MIT",
        "modality": "Sentence-level Visual Speech (GRID corpus)",
        "min_mouth_roi_px": 50,
        "min_fps": 25,
        "reported_wer_lrs3_visual_only": "Constrained vocabulary only (GRID); poor open-domain generalization",
        "cctv_suitability": "Unsuitable for open-world public scenes",
        "hardware": "CPU/GPU (research baseline)",
    },
]


def _load_face_cascade():
    data_mod = getattr(cv2, "data", None)
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if data_mod is None or cascade_cls is None:
        return None
    cascade_path = Path(data_mod.haarcascades) / "haarcascade_frontalface_default.xml"
    if cascade_path.exists():
        clf = cascade_cls(str(cascade_path))
        if not clf.empty():
            return clf
    return None


def evaluate_vsr_suitability(
    image_bytes: bytes,
    authorized_consent_ref: str = "",
    fps: float = 15.0,
) -> Dict[str, Any]:
    """Measure real image quality, face/mouth ROI size, blur, and policy gates for VSR."""
    t0 = time.perf_counter()
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode image for VSR quality evaluation")

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    face_cascade = _load_face_cascade()
    faces = []
    if face_cascade is not None:
        detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        faces = [list(map(int, f)) for f in detected]

    mouth_roi_px = 0
    if faces:
        largest = max(faces, key=lambda f: f[2] * f[3])
        mouth_roi_px = int(largest[3] * 0.32)

    blocking_reasons: List[str] = []
    if not authorized_consent_ref.strip():
        blocking_reasons.append("Missing explicit legal/consent authorization reference (covert speech reconstruction is prohibited).")
    if not faces:
        blocking_reasons.append("No clear frontal face/mouth ROI detected (angle, distance, or occlusion exceeds VSR limits).")
    elif mouth_roi_px < 64:
        blocking_reasons.append(f"Mouth ROI height ({mouth_roi_px}px) is below minimum 64px threshold for AV-HuBERT.")
    if sharpness < 45.0:
        blocking_reasons.append(f"Image sharpness (Laplacian variance={sharpness:.1f}) indicates motion/defocus blur.")
    if brightness < 45.0 or brightness > 225.0:
        blocking_reasons.append(f"Lighting ({brightness:.1f}/255) outside usable contrast range.")
    if fps < 25.0:
        blocking_reasons.append(f"Frame rate ({fps} FPS) is below 25 FPS minimum required for viseme temporal resolution.")

    vsr_suitable = len(blocking_reasons) == 0
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "latency_ms": latency_ms,
        "resolution": {"width": w, "height": h},
        "faces_detected": len(faces),
        "estimated_mouth_roi_px": mouth_roi_px,
        "quality_metrics": {
            "sharpness_laplacian": round(sharpness, 2),
            "brightness": round(brightness, 2),
            "contrast_std": round(contrast, 2),
            "fps": fps,
        },
        "vsr_suitable": vsr_suitable,
        "blocking_reasons": blocking_reasons,
        "transcript": None,
        "confidence": 0.0,
        "verification_status": "blocked_by_quality_or_policy_gate" if not vsr_suitable else "ready_for_gpu_avhubert_adapter",
        "policy_statement": (
            "Drishti AI never fabricates lip-reading transcripts. Covert reconstruction of private conversations "
            "from public CCTV is technically unreliable and prohibited by platform policy."
        ),
        "evaluated_architectures": VSR_ARCHITECTURE_MATRIX,
    }
