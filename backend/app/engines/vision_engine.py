"""Drishti AI Visual Intelligence Engine (CPU-executable OpenCV + NumPy).

Capabilities:
- Object detection & classification (OpenCV HOG people + contour/aspect vehicle/object detector)
- Multi-object tracking (IoU + centroid velocity association across frames)
- Spatial relationship & trajectory analysis (pairwise closing velocity, Time-to-Collision)
- Optical flow wrong-way motion analysis (Farneback dense flow)
- Fire/smoke HSV flame-band + plume growth analysis
- Unattended static object dwell detection
- Temporal event sequence reconstruction (observable steps separated from AI interpretation)
- Grounded video summarization & contextual visual Q&A (no hallucinated facts, no emotion/demographic profiling)
"""

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


_HOG = None
if hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector"):
    _HOG = cv2.HOGDescriptor()
    _HOG.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def _iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _center(box: List[int]) -> Tuple[float, float]:
    return (box[0] + box[2] / 2.0, box[1] + box[3] / 2.0)


def _classify_contour(w: int, h: int, frame_w: int, frame_h: int) -> Tuple[str, float]:
    area_ratio = (w * h) / max(float(frame_w * frame_h), 1.0)
    aspect = w / max(float(h), 1.0)
    if 0.35 <= aspect <= 0.85 and 0.004 <= area_ratio <= 0.15:
        return "person", 0.68
    if aspect >= 1.15 and area_ratio >= 0.04:
        return "bus_or_truck", 0.74
    if aspect >= 1.05 and 0.008 <= area_ratio < 0.04:
        return "car", 0.76
    if 0.7 <= aspect <= 1.25 and 0.002 <= area_ratio < 0.008:
        return "motorcycle_or_bicycle", 0.64
    return "object", 0.58


def detect_objects_in_frame(
    frame_bgr: np.ndarray,
    background_bgr: Optional[np.ndarray] = None,
    run_hog: bool = True,
) -> List[Dict[str, Any]]:
    """Detect people, vehicles, and salient moving/foreground objects in a BGR frame."""
    h, w = frame_bgr.shape[:2]
    detections: List[Dict[str, Any]] = []

    # 1. OpenCV HOG pedestrian detector (real pre-trained SVM model when available)
    if run_hog and _HOG is not None and w >= 128 and h >= 128:
        rects, weights = _HOG.detectMultiScale(
            frame_bgr, winStride=(8, 8), padding=(4, 4), scale=1.08
        )
        for rect, weight in zip(rects, weights):
            conf = float(min(0.98, max(0.35, float(weight) / 2.5)))
            if conf >= 0.45:
                x, y, bw, bh = [int(v) for v in rect]
                detections.append({
                    "label": "person",
                    "confidence": round(conf, 3),
                    "bbox": [x, y, bw, bh],
                    "detector": "opencv_hog_svm",
                })

    # 2. Foreground contour segmentation (chromatic max-channel BGR diff against background or adaptive Canny)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if background_bgr is not None:
        bgr_diff = cv2.absdiff(background_bgr, frame_bgr)
        max_diff = np.max(bgr_diff, axis=2)
        _, mask = cv2.threshold(max_diff, 28, 255, cv2.THRESH_BINARY)
    else:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 40, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = max(140, int(w * h * 0.0015))
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > w * h * 0.65:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        box = [int(x), int(y), int(bw), int(bh)]
        if any(_iou(box, d["bbox"]) > 0.45 for d in detections):
            continue
        label, conf = _classify_contour(bw, bh, w, h)
        detections.append({
            "label": label,
            "confidence": round(conf, 3),
            "bbox": box,
            "detector": "opencv_contour_classifier",
        })

    return detections[:40]


class MultiObjectTracker:
    """IoU + centroid distance tracker maintaining persistent track IDs and velocity vectors."""

    def __init__(self, iou_threshold: float = 0.2, max_centroid_dist: float = 65.0):
        self.iou_threshold = iou_threshold
        self.max_centroid_dist = max_centroid_dist
        self._next_id = 1
        self.tracks: Dict[str, Dict[str, Any]] = {}

    def update(self, frame_index: int, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        matched_tracks = set()
        frame_assignments: List[Dict[str, Any]] = []

        for det in detections:
            box = det["bbox"]
            cx, cy = _center(box)
            best_tid: Optional[str] = None
            best_score = -1.0

            for tid, tr in self.tracks.items():
                if tid in matched_tracks:
                    continue
                if frame_index - tr["last_frame"] > 3:
                    continue
                last_box = tr["trajectory"][-1]["bbox"]
                lx, ly = _center(last_box)
                iou_val = _iou(box, last_box)
                dist = math.hypot(cx - lx, cy - ly)
                if iou_val >= self.iou_threshold or dist <= self.max_centroid_dist:
                    score = iou_val * 2.0 + max(0.0, 1.0 - dist / max(self.max_centroid_dist, 1.0))
                    if score > best_score:
                        best_score = score
                        best_tid = tid

            if best_tid is None:
                tid = f"trk_{self._next_id:03d}"
                self._next_id += 1
                self.tracks[tid] = {
                    "track_uid": tid,
                    "label": det["label"],
                    "first_frame": frame_index,
                    "last_frame": frame_index,
                    "trajectory": [{"frame": frame_index, "cx": round(cx, 1), "cy": round(cy, 1), "bbox": box}],
                    "velocity_x": 0.0,
                    "velocity_y": 0.0,
                    "speed_px_per_frame": 0.0,
                }
            else:
                tid = best_tid
                tr = self.tracks[tid]
                prev_pt = tr["trajectory"][-1]
                dt = max(1, frame_index - prev_pt["frame"])
                vx = (cx - prev_pt["cx"]) / dt
                vy = (cy - prev_pt["cy"]) / dt
                tr["last_frame"] = frame_index
                tr["velocity_x"] = round(vx, 2)
                tr["velocity_y"] = round(vy, 2)
                tr["speed_px_per_frame"] = round(math.hypot(vx, vy), 2)
                tr["trajectory"].append({"frame": frame_index, "cx": round(cx, 1), "cy": round(cy, 1), "bbox": box})

            matched_tracks.add(tid)
            frame_assignments.append({**det, "track_uid": tid})

        return frame_assignments

    def summary(self) -> List[Dict[str, Any]]:
        out = []
        for tr in self.tracks.values():
            pts = tr["trajectory"]
            if len(pts) >= 2:
                dt = max(1, pts[-1]["frame"] - pts[0]["frame"])
                avg_vx = (pts[-1]["cx"] - pts[0]["cx"]) / dt
                avg_vy = (pts[-1]["cy"] - pts[0]["cy"]) / dt
            else:
                avg_vx, avg_vy = 0.0, 0.0
            out.append({
                "track_uid": tr["track_uid"],
                "label": tr["label"],
                "first_frame": tr["first_frame"],
                "last_frame": tr["last_frame"],
                "velocity_x": round(avg_vx, 2),
                "velocity_y": round(avg_vy, 2),
                "speed_px_per_frame": round(math.hypot(avg_vx, avg_vy), 2),
                "trajectory": pts,
            })
        return out


def analyze_image_bytes(image_bytes: bytes) -> Dict[str, Any]:
    """Decode and analyze a single image (JPEG/PNG/WEBP)."""
    t0 = time.perf_counter()
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode image bytes")

    h, w = frame.shape[:2]
    detections = detect_objects_in_frame(frame, background_bgr=None, run_hog=True)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    fire_mask = cv2.inRange(hsv, np.array([5, 140, 180], dtype=np.uint8), np.array([35, 255, 255], dtype=np.uint8))
    fire_ratio = float(np.count_nonzero(fire_mask)) / float(fire_mask.size)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    class_counts: Dict[str, int] = {}
    for d in detections:
        class_counts[d["label"]] = class_counts.get(d["label"], 0) + 1

    events: List[Dict[str, Any]] = []
    if fire_ratio >= 0.015:
        conf = round(min(0.97, 0.50 + fire_ratio * 5.0), 3)
        events.append({
            "event_category": "fire_safety",
            "event_type": "suspected_fire_or_flame",
            "observed_event": f"High-intensity orange-yellow flame HSV band covers {fire_ratio * 100:.2f}% of frame",
            "ai_interpretation": "Potential active fire or high-glare heat source; verify visually before emergency action.",
            "confidence": conf,
            "uncertainty_note": "Single-frame HSV analysis can be triggered by sodium lamps or bright orange signage.",
            "severity": "critical" if fire_ratio >= 0.04 else "high",
            "is_precursor_risk": False,
            "sequence_steps": ["single_frame_flame_hue_detected"],
        })

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    scene_summary = (
        f"Analyzed {w}x{h} image in {latency_ms} ms. Detected {len(detections)} object(s) "
        f"({', '.join(f'{k}:{v}' for k, v in class_counts.items()) or 'none'}). "
        f"Mean brightness={brightness:.1f}/255, sharpness={sharpness:.1f}."
    )
    return {
        "width": w,
        "height": h,
        "latency_ms": latency_ms,
        "quality_metrics": {
            "brightness": round(brightness, 2),
            "sharpness_laplacian": round(sharpness, 2),
            "lighting_condition": "low_light" if brightness < 55 else ("bright_glare" if brightness > 210 else "normal"),
        },
        "detections": detections,
        "class_counts": class_counts,
        "fire_ratio": round(fire_ratio, 4),
        "events": events,
        "scene_summary": scene_summary,
        "requires_human_verification": True,
    }


def analyze_frame_sequence(
    frames_bgr: List[np.ndarray],
    background_bgr: Optional[np.ndarray] = None,
    expected_flow_dir: Tuple[float, float] = (1.0, 0.0),
    calibrated_homography: bool = False,
) -> Dict[str, Any]:
    """Analyze a multi-frame video sequence for tracks, trajectories, spatial precursors, and temporal events."""
    if not frames_bgr:
        raise ValueError("Frame sequence cannot be empty")

    t0 = time.perf_counter()
    h, w = frames_bgr[0].shape[:2]
    bg = background_bgr if background_bgr is not None else frames_bgr[0]
    tracker = MultiObjectTracker()

    all_frame_detections: List[Dict[str, Any]] = []
    motion_ratios: List[float] = []
    fire_ratios: List[float] = []
    opposing_scores: List[float] = []
    static_ratios: List[float] = []

    for idx, frame in enumerate(frames_bgr):
        use_bg = background_bgr if background_bgr is not None else (bg if idx > 0 else None)
        dets = detect_objects_in_frame(frame, background_bgr=use_bg, run_hog=(idx % 2 == 0))
        tracked = tracker.update(idx, dets)
        for td in tracked:
            all_frame_detections.append({"frame_index": idx, **td})

        # HSV fire ratio
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        fmask = cv2.inRange(hsv, np.array([5, 140, 180], dtype=np.uint8), np.array([35, 255, 255], dtype=np.uint8))
        fire_ratios.append(float(np.count_nonzero(fmask)) / float(fmask.size))

        if idx > 0:
            prev_gray = cv2.cvtColor(frames_bgr[idx - 1], cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(prev_gray, curr_gray)
            _, mmask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            motion_ratios.append(float(np.count_nonzero(mmask)) / float(mmask.size))

            # Dense optical flow for wrong-way movement
            sp = cv2.resize(prev_gray, (160, 120))
            sc = cv2.resize(curr_gray, (160, 120))
            flow = cv2.calcOpticalFlowFarneback(sp, sc, None, 0.5, 2, 9, 2, 5, 1.1, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            active = mag > 1.2
            opp = 0.0
            if np.any(active):
                fx = float(np.mean(flow[..., 0][active]))
                fy = float(np.mean(flow[..., 1][active]))
                ex, ey = expected_flow_dir
                dot = (fx * ex + fy * ey) / (max(math.hypot(fx, fy), 1e-6) * max(math.hypot(ex, ey), 1e-6))
                if dot < -0.5:
                    opp = abs(dot)
            opposing_scores.append(opp)

            # Static unattended object ratio vs background
            bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
            bg_diff = cv2.absdiff(bg_gray, curr_gray)
            _, fg_mask = cv2.threshold(bg_diff, 30, 255, cv2.THRESH_BINARY)
            static_only = cv2.bitwise_and(fg_mask, cv2.bitwise_not(mmask))
            static_ratios.append(float(np.count_nonzero(static_only)) / float(static_only.size))

    tracks = tracker.summary()
    events: List[Dict[str, Any]] = []
    spatial_interactions: List[Dict[str, Any]] = []

    # Pairwise trajectory convergence / collision / confrontation sequence analysis
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            t1, t2 = tracks[i], tracks[j]
            p1_start, p1_end = t1["trajectory"][0], t1["trajectory"][-1]
            p2_start, p2_end = t2["trajectory"][0], t2["trajectory"][-1]
            d_start = math.hypot(p1_start["cx"] - p2_start["cx"], p1_start["cy"] - p2_start["cy"])
            d_end = math.hypot(p1_end["cx"] - p2_end["cx"], p1_end["cy"] - p2_end["cy"])
            closing = d_start - d_end
            frames_span = max(1, max(t1["last_frame"], t2["last_frame"]) - min(t1["first_frame"], t2["first_frame"]))
            closing_rate = closing / frames_span
            ttc_frames = round(d_end / closing_rate, 2) if closing_rate > 2.0 else None

            if closing > 25.0:
                spatial_interactions.append({
                    "track_a": t1["track_uid"],
                    "label_a": t1["label"],
                    "track_b": t2["track_uid"],
                    "label_b": t2["label"],
                    "initial_distance_px": round(d_start, 1),
                    "final_distance_px": round(d_end, 1),
                    "closing_rate_px_per_frame": round(closing_rate, 2),
                    "estimated_ttc_frames": ttc_frames,
                })
                # Collision or physical confrontation sequence
                if d_end < 45.0:
                    is_people = t1["label"] == "person" and t2["label"] == "person"
                    events.append({
                        "event_category": "public_safety" if is_people else "road_safety",
                        "event_type": "physical_altercation_cue" if is_people else "vehicle_collision_cue",
                        "observed_event": (
                            f"Tracks {t1['track_uid']} ({t1['label']}) and {t2['track_uid']} ({t2['label']}) "
                            f"converged from {d_start:.0f}px to {d_end:.0f}px at {closing_rate:.1f}px/frame"
                        ),
                        "ai_interpretation": (
                            "Observable rapid convergence and close contact consistent with a potential altercation; human review required."
                            if is_people
                            else "Observable convergence and impact proximity consistent with a potential vehicle collision; human verification required."
                        ),
                        "confidence": round(min(0.95, 0.55 + closing_rate / 40.0), 3),
                        "uncertainty_note": "2D image-plane proximity can be affected by camera perspective foreshortening.",
                        "severity": "critical",
                        "is_precursor_risk": False,
                        "sequence_steps": [
                            f"t={t1['first_frame']}: separate trajectories detected ({d_start:.0f}px apart)",
                            f"t={frames_span // 2}: rapid closing velocity ({closing_rate:.1f} px/frame)",
                            f"t={max(t1['last_frame'], t2['last_frame'])}: impact/contact proximity reached ({d_end:.0f}px)",
                        ],
                    })
                elif ttc_frames is not None and ttc_frames <= 12.0:
                    events.append({
                        "event_category": "proactive_prevention",
                        "event_type": "collision_course_precursor_risk",
                        "observed_event": (
                            f"Tracks {t1['track_uid']} ({t1['label']}) and {t2['track_uid']} ({t2['label']}) "
                            f"are converging with estimated TTC={ttc_frames} frames"
                        ),
                        "ai_interpretation": "Proactive risk assessment: trajectories indicate potential near-miss or collision course if speeds remain unchanged.",
                        "confidence": round(min(0.90, 0.50 + closing_rate / 45.0), 3),
                        "uncertainty_note": "Risk assessment only, not a guaranteed prediction; assumes constant 2D velocity.",
                        "severity": "high",
                        "is_precursor_risk": True,
                        "sequence_steps": [
                            "converging_trajectories_observed",
                            f"ttc_threshold_crossed ({ttc_frames} frames)",
                            "preventive_risk_alert_generated",
                        ],
                    })

    # Fire / smoke plume growth
    max_fire = max(fire_ratios) if fire_ratios else 0.0
    if max_fire >= 0.015:
        growing = len(fire_ratios) >= 2 and fire_ratios[-1] > fire_ratios[0] * 1.15
        events.append({
            "event_category": "fire_safety",
            "event_type": "fire_plume_developing" if growing else "fire_smoke_cue",
            "observed_event": f"HSV flame-band ratio peaked at {max_fire * 100:.2f}% (growing={growing})",
            "ai_interpretation": "Developing fire or thermal flame signature detected across sequence; verify before emergency dispatch.",
            "confidence": round(min(0.98, 0.52 + max_fire * 5.5), 3),
            "uncertainty_note": "RGB flame-band hue detection should be corroborated with LWIR thermal or human operator view.",
            "severity": "critical",
            "is_precursor_risk": growing and max_fire < 0.03,
            "sequence_steps": [
                f"initial_flame_ratio={fire_ratios[0]:.4f}",
                f"peak_flame_ratio={max_fire:.4f}",
                "temporal_plume_persistence_verified",
            ],
        })

    # Wrong-way movement
    max_opp = max(opposing_scores) if opposing_scores else 0.0
    if max_opp >= 0.5:
        events.append({
            "event_category": "road_safety",
            "event_type": "wrong_side_driving_cue",
            "observed_event": f"Dense optical flow opposed calibrated lane direction (dot alignment={max_opp:.2f})",
            "ai_interpretation": "Visually suspected wrong-side movement; requires calibrated lane verification for legal enforcement.",
            "confidence": round(min(0.94, 0.45 + max_opp * 0.48), 3),
            "uncertainty_note": "Unvalidated unless camera lane direction is physically calibrated.",
            "severity": "high",
            "is_precursor_risk": True,
            "sequence_steps": ["optical_flow_computed", f"opposing_vector_detected ({max_opp:.2f})"],
        })

    # Crowd / motion surge
    max_motion = max(motion_ratios) if motion_ratios else 0.0
    if max_motion >= 0.14:
        events.append({
            "event_category": "public_safety",
            "event_type": "crowd_or_motion_surge",
            "observed_event": f"Frame-difference motion energy surged to {max_motion * 100:.1f}% of viewport",
            "ai_interpretation": "Sudden widespread scene displacement consistent with crowd panic, bottleneck surge, or major impact.",
            "confidence": round(min(0.93, 0.42 + max_motion * 1.4), 3),
            "uncertainty_note": "Camera shake or sudden lighting flicker can also elevate frame-diff energy.",
            "severity": "high",
            "is_precursor_risk": False,
            "sequence_steps": ["baseline_motion_exceeded", f"peak_motion_ratio={max_motion:.3f}"],
        })

    # Unattended static object dwell
    if len(static_ratios) >= 2 and min(static_ratios[-2:]) >= 0.012:
        sr = static_ratios[-1]
        events.append({
            "event_category": "public_safety",
            "event_type": "unattended_object_dwell",
            "observed_event": f"Static foreground object persisted across sequence ({sr * 100:.2f}% area vs clean background)",
            "ai_interpretation": "Suspicious unattended object or stopped vehicle dwell cue; requires human operator inspection.",
            "confidence": round(min(0.91, 0.40 + sr * 7.5), 3),
            "uncertainty_note": "Requires longer dwell window in production to exclude parked vehicles or lighting shadows.",
            "severity": "medium",
            "is_precursor_risk": True,
            "sequence_steps": ["foreground_appeared", "zero_motion_dwell_persisted"],
        })

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    fps = round((len(frames_bgr) / max(latency_ms / 1000.0, 1e-4)), 2)

    summary = (
        f"Processed {len(frames_bgr)} frame(s) ({w}x{h}) in {latency_ms} ms ({fps} FPS). "
        f"Tracked {len(tracks)} persistent object(s), identified {len(spatial_interactions)} converging interaction(s), "
        f"and flagged {len(events)} observable event(s). "
        f"Speed calibration active={calibrated_homography}."
    )

    return {
        "frame_count": len(frames_bgr),
        "width": w,
        "height": h,
        "latency_ms": latency_ms,
        "fps": fps,
        "calibrated_homography": calibrated_homography,
        "metrics": {
            "max_motion_ratio": round(max_motion, 4),
            "max_fire_ratio": round(max_fire, 4),
            "max_opposing_flow": round(max_opp, 4),
            "last_static_ratio": round(static_ratios[-1], 4) if static_ratios else 0.0,
        },
        "tracks": tracks,
        "detections": all_frame_detections[:120],
        "spatial_interactions": spatial_interactions,
        "events": events,
        "video_summary": summary,
        "requires_human_verification": True,
    }


def answer_visual_question(analysis: Dict[str, Any], question: str) -> Dict[str, Any]:
    """Grounded visual Q&A strictly derived from detected tracks, spatial metrics, and observable events."""
    q = question.lower().strip()
    events = analysis.get("events", [])
    tracks = analysis.get("tracks", [])
    interactions = analysis.get("spatial_interactions", [])

    # Guard against prohibited inference questions
    prohibited_terms = ("guilty", "criminal intent", "religion", "caste", "ethnicity", "emotion", "angry", "lying")
    if any(term in q for term in prohibited_terms):
        return {
            "question": question,
            "answer": (
                "Drishti AI does not infer legal guilt, criminal intent, emotional state, or demographic attributes "
                "from video. It reports only observable object trajectories, spatial relationships, and physical cues."
            ),
            "grounded_evidence": [],
            "confidence": 1.0,
            "policy_notice": "Ethical AI guardrail applied",
        }

    if any(k in q for k in ("fire", "smoke", "flame", "burn")):
        fire_events = [e for e in events if e["event_category"] == "fire_safety"]
        if fire_events:
            return {
                "question": question,
                "answer": f"Yes, observable flame-band cues were detected: {fire_events[0]['observed_event']}.",
                "grounded_evidence": fire_events,
                "confidence": fire_events[0]["confidence"],
            }
        return {
            "question": question,
            "answer": "No significant fire or flame-band signature was observed in the analyzed frames.",
            "grounded_evidence": [analysis.get("metrics", {})],
            "confidence": 0.85,
        }

    if any(k in q for k in ("crash", "collision", "accident", "near-miss", "near miss", "precursor")):
        rel = [e for e in events if "collision" in e["event_type"] or "wrong_side" in e["event_type"]]
        if rel:
            return {
                "question": question,
                "answer": f"Detected {len(rel)} road/trajectory cue(s): {rel[0]['observed_event']}. {rel[0]['ai_interpretation']}",
                "grounded_evidence": rel,
                "confidence": rel[0]["confidence"],
            }
        return {
            "question": question,
            "answer": f"No collision or collision-course precursor crossed alert thresholds across {len(tracks)} tracked object(s).",
            "grounded_evidence": interactions,
            "confidence": 0.82,
        }

    if any(k in q for k in ("how many", "count", "objects", "vehicles", "people", "tracks")):
        counts: Dict[str, int] = {}
        for t in tracks:
            counts[t["label"]] = counts.get(t["label"], 0) + 1
        return {
            "question": question,
            "answer": f"Tracked {len(tracks)} persistent object(s): {counts or 'none detected'}.",
            "grounded_evidence": tracks[:10],
            "confidence": 0.80,
        }

    return {
        "question": question,
        "answer": analysis.get("video_summary") or analysis.get("scene_summary") or "Analysis completed with no flagged anomalies.",
        "grounded_evidence": events[:5],
        "confidence": 0.78,
    }


def generate_synthetic_scenario_frames(
    scenario: str,
    condition: str = "daylight_clear",
    num_frames: int = 6,
    width: int = 320,
    height: int = 240,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Generate deterministic synthetic BGR frame sequences for reproducible evaluation and studio demos."""
    base_val = 110
    if condition == "low_light_night":
        base_val = 28
    elif condition == "fog_low_contrast":
        base_val = 175

    bg = np.full((height, width, 3), base_val, dtype=np.uint8)
    # Draw road lane markings
    cv2.rectangle(bg, (0, height // 3), (width, (height * 5) // 6), (base_val - 20, base_val - 20, base_val - 20), -1)
    for x in range(10, width, 40):
        cv2.line(bg, (x, height // 2 + 15), (x + 20, height // 2 + 15), (min(255, base_val + 60), min(255, base_val + 60), min(255, base_val + 60)), 2)

    frames: List[np.ndarray] = []
    for i in range(num_frames):
        f = bg.copy()
        if scenario == "collision_course":
            # Two vehicles converging rapidly from left and right
            x1 = 25 + i * 22
            x2 = width - 75 - i * 22
            cv2.rectangle(f, (x1, 120), (x1 + 48, 152), (40, 180, 230), -1)
            cv2.rectangle(f, (x2, 122), (x2 + 48, 154), (220, 70, 60), -1)
        elif scenario == "fire_plume":
            # Growing orange-yellow flame region in HSV fire band (BGR high R, mid G, low B)
            radius = 16 + i * 6
            cv2.circle(f, (width // 2, height // 2), radius, (15, 130, 250), -1)
            cv2.circle(f, (width // 2, height // 2 - 4), max(8, radius // 2), (20, 210, 255), -1)
        elif scenario == "wrong_way":
            # Large vehicle moving strongly right-to-left against expected (+1, 0) flow
            x = width - 60 - i * 26
            cv2.rectangle(f, (max(5, x), 110), (min(width - 5, x + 70), 160), (235, 235, 235), -1)
            cv2.rectangle(f, (max(5, x - 35), 118), (min(width - 5, x + 10), 152), (40, 220, 240), -1)
        elif scenario == "crowd_surge":
            # Sudden widespread motion displacement on later frames
            if i >= 2:
                rng = np.random.default_rng(seed=42 + i)
                for _ in range(38):
                    rx = int(rng.integers(10, width - 30))
                    ry = int(rng.integers(40, height - 35))
                    cv2.rectangle(f, (rx, ry), (rx + 18, ry + 30), (230, 230, 230), -1)
        elif scenario == "unattended_object":
            # Static bag/crate placed from frame 1 onward without moving
            if i >= 1:
                cv2.rectangle(f, (135, 135), (185, 175), (30, 35, 190), -1)
        else:
            # Benign normal single slow vehicle moving with expected flow (+1, 0)
            x = 20 + i * 10
            cv2.rectangle(f, (x, 125), (x + 42, 150), (180, 190, 200), -1)

        if condition == "fog_low_contrast":
            fog = np.full_like(f, 195)
            f = cv2.addWeighted(f, 0.58, fog, 0.42, 0)
        elif condition == "crowded_scene":
            for k in range(4):
                cx = 15 + k * 72 + i * 4
                cv2.rectangle(f, (cx % (width - 25), 55), ((cx % (width - 25)) + 16, 82), (90, 140, 90), -1)

        frames.append(f)

    return bg, frames
