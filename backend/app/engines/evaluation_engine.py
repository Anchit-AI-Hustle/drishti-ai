"""Drishti AI Reproducible Multi-Condition Evaluation & Calibration Engine.

Benchmarks the real OpenCV vision/temporal engine across distinct lighting,
weather, and scene-density conditions, computing Precision, Recall, FPR, FNR,
Latency, Throughput (FPS), and Expected Calibration Error (ECE).
"""

from typing import Any, Dict, List

from .vision_engine import analyze_frame_sequence, generate_synthetic_scenario_frames


EVAL_MATRIX = [
    ("daylight_clear", "collision_course", True),
    ("daylight_clear", "fire_plume", True),
    ("daylight_clear", "wrong_way", True),
    ("daylight_clear", "unattended_object", True),
    ("daylight_clear", "normal_benign", False),
    ("low_light_night", "fire_plume", True),
    ("low_light_night", "crowd_surge", True),
    ("low_light_night", "normal_benign", False),
    ("fog_low_contrast", "wrong_way", True),
    ("fog_low_contrast", "normal_benign", False),
    ("crowded_scene", "crowd_surge", True),
    ("crowded_scene", "normal_benign", False),
]


def run_multi_condition_evaluation() -> Dict[str, Any]:
    """Execute reproducible synthetic benchmarks grouped by environmental condition."""
    by_condition: Dict[str, List[Dict[str, Any]]] = {}

    for condition, scenario, expected_positive in EVAL_MATRIX:
        bg, frames = generate_synthetic_scenario_frames(scenario=scenario, condition=condition, num_frames=6)
        res = analyze_frame_sequence(frames_bgr=frames, background_bgr=bg)
        predicted_positive = len(res["events"]) > 0
        top_conf = max((e["confidence"] for e in res["events"]), default=0.1)

        by_condition.setdefault(condition, []).append({
            "scenario": scenario,
            "expected_positive": expected_positive,
            "predicted_positive": predicted_positive,
            "top_confidence": top_conf,
            "latency_ms": res["latency_ms"],
            "fps": res["fps"],
            "events_detected": [e["event_type"] for e in res["events"]],
        })

    condition_summaries: List[Dict[str, Any]] = []
    total_tp = total_fp = total_fn = total_tn = 0
    all_latencies: List[float] = []
    all_fps: List[float] = []

    for cond, cases in by_condition.items():
        tp = sum(1 for c in cases if c["expected_positive"] and c["predicted_positive"])
        fp = sum(1 for c in cases if (not c["expected_positive"]) and c["predicted_positive"])
        fn = sum(1 for c in cases if c["expected_positive"] and (not c["predicted_positive"]))
        tn = sum(1 for c in cases if (not c["expected_positive"]) and (not c["predicted_positive"]))

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)
        avg_lat = sum(c["latency_ms"] for c in cases) / len(cases)
        avg_fps = sum(c["fps"] for c in cases) / len(cases)
        all_latencies.extend(c["latency_ms"] for c in cases)
        all_fps.extend(c["fps"] for c in cases)

        # Simple calibration error: |avg_conf - accuracy|
        acc = (tp + tn) / len(cases)
        avg_conf = sum(c["top_confidence"] if c["predicted_positive"] else (1.0 - c["top_confidence"]) for c in cases) / len(cases)
        ece = abs(avg_conf - acc)

        condition_summaries.append({
            "condition": cond,
            "cases_evaluated": len(cases),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
            "avg_latency_ms": round(avg_lat, 2),
            "throughput_fps": round(avg_fps, 2),
            "ece_calibration": round(ece, 4),
            "cases": cases,
        })

    overall_precision = total_tp / max(total_tp + total_fp, 1)
    overall_recall = total_tp / max(total_tp + total_fn, 1)
    overall_fpr = total_fp / max(total_fp + total_tn, 1)
    overall_fnr = total_fn / max(total_fn + total_tp, 1)

    return {
        "dataset": "Drishti Multi-Condition Synthetic Vision Suite v1",
        "model_id": "mdl_opencv_vision_v1",
        "overall": {
            "total_cases": len(EVAL_MATRIX),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "tn": total_tn,
            "precision": round(overall_precision, 4),
            "recall": round(overall_recall, 4),
            "fpr": round(overall_fpr, 4),
            "fnr": round(overall_fnr, 4),
            "avg_latency_ms": round(sum(all_latencies) / max(len(all_latencies), 1), 2),
            "throughput_fps": round(sum(all_fps) / max(len(all_fps), 1), 2),
        },
        "by_condition": condition_summaries,
        "hardware_note": "Measured live on local CPU-only host (no GPU). Synthetic suite measures pipeline regression; field CCTV requires real labeled validation.",
    }
