"""Drishti AI Geospatial Intelligence Engine.

Provides Haversine distance, spatial hotspot clustering, multi-camera
spatial-temporal event correlation (for legally authorized cameras), and GeoJSON export.
"""

import math
from datetime import datetime
from typing import Any, Dict, List


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def cluster_hotspots(events: List[Dict[str, Any]], radius_km: float = 2.0) -> List[Dict[str, Any]]:
    """Cluster geolocated events into spatial hotspots within radius_km."""
    geo_events = [e for e in events if e.get("lat") is not None and e.get("lon") is not None]
    visited = set()
    clusters: List[Dict[str, Any]] = []

    for idx, ev in enumerate(geo_events):
        if idx in visited:
            continue
        group = [ev]
        visited.add(idx)
        for j, other in enumerate(geo_events):
            if j in visited:
                continue
            if haversine_km(ev["lat"], ev["lon"], other["lat"], other["lon"]) <= radius_km:
                group.append(other)
                visited.add(j)

        center_lat = sum(g["lat"] for g in group) / len(group)
        center_lon = sum(g["lon"] for g in group) / len(group)
        categories: Dict[str, int] = {}
        for g in group:
            cat = g.get("event_category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

        clusters.append({
            "cluster_id": f"hst_{len(clusters) + 1:03d}",
            "center_lat": round(center_lat, 5),
            "center_lon": round(center_lon, 5),
            "radius_km": radius_km,
            "event_count": len(group),
            "categories": categories,
            "cities": sorted({g.get("city") or "Unknown" for g in group}),
            "risk_level": "critical" if len(group) >= 4 else ("high" if len(group) >= 2 else "moderate"),
        })

    clusters.sort(key=lambda c: c["event_count"], reverse=True)
    return clusters


def correlate_multicamera_events(
    events: List[Dict[str, Any]],
    max_distance_km: float = 3.0,
    max_time_delta_sec: float = 300.0,
) -> List[Dict[str, Any]]:
    """Correlate observable events across distinct authorized cameras within space and time windows."""
    geo = [e for e in events if e.get("lat") is not None and e.get("lon") is not None]
    correlations: List[Dict[str, Any]] = []

    for i in range(len(geo)):
        for j in range(i + 1, len(geo)):
            a, b = geo[i], geo[j]
            if a.get("camera_id") and a.get("camera_id") == b.get("camera_id"):
                continue
            dist = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
            if dist > max_distance_km:
                continue
            try:
                ta = datetime.fromisoformat(a["created_at"].replace("Z", "+00:00"))
                tb = datetime.fromisoformat(b["created_at"].replace("Z", "+00:00"))
                dt = abs((tb - ta).total_seconds())
            except Exception:
                dt = 0.0
            if dt <= max_time_delta_sec:
                correlations.append({
                    "event_a_id": a["id"],
                    "event_b_id": b["id"],
                    "camera_a": a.get("camera_id"),
                    "camera_b": b.get("camera_id"),
                    "distance_km": round(dist, 3),
                    "time_delta_sec": round(dt, 1),
                    "categories": [a.get("event_category"), b.get("event_category")],
                    "correlation_note": "Spatio-temporal proximity across authorized cameras; requires analyst confirmation.",
                })
    return correlations


def events_to_geojson(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    features = []
    for e in events:
        if e.get("lat") is None or e.get("lon") is None:
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [e["lon"], e["lat"]]},
            "properties": {
                "id": e["id"],
                "event_category": e.get("event_category"),
                "event_type": e.get("event_type"),
                "severity": e.get("severity"),
                "confidence": e.get("confidence"),
                "city": e.get("city"),
                "created_at": e.get("created_at"),
            },
        })
    return {"type": "FeatureCollection", "features": features}
