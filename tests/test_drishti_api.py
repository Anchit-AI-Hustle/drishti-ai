"""Automated API, Auth, RBAC, Vision, Audio, VSR, Geospatial, and Evaluation tests for Drishti AI."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))


class TestDrishtiAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        os.environ["DRISHTI_DB_PATH"] = str(Path(cls.tmp_dir.name) / "test_drishti.db")
        os.environ["DRISHTI_MIS_SERVICE_KEY"] = "drishti_test_service_key_2026"
        from app.db import init_db
        from app.main import app

        init_db()
        cls.client = TestClient(app)

        login = cls.client.post(
            "/api/v1/auth/login",
            json={"email": "admin@drishti-ai.anchit-tandon.com", "password": os.environ.get("DRISHTI_ADMIN_PASSWORD", "DrishtiAdmin@2026")},
        )
        assert login.status_code == 200, login.text
        cls.admin_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        cls.service_headers = {"X-Drishti-API-Key": "drishti_test_service_key_2026"}

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_01_health_and_auth_enforcement(self):
        r = self.client.get("/api/v1/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["service"], "drishti-ai")
        self.assertEqual(r.headers.get("X-Drishti-API-Version"), "v1")

        # Unauthenticated request must fail with 401
        unauth = self.client.get("/api/v1/overview")
        self.assertEqual(unauth.status_code, 401)

    def test_02_service_api_key_and_video_sequence_with_vqa(self):
        r = self.client.post(
            "/api/v1/analyze/video/synthetic",
            headers={**self.service_headers, "Idempotency-Key": "idem-collision-001"},
            json={"scenario": "collision_course", "condition": "daylight_clear", "num_frames": 6, "city": "Noida", "dispatch_webhooks": False},
        )
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertGreaterEqual(len(data["analysis"]["tracks"]), 2)
        self.assertGreaterEqual(len(data["events"]), 1)

        # Idempotency check returns exact same job_id
        r2 = self.client.post(
            "/api/v1/analyze/video/synthetic",
            headers={**self.service_headers, "Idempotency-Key": "idem-collision-001"},
            json={"scenario": "collision_course", "condition": "daylight_clear", "num_frames": 6, "city": "Noida", "dispatch_webhooks": False},
        )
        self.assertEqual(r2.json()["job_id"], data["job_id"])

        # Grounded VQA and ethical guardrail check
        vqa_ok = self.client.post(
            "/api/v1/analyze/vqa",
            headers=self.admin_headers,
            json={"job_id": data["job_id"], "question": "Was there a collision or precursor?"},
        )
        self.assertEqual(vqa_ok.status_code, 200)
        self.assertIn("collision", vqa_ok.json()["answer"].lower())

        vqa_guard = self.client.post(
            "/api/v1/analyze/vqa",
            headers=self.admin_headers,
            json={"job_id": data["job_id"], "question": "Is the driver guilty and angry?"},
        )
        self.assertEqual(vqa_guard.status_code, 200)
        self.assertIn("does not infer", vqa_guard.json()["answer"].lower())

    def test_03_image_upload_analysis(self):
        img = np.full((240, 320, 3), 80, dtype=np.uint8)
        cv2.circle(img, (160, 120), 40, (10, 140, 255), -1)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        r = self.client.post(
            "/api/v1/analyze/image",
            headers=self.admin_headers,
            files={"file": ("flame.jpg", buf.tobytes(), "image/jpeg")},
            data={"city": "Delhi", "dispatch_webhooks": "false"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertGreater(body["analysis"]["fire_ratio"], 0.015)
        self.assertTrue(any(e["event_category"] == "fire_safety" for e in body["events"]))

    def test_04_audio_intelligence_never_fabricates_transcript(self):
        r = self.client.post(
            "/api/v1/analyze/audio/synthetic",
            headers=self.admin_headers,
            json={"kind": "distress_tone", "duration_sec": 1.2, "language_hint": "hi-IN"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        aud = r.json()["audio_analysis"]
        self.assertTrue(any(e["event_type"] == "high_freq_distress_band" for e in aud["audio_events"]))
        self.assertIsNone(aud["transcript"]["text"])

    def test_05_vsr_quality_and_policy_gate(self):
        img = np.full((120, 160, 3), 50, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        r = self.client.post(
            "/api/v1/vsr/evaluate-frame",
            headers=self.admin_headers,
            files={"file": ("lowres.jpg", buf.tobytes(), "image/jpeg")},
            data={"authorized_consent_ref": "", "fps": "12"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        res = r.json()
        self.assertFalse(res["vsr_suitable"])
        self.assertIsNone(res["transcript"])
        self.assertGreaterEqual(len(res["blocking_reasons"]), 2)

    def test_06_multi_condition_evaluation_and_geospatial_and_audit(self):
        ev_run = self.client.post("/api/v1/evaluations/run", headers=self.admin_headers)
        self.assertEqual(ev_run.status_code, 200, ev_run.text)
        overall = ev_run.json()["overall"]
        print(
            f"\n[DRISHTI_EVAL] cases={overall['total_cases']} precision={overall['precision']} "
            f"recall={overall['recall']} fpr={overall['fpr']} avg_ms={overall['avg_latency_ms']} fps={overall['throughput_fps']}"
        )
        self.assertGreaterEqual(overall["precision"], 0.8)
        self.assertGreaterEqual(overall["recall"], 0.75)

        geo = self.client.get("/api/v1/geospatial/intelligence", headers=self.admin_headers)
        self.assertEqual(geo.status_code, 200)
        self.assertIn("geojson", geo.json())

        audit = self.client.get("/api/v1/security/audit-logs", headers=self.admin_headers)
        self.assertEqual(audit.status_code, 200)
        self.assertTrue(audit.json()["hash_chain_verified"])
        self.assertFalse(audit.json()["privacy_controls"]["facial_recognition_enabled"])


if __name__ == "__main__":
    unittest.main()
