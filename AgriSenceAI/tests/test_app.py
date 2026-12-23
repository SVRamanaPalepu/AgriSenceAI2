"""Automated tests for AgriSenceAI. Run from the project folder:  python -m unittest discover -s tests -v"""
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="agrisense_test_")
os.environ["AGRISENSE_DB_PATH"] = os.path.join(TMP, "test.db")
os.environ["FLASK_SECRET_KEY"] = "test-secret"
for k in ("LLM_API_KEY", "GEMINI_API_KEY"):
    os.environ.pop(k, None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module  # noqa: E402
import assistant  # noqa: E402
import database  # noqa: E402

RICE = {"N": "90", "P": "42", "K": "43", "temperature": "20.88", "humidity": "82.0", "ph": "6.5", "rainfall": "202.9"}


class Base(unittest.TestCase):
    def setUp(self):
        app_module.app.config["TESTING"] = True
        self.client = app_module.app.test_client()
        database.clear_all_predictions()
        self.token = self._token()

    def _token(self):
        html = self.client.get("/").get_data(as_text=True)
        return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    def predict(self, data=None, follow=True):
        d = dict(RICE if data is None else data)
        d["csrf_token"] = self.token
        return self.client.post("/predict", data=d, follow_redirects=follow)

    def chat(self, message, **kw):
        r = self.client.post("/api/assistant/chat", json={"message": message}, headers={"X-CSRF-Token": self.token})
        return r, r.get_json()


class TestStartupAndPages(Base):
    def test_health(self):
        j = self.client.get("/healthz").get_json()
        self.assertEqual(j["status"], "ok")
        self.assertEqual(j["classes"], 22)
        self.assertTrue(j["dataset_loaded"])

    def test_static_pages_load(self):
        for url in ("/", "/about", "/findcrop", "/evaluation", "/history", "/assistant"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 200, url)

    def test_analysis_and_insights_redirect_when_empty(self):
        for url in ("/analysis", "/insights"):
            self.assertEqual(self.client.get(url).status_code, 302)

    def test_404_page(self):
        self.assertEqual(self.client.get("/nope").status_code, 404)

    def test_evaluation_shows_models(self):
        html = self.client.get("/evaluation").get_data(as_text=True)
        for name in ("Random Forest", "Logistic Regression", "Gaussian Naive Bayes"):
            self.assertIn(name, html)

    def test_debug_off_and_no_key_in_source(self):
        self.assertFalse(app_module.app.debug)
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for fn in ("app.py", "assistant.py", "database.py", "explain.py"):
            self.assertNotIn("AQ.", open(os.path.join(base, fn), encoding="utf-8").read())


class TestPrediction(Base):
    def test_valid_prediction_end_to_end(self):
        r = self.predict()
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn("Rice", html)
        self.assertIn("Top 3 crop recommendations", html)
        self.assertEqual(html.count('class="card crop-card'), 3)
        self.assertIn("SHAP (TreeExplainer", html)
        self.assertIn("Crop comparison", html)
        self.assertIn("not</strong> a calibrated probability", html)
        self.assertEqual(len(database.get_all_predictions()), 1)

    def test_refresh_does_not_duplicate(self):
        r = self.predict(follow=False)
        self.assertEqual(r.status_code, 302)
        self.client.get(r.headers["Location"]); self.client.get(r.headers["Location"])
        self.assertEqual(len(database.get_all_predictions()), 1)

    def test_all_pages_after_prediction(self):
        self.predict()
        pid = database.get_latest_prediction()["id"]
        for url in (f"/result/{pid}", f"/history/{pid}", "/history", "/analysis", "/insights",
                    f"/analysis?id={pid}", f"/insights?id={pid}", f"/assistant?id={pid}", "/"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 200, url)
        html = self.client.get("/analysis").get_data(as_text=True)
        for word in ("Nitrogen", "Phosphorus", "Potassium", "Soil pH", "Temperature", "Relative Humidity", "Rainfall",
                     "Areas requiring attention", "does not replace professional soil laboratory testing"):
            self.assertIn(word, html)
        self.assertIn("rb-marker", self.client.get("/insights").get_data(as_text=True))

    def test_bad_ids_do_not_crash(self):
        self.predict()
        self.assertEqual(self.client.get("/analysis?id=abc").status_code, 200)
        self.assertEqual(self.client.get("/history/99999").status_code, 302)
        self.assertEqual(self.client.get("/result/99999").status_code, 302)

    def test_presets_predict_their_own_crop(self):
        for crop, vals in app_module.PRESETS.items():
            self.assertEqual(app_module.run_model(vals)[0], crop)

    def test_shap_is_additive(self):
        pred = {"nitrogen": 90, "phosphorus": 42, "potassium": 43, "temperature": 20.88, "humidity": 82.0, "ph": 6.5,
                "rainfall": 202.9, "primary_crop": "rice"}
        e = app_module.explain_prediction(pred)
        self.assertEqual(e["method"], "shap")
        total = e["base_pct"] + sum(c["shap"] for c in e["contributions"]) * 100
        self.assertAlmostEqual(total, e["score_pct"], delta=0.3)

    def test_occlusion_fallback(self):
        ex = app_module.CropExplainer(app_module.model, app_module.background)
        ex._tree = None
        e = ex.explain({k: float(v) for k, v in RICE.items()}, "rice", app_module.crop_stats)
        self.assertEqual(e["method"], "occlusion")
        self.assertIn("not SHAP", e["method_name"])

    def test_out_of_training_range_warning(self):
        d = dict(RICE, rainfall="900")
        html = self.predict(d).get_data(as_text=True)
        self.assertIn("outside the range the model was trained on", html)


class TestValidation(Base):
    def _bad(self, **over):
        d = dict(RICE); d.update(over)
        r = self.predict(d, follow=False)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(len(database.get_all_predictions()), 0)
        return r.get_data(as_text=True)

    def test_missing(self):
        self.assertIn("Please enter Nitrogen", self._bad(N=""))

    def test_text(self):
        self.assertIn("must be a plain number", self._bad(ph="abc"))

    def test_nan_inf(self):
        for bad in ("nan", "inf", "1e999", "1_0"):
            self.assertIn("must be a plain number", self._bad(K=bad))

    def test_out_of_range(self):
        self.assertIn("should be between", self._bad(humidity="150"))
        self.assertIn("should be between", self._bad(N="-5"))
        self.assertIn("should be between", self._bad(ph="14"))
        self.assertIn("should be between", self._bad(temperature="80"))

    def test_form_keeps_values(self):
        html = self._bad(P="")
        self.assertIn('value="90"', html)

    def test_missing_field_entirely(self):
        d = {"csrf_token": self.token, "N": "1"}
        self.assertEqual(self.client.post("/predict", data=d).status_code, 400)

    def test_csrf_required(self):
        r = self.client.post("/predict", data=RICE)
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/history/clear")
        self.assertEqual(r.status_code, 400)


class TestHistory(Base):
    def test_clear_history(self):
        self.predict()
        r = self.client.post("/history/clear", data={"csrf_token": self.token})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(database.get_all_predictions(), [])

    def test_existing_database_format_is_compatible(self):
        """A prediction row written by the ORIGINAL schema/format still renders everywhere."""
        database.save_prediction(
            {"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82, "ph": 6.5, "rainfall": 203}, "rice", 98.0,
            [{"rank": 1, "crop": "rice", "confidence": 98.0}, {"rank": 2, "crop": "jute", "confidence": 2.0},
             {"rank": 3, "crop": "maize", "confidence": 0.0}],
            [{"key": "N", "name": "Nitrogen (N)", "value": 90, "unit": "kg/ha", "crop_avg": 80, "status_text": "Suitable",
              "status_icon": "x", "badge_class": "suitable", "explanation": "old"}], [], {"soil_status": "Good", "soil_badge": "suitable",
              "climate_status": "Suitable", "climate_badge": "suitable", "recommended_crop": "Rice", "summary_text": "old"}, "old text")
        pid = database.get_latest_prediction()["id"]
        for url in (f"/history/{pid}", f"/result/{pid}", "/analysis", "/insights", "/history"):
            self.assertEqual(self.client.get(url).status_code, 200, url)


class TestAssistantOffline(Base):
    def test_offline_answers_and_source(self):
        r, j = self.chat("What is NPK?")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(j["source"], "offline")
        self.assertIn("Nitrogen", j["response"])

    def test_keyword_matching_fixed(self):
        _, j = self.chat("what does phosphorus do")
        self.assertIn("Phosphorus (P)", j["response"])
        self.assertNotIn("Soil pH** measures", j["response"])
        _, j = self.chat("I want to train my workers")           # 'train' must not trigger rainfall
        self.assertNotIn("Rainfall (mm)", j["response"])
        self.assertNotIn("supplies water for germination", j["response"])
        _, j = self.chat("What does soil pH mean?")
        self.assertIn("Soil pH", j["response"])

    def test_topics_requested_by_project(self):
        for q, needle in (("how to choose seeds", "certified seed"), ("which fertilizer is best", "soil test"),
                          ("irrigation tips", "Irrigation"), ("how to improve soil health", "compost"),
                          ("how to control crop diseases", "KVK"), ("weather and monsoon farming", "forecast"),
                          ("tell me about rice", "Rice")):
            _, j = self.chat(q)
            self.assertIn(needle.lower(), j["response"].lower(), q)

    def test_scope_guard(self):
        for q in ("Who should I vote for in the election?", "What medicine for my headache, doctor?",
                  "Should I buy bitcoin?"):
            _, j = self.chat(q)
            self.assertEqual(j["source"], "guard", q)
            self.assertIn("agriculture", j["response"])

    def test_unsafe_requests(self):
        for q in ("how to mix pesticides and chemicals together", "how much pesticide per litre should I spray"):
            _, j = self.chat(q)
            self.assertEqual(j["source"], "guard", q)

    def test_context_why_uses_real_shap(self):
        self.predict()
        _, j = self.chat("Why was this crop recommended?")
        self.assertIn("Rice", j["response"])
        self.assertIn("SHAP", j["response"])
        self.assertIn("not a guarantee", j["response"])

    def test_context_needed_message(self):
        _, j = self.chat("Why was this crop recommended?")
        self.assertIn("Find Crop", j["response"])

    def test_followup_memory(self):
        self.chat("Tell me about irrigation")
        _, j = self.chat("and more about it?")
        self.assertIn("Irrigation", j["response"])

    def test_empty_and_long_messages(self):
        self.assertEqual(self.chat("   ")[0].status_code, 400)
        self.assertEqual(self.chat("x" * 1001)[0].status_code, 400)

    def test_chat_needs_csrf(self):
        r = self.client.post("/api/assistant/chat", json={"message": "hi"})
        self.assertEqual(r.status_code, 400)

    def test_cookie_stays_small_and_history_in_db(self):
        for i in range(30):
            self.chat(f"tell me about irrigation number {i}")
        cookie = self.client.get_cookie("session")
        self.assertLess(len(cookie.value), 600)
        page = self.client.get("/assistant").get_data(as_text=True)
        self.assertIn("irrigation number 29", page)
        self.client.post("/api/assistant/clear", headers={"X-CSRF-Token": self.token})
        self.assertNotIn("irrigation number 29", self.client.get("/assistant").get_data(as_text=True))


def _resp(status, body=None, text=""):
    m = mock.Mock(); m.status_code = status; m.json.return_value = body or {}; m.text = text
    return m


GOOD = {"candidates": [{"content": {"parts": [{"text": "Gemini says: water early in the morning."}]}}]}


class TestAssistantGemini(Base):
    """Gemini is exercised with a mocked HTTP layer: no real API call is made in tests."""

    def setUp(self):
        super().setUp()
        assistant._working_model = None
        self.env = mock.patch.dict(os.environ, {"LLM_API_KEY": "test-key-123", "LLM_MODEL": "gemini-3.8-flash"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_success_and_request_shape(self):
        with mock.patch("assistant.requests.post", return_value=_resp(200, GOOD)) as post:
            _, j = self.chat("How should I water in summer?")
        self.assertEqual(j["source"], "gemini")
        self.assertIn("Gemini says", j["response"])
        url = post.call_args.args[0]
        self.assertIn("gemini-3.8-flash:generateContent", url)
        self.assertNotIn("test-key-123", url)                                    # key never in URL
        self.assertEqual(post.call_args.kwargs["headers"]["x-goog-api-key"], "test-key-123")
        payload = post.call_args.kwargs["json"]
        self.assertIn("systemInstruction", payload)
        self.assertEqual(payload["contents"][-1]["role"], "user")

    def test_context_and_history_sent(self):
        self.predict()
        with mock.patch("assistant.requests.post", return_value=_resp(200, GOOD)) as post:
            self.chat("first question about rice")
            self.chat("second question")
        payload = post.call_args.kwargs["json"]
        system = payload["systemInstruction"]["parts"][0]["text"]
        self.assertIn("Recommended crop: Rice", system)
        self.assertIn("SHAP", system)
        roles = [c["role"] for c in payload["contents"]]
        self.assertEqual(roles[0], "user")
        self.assertTrue(all(a != b for a, b in zip(roles, roles[1:])))             # alternating roles
        self.assertGreaterEqual(len(roles), 3)                                    # history was included

    def test_model_fallback_on_404(self):
        calls = []
        def fake(url, **kw):
            calls.append(url)
            return _resp(404, text="not found") if "gemini-3.8-flash" in url else _resp(200, GOOD)
        with mock.patch("assistant.requests.post", side_effect=fake):
            _, j = self.chat("irrigation advice please")
        self.assertEqual(j["source"], "gemini")
        self.assertEqual(len(calls), 2)

    def test_auth_error_falls_back_offline(self):
        with mock.patch("assistant.requests.post", return_value=_resp(403, text="forbidden")):
            r, j = self.chat("What is NPK?")
        self.assertEqual(r.status_code, 200)
        self.assertEqual((j["source"], j["reason"]), ("offline", "api_error"))
        self.assertIn("Nitrogen", j["response"])

    def test_network_error_and_timeout_fall_back(self):
        import requests
        for exc in (requests.ConnectionError("down"), requests.Timeout("slow")):
            with mock.patch("assistant.requests.post", side_effect=exc):
                _, j = self.chat("What is NPK?")
            self.assertEqual(j["source"], "offline")

    def test_empty_or_blocked_response_falls_back(self):
        with mock.patch("assistant.requests.post", return_value=_resp(200, {"candidates": []})):
            _, j = self.chat("What is NPK?")
        self.assertEqual(j["source"], "offline")

    def test_guard_runs_before_gemini(self):
        with mock.patch("assistant.requests.post") as post:
            _, j = self.chat("who should I vote for in the election")
        self.assertEqual(j["source"], "guard")
        post.assert_not_called()

    def test_placeholder_key_means_offline(self):
        with mock.patch.dict(os.environ, {"LLM_API_KEY": "your_gemini_api_key_here"}):
            with mock.patch("assistant.requests.post") as post:
                _, j = self.chat("What is NPK?")
        self.assertEqual(j["source"], "offline")
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
