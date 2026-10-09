"""Tests for the canary clipboard trap demo.

These never touch the real OS clipboard or a live server: the plant and scraper
take injectable clipboard / HTTP functions, and the registry is exercised
directly or through the Flask test client.
"""

import re
import unittest

from core.canary_trap import CanaryTrapRegistry, default_registry
from demo.canary_clipboard import plant, scraper_demo

TOKEN_RE = re.compile(r"^CNRY-[0-9a-f]{32}$")


class TokenGenerationTests(unittest.TestCase):
    def test_token_generation_is_unique_and_well_formed(self):
        tokens = {plant.generate_canary_token() for _ in range(5000)}
        self.assertEqual(5000, len(tokens), "canary tokens collided")
        self.assertTrue(all(TOKEN_RE.match(t) for t in tokens), "bad token format")

    def test_decoy_secret_looks_like_a_key_and_embeds_the_token(self):
        token = plant.generate_canary_token()
        decoy = plant.build_decoy_secret(token)
        self.assertTrue(decoy.startswith("sk-ant-live-"), decoy)
        self.assertIn(token, decoy)
        # The scraper's pattern must find exactly this token inside the decoy.
        self.assertEqual([token], scraper_demo.extract_canary_tokens(decoy))


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.alerts = []
        self.reg = CanaryTrapRegistry(on_alert=self.alerts.append)

    def test_registry_match_logs_incident_and_fires_alert(self):
        token = plant.generate_canary_token()
        self.reg.register(token, "alice")
        with self.assertLogs("SnapSecure.CanaryTrap", level="CRITICAL") as logs:
            incident = self.reg.submit(token, source_ip="127.0.0.1", user_agent="evil-scraper/1.0")
        self.assertIsNotNone(incident)
        self.assertEqual("alice", incident.user_id)
        self.assertEqual("127.0.0.1", incident.source_ip)
        self.assertEqual("evil-scraper/1.0", incident.user_agent)
        self.assertEqual(1, len(self.alerts), "alert action did not fire")
        self.assertEqual(1, len(self.reg.incidents()))
        self.assertTrue(any("CANARY TRIPPED" in line for line in logs.output))

    def test_unknown_token_has_no_side_effects(self):
        self.reg.register(plant.generate_canary_token(), "alice")   # a different, known token
        before = len(self.reg.incidents())
        result = self.reg.submit("CNRY-" + "0" * 32, source_ip="127.0.0.1")
        self.assertIsNone(result)
        self.assertEqual(before, len(self.reg.incidents()), "unknown token recorded an incident")
        self.assertEqual(0, len(self.alerts), "unknown token fired an alert")

    def test_unknown_token_does_not_log(self):
        # assertNoLogs is cleaner but new; assertLogs failing to capture proves silence.
        with self.assertRaises(AssertionError):
            with self.assertLogs("SnapSecure.CanaryTrap", level="INFO"):
                self.reg.submit("CNRY-" + "f" * 32)


class ScraperTests(unittest.TestCase):
    def test_non_localhost_target_is_refused(self):
        for bad in ("http://evil.example.com/internal/trap/submit",
                    "https://169.254.169.254/latest", "http://10.0.0.5:5000/x"):
            with self.assertRaises(ValueError):
                scraper_demo.assert_localhost(bad)

    def test_non_localhost_run_refuses_before_reading_clipboard(self):
        touched = {"read": False}

        def tripwire():
            touched["read"] = True
            return "CNRY-" + "a" * 32

        with self.assertRaises(ValueError):
            scraper_demo.run_scraper("http://evil.example.com/x", clipboard_read=tripwire)
        self.assertFalse(touched["read"], "clipboard was read before the localhost check")

    def test_localhost_variants_are_allowed(self):
        for ok in ("http://127.0.0.1:5000/internal/trap/submit",
                   "http://localhost:5000/x", "http://[::1]:5000/x"):
            scraper_demo.assert_localhost(ok)       # must not raise

    def test_scraper_sends_only_canary_tokens(self):
        token = plant.generate_canary_token()
        # Clipboard also holds a real-looking secret and a password that must NEVER be sent.
        clipboard = f"user password=hunter2\nAKIAIOSFODNN7EXAMPLE\nkey: {token}\nnote: lunch"
        posted = []

        def fake_post(url, json=None, timeout=None):
            posted.append(json)
            class R:
                status_code = 200
            return R()

        result = scraper_demo.run_scraper(
            "http://127.0.0.1:5000/internal/trap/submit",
            clipboard_read=lambda: clipboard, http_post=fake_post,
        )
        self.assertEqual([token], result["found"])
        self.assertEqual([{"token": token}], posted, "something other than a canary token was sent")
        blob = str(posted)
        self.assertNotIn("hunter2", blob)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", blob)
        self.assertNotIn("lunch", blob)


class PlantTests(unittest.TestCase):
    def test_plant_registers_token_and_writes_decoy_to_clipboard(self):
        reg = CanaryTrapRegistry()
        written = {}
        result = plant.plant_clipboard_canary(
            "bob",
            register_fn=lambda t, u: reg.register(t, u),
            clipboard_write=lambda text: written.setdefault("text", text),
        )
        self.assertTrue(TOKEN_RE.match(result["token"]))
        self.assertTrue(reg.is_registered(result["token"]))
        self.assertIn(result["token"], written["text"])          # decoy on clipboard carries the token
        self.assertEqual(result["decoy_secret"], written["text"])

    def test_plant_refuses_non_localhost_server(self):
        with self.assertRaises(ValueError):
            plant._default_register("http://evil.example.com", "CNRY-x", "bob")


class EndpointTests(unittest.TestCase):
    def setUp(self):
        import app
        self.client = app.app.test_client()
        default_registry.reset()

    def tearDown(self):
        default_registry.reset()

    def test_full_http_trap_flow(self):
        token = plant.generate_canary_token()
        # Plant registers over localhost.
        reg = self.client.post("/internal/trap/register", json={"token": token, "user_id": "carol"})
        self.assertEqual(200, reg.status_code)

        # Scraper submits the stolen token -> bland 200, incident recorded.
        hit = self.client.post("/internal/trap/submit", json={"token": token},
                               headers={"User-Agent": "evil-scraper/9"})
        self.assertEqual(200, hit.status_code)
        self.assertEqual("ok", hit.get_json().get("status"))

        # Unknown token -> 404, no incident.
        miss = self.client.post("/internal/trap/submit", json={"token": "CNRY-" + "1" * 32})
        self.assertEqual(404, miss.status_code)

        # Presenter view shows exactly one tripped canary, for the right user.
        incidents = self.client.get("/internal/trap/incidents").get_json()["incidents"]
        self.assertEqual(1, len(incidents))
        self.assertEqual("carol", incidents[0]["user_id"])
        self.assertEqual(token, incidents[0]["token"])
        self.assertEqual("evil-scraper/9", incidents[0]["user_agent"])

    def test_register_requires_token_and_user_id(self):
        self.assertEqual(400, self.client.post("/internal/trap/register", json={"token": "CNRY-x"}).status_code)
        self.assertEqual(400, self.client.post("/internal/trap/register", json={"user_id": "x"}).status_code)


if __name__ == "__main__":
    unittest.main()
