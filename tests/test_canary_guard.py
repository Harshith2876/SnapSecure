"""Tests for the standalone canary clipboard-trap demo (demo/canary/canary_guard.py).

No real clipboard and no real desktop notifications: the registry/alert paths
use a temp dir and the notifier is mocked.
"""

import json
import re
import threading
import urllib.request

import pytest

from demo.canary import canary_guard as cg


@pytest.fixture
def tmp_paths(tmp_path, monkeypatch):
    reg = tmp_path / "registry.json"
    log = tmp_path / "canary_alerts.log"
    monkeypatch.setattr(cg, "REGISTRY_PATH", str(reg))
    monkeypatch.setattr(cg, "ALERT_LOG", str(log))
    cg.reset_registry()
    return reg, log


# --- token + regex -------------------------------------------------------------------

def test_token_generation_is_unique_and_formatted():
    tokens = {cg.generate_token() for _ in range(5000)}
    assert len(tokens) == 5000, "canary tokens collided"
    assert all(re.fullmatch(r"CNRY-[0-9a-f]{32}", t) for t in tokens)


def test_regex_extracts_only_canary_tokens():
    token = cg.generate_token()
    blob = f"user password=hunter2\nAKIAIOSFODNN7EXAMPLE\nkey: {token}\nnote: lunch"
    found = cg.TOKEN_RE.findall(blob)
    assert found == [token]
    joined = "".join(found)
    assert "hunter2" not in joined and "AKIA" not in joined and "lunch" not in joined


# --- localhost guard -----------------------------------------------------------------

def test_non_localhost_host_is_refused():
    for bad in ("evil.example.com", "169.254.169.254", "10.0.0.5"):
        with pytest.raises(ValueError):
            cg.assert_localhost(bad)
    for ok in ("127.0.0.1", "localhost", "::1"):
        cg.assert_localhost(ok)                      # must not raise


def test_build_server_refuses_non_localhost_bind():
    with pytest.raises(ValueError):
        cg.build_server("0.0.0.0", 0)


# --- HTTP alert path -----------------------------------------------------------------

def _serve(monkeypatch):
    notes = []
    monkeypatch.setattr(
        cg, "desktop_notify",
        lambda *a, **k: (notes.append((a, k)), {"method": "mock", "argv": None, "delivered": True})[1],
    )
    srv = cg.build_server("127.0.0.1", 0)            # ephemeral port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1], notes


def _post(port, payload, ua="clipboard-thief/1.0"):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/submit", data=data, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": ua},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, resp.read()


def test_registered_token_fires_alert(tmp_paths, monkeypatch):
    _reg, log = tmp_paths
    token = cg.generate_token()
    cg.register_token(token)
    srv, port, notes = _serve(monkeypatch)
    try:
        status, body = _post(port, {"key": token})
    finally:
        srv.shutdown()
    assert status == 200 and b"ok" in body            # bland response
    assert log.exists(), "no alert was logged"
    logged = log.read_text(encoding="utf-8")
    assert token[:9] in logged and "source_ip=127.0.0.1" in logged
    assert "clipboard-thief/1.0" in logged
    assert len(notes) == 1, "desktop notification was not invoked"


def test_unknown_token_does_not_fire(tmp_paths, monkeypatch):
    _reg, log = tmp_paths
    cg.register_token(cg.generate_token())            # a *different* token is registered
    srv, port, notes = _serve(monkeypatch)
    try:
        status, _ = _post(port, {"key": "CNRY-" + "0" * 32})
    finally:
        srv.shutdown()
    assert status == 200                              # same bland response, no tell
    assert (not log.exists()) or log.read_text().strip() == "", "unknown token logged an alert"
    assert notes == [], "unknown token fired a notification"


def test_bad_request_gets_same_bland_200_without_alert(tmp_paths, monkeypatch):
    _reg, log = tmp_paths
    cg.register_token(cg.generate_token())
    srv, port, notes = _serve(monkeypatch)
    try:
        status, body = _post(port, {"not_a_key": "garbage"})
    finally:
        srv.shutdown()
    assert status == 200 and b"ok" in body
    assert (not log.exists()) or log.read_text().strip() == ""
    assert notes == []


# --- notification selection / fallback ----------------------------------------------

def test_desktop_notify_uses_runner_then_falls_back_to_console():
    calls = []
    res = cg.desktop_notify("t", "m", system="Darwin", runner=lambda *a, **k: calls.append(a))
    assert res["method"] == "osascript" and len(calls) == 1
    calls.clear()
    res = cg.desktop_notify("t", "m", system="Plan9", runner=lambda *a, **k: calls.append(a))
    assert res["method"] == "console" and calls == []
