"""Tests for the refactored VIGIL UI assets, accessibility markup, and server endpoints."""
from __future__ import annotations

from html.parser import HTMLParser
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _MarkupInspector(HTMLParser):
    """Collect element attributes, labels, and inline handlers from index.html."""

    def __init__(self) -> None:
        super().__init__()
        self.labels_for: set[str] = set()
        self.elements_by_id: dict[str, dict[str, str | None]] = {}
        self.inline_img_handlers: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "label" and attr_map.get("for"):
            self.labels_for.add(attr_map["for"] or "")
        if attr_map.get("id"):
            self.elements_by_id[attr_map["id"] or ""] = attr_map
        if tag == "img":
            for key in ("onload", "onerror"):
                if key in attr_map:
                    self.inline_img_handlers.append(key)


def test_static_assets_and_css_definitions():
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient
    import server

    with TestClient(server.app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        html = r_html.text
        assert "/static/styles.css" in html
        assert "/static/app.js" in html

        r_css = client.get("/static/styles.css")
        assert r_css.status_code == 200
        css = r_css.text
        for token in (
            ".badge-tokens",
            ".badge-latency",
            ".status-pill.degraded",
            ".tag-degraded",
            ".nav-rail",
            ".filmstrip-item",
            ".camera-grid",
            ".runs-table",
            "@keyframes flash",
            "@keyframes fadeIn",
            ":focus-visible",
            "@media (prefers-reduced-motion: reduce)",
        ):
            assert token in css

        r_js = client.get("/static/app.js")
        assert r_js.status_code == 200
        js = r_js.text
        for symbol in (
            "applyGateFrame",
            "uploadVideoFile",
            "audioCapture",
            "btnExportJson",
            "btnExportCsv",
            "btnBackendSettings",
            "btnTestBackend",
            "runIdInput",
            "switchView",
            "renderFilmstrip",
            "renderAudioChart",
            "renderBurnChart",
            "renderHealthChart",
            "loadServerRuns",
            "case 'degraded':",
            "clearInterval(wsPingTimer)",
        ):
            assert symbol in js


def test_ui_accessibility_and_idle_img_state():
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient
    import server

    with TestClient(server.app) as client:
        html = client.get("/").text

    inspector = _MarkupInspector()
    inspector.feed(html)

    assert not inspector.inline_img_handlers
    live_img = inspector.elements_by_id.get("liveFeedImg", {})
    assert "src" not in live_img

    expected_labeled_ids = [
        "url",
        "tau",
        "provider",
        "geminiKey",
        "audioCapture",
        "adaptive",
        "esc",
        "gate",
        "bounded",
        "filterInput",
        "backendUrlInput",
        "apiTokenInput",
        "runIdInput",
        "emitThumbnails",
    ]
    for elem_id in expected_labeled_ids:
        assert elem_id in inspector.labels_for, f"missing <label for='{elem_id}'>"

    assert "modelBadge" in inspector.elements_by_id
    assert "mockBadge" not in inspector.elements_by_id
    assert 'value="gemini"' in html
    assert 'value="vllm"' in html

    err_banner = inspector.elements_by_id.get("errBanner", {})
    assert err_banner.get("role") == "alert"
    assert err_banner.get("aria-live") == "assertive"

    ci_body = inspector.elements_by_id.get("ciBody", {})
    assert ci_body.get("aria-live") == "polite"


def test_server_unbounded_mode_and_websocket_lifecycle():
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient
    import server

    clip = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sample",
        "demo_clip.avi",
    )

    with TestClient(server.app) as client:
        with client.websocket_connect("/ws") as ws:
            r_start = client.post(
                "/api/start",
                json={
                    "url": clip,
                    "provider": "mock",
                    "audio": False,
                    "bounded": False,
                    "run_id": "ui-test-unbounded",
                },
            )
            assert r_start.status_code == 200
            status = r_start.json()["status"]
            assert status["memory"]["mode"] == "append_only"
            assert status["provider"] == "mock"
            assert "queue_depth" in status
            assert "queue_maxsize" in status
            assert "escalated" in status

            seen_started = False
            for _ in range(10):
                ev = ws.receive_json()
                if ev.get("type") == "started":
                    seen_started = True
                    break
            assert seen_started

            r_stop = client.post("/api/stop")
            assert r_stop.status_code == 200
            assert r_stop.json()["ok"] is True


def test_dashboard_endpoints_pricing_runs_and_thumbnails():
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient
    import server

    clip = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sample",
        "demo_clip.avi",
    )

    with TestClient(server.app) as client:
        r_price = client.get("/api/pricing")
        assert r_price.status_code == 200
        assert "usd_to_inr" in r_price.json()

        r_start = client.post(
            "/api/start",
            json={
                "url": clip,
                "provider": "mock",
                "audio": False,
                "emit_thumbnails": True,
                "run_id": "ui-runs-test",
            },
        )
        assert r_start.status_code == 200
        client.post("/api/stop")

        r_runs = client.get("/api/runs")
        assert r_runs.status_code == 200
        runs = r_runs.json()["runs"]
        assert any(r["run_id"] == "ui-runs-test" for r in runs)

        r_csv = client.get("/api/runs/ui-runs-test/csv")
        assert r_csv.status_code == 200
        assert "chunk_index" in r_csv.text

        r_bad = client.get("/api/runs/does-not-exist/csv")
        assert r_bad.status_code == 404
