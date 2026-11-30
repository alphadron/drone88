import pytest

from geosafe.api.app import create_app
from geosafe.core.config import Settings
from geosafe.core.registry import ModuleLoadError


def test_health_and_modules(client):
    h = client.get("/health").json()
    assert h["internal_crs"] == "EPSG:5186" and h["kigam"] == "mock"
    names = {m["name"] for m in client.get("/api/v1/modules").json()}
    assert {"coords", "sites", "kigam", "risk", "boring", "viz", "report"} <= names


def test_site_registration_absolute_coords(client, site_id):
    s = client.get(f"/api/v1/sites/{site_id}").json()
    assert abs(s["area_m2"] - 70 * 69) < 1.0
    assert s["boundary_internal"]["crs"] == "EPSG:5186"
    assert s["centroid_wgs84"]["crs"] == "EPSG:4326"
    assert 126.9 < s["centroid_wgs84"]["x"] < 127.0


def test_site_rejects_out_of_korea(client):
    bad = {"project_name": "x", "boundary": {"type": "Polygon", "crs": "EPSG:4326",
                                             "coordinates": [[[0, 0], [0.01, 0], [0.01, 0.01], [0, 0]]]}}
    assert client.post("/api/v1/sites", json=bad).status_code == 400


def test_full_pipeline(client, site_id):
    geo = client.get(f"/api/v1/sites/{site_id}/geology").json()
    assert geo["mock"] is True and geo["summary"]["geologic_boundary_crossing"] is True
    assert geo["summary"]["fault_within_buffer"] is True

    risk = client.post(f"/api/v1/sites/{site_id}/risk", json={}).json()
    assert risk["overall_risk"] in ("HIGH", "VERY_HIGH")
    assert risk["provenance"]["review_required"] is True

    plan = client.post(f"/api/v1/sites/{site_id}/borings/plan", json={}).json()
    assert 3 <= plan["recommended_boring_count"] <= 12
    assert all(b["position_internal"]["crs"] == "EPSG:5186" for b in plan["borings"])
    assert any(b["priority"] == "HIGH" for b in plan["borings"])
    assert all(b["planned_depth_m"] >= 17 for b in plan["borings"])  # 12 m + 6 m 이상

    html = client.get(f"/api/v1/sites/{site_id}/map").text
    assert "leaflet" in html.lower() and "종합 위험도" in html

    rep = client.post(f"/api/v1/sites/{site_id}/reports?format=md").text
    assert "보링·토질조사 계획" in rep and "BH-01" in rep
    gj = client.post(f"/api/v1/sites/{site_id}/reports?format=geojson").json()
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 1 + plan["recommended_boring_count"]


def test_existing_boring_is_reused(client, site_id):
    first = client.post(f"/api/v1/sites/{site_id}/borings/plan", json={}).json()
    b = first["borings"][0]["position_internal"]
    again = client.post(f"/api/v1/sites/{site_id}/borings/plan", json={
        "existing_borings": [{"boring_id": "BH-2023-01", "x": b["x"] + 3, "y": b["y"], "crs": "EPSG:5186",
                              "depth_m": 40}]}).json()
    assert again["reused_existing"] == ["BH-2023-01"]


def test_realtime_events_rain_and_sensor(client, site_id):
    a = client.put(f"/api/v1/sites/{site_id}/rain/mock",
                   json={"hourly_mm": 32.5, "cumulative_24h_mm": 128, "forecast_6h_mm": 45}).json()
    assert a["alert_level"] == "ORANGE" and a["risk"]["cut_slope"] == "HIGH"
    client.post(f"/api/v1/sites/{site_id}/monitoring", json={
        "sensor_id": "INC-1", "sensor_type": "INCLINOMETER", "value": {"displacement_mm": 30},
        "threshold": {"warning_mm": 15, "action_mm": 25}})
    topics = [e["topic"] for e in client.get(f"/api/v1/sites/{site_id}/events").json()]
    assert "rain.alert" in topics and "sensor.alert" in topics


def test_websocket_stream(client, site_id):
    with client.websocket_connect(f"/ws/sites/{site_id}/events") as ws:
        client.post(f"/api/v1/sites/{site_id}/monitoring", json={
            "sensor_id": "PZ-1", "sensor_type": "PIEZOMETER", "value": {"level_m": -1.0},
            "threshold": {"warning_m": 0.5}})
        msg = ws.receive_json()
        assert msg["topic"] == "sensor.alert" and msg["site_id"] == site_id


def test_agents(client, site_id):
    names = {a["name"] for a in client.get("/api/v1/agents").json()}
    assert {"site_analysis", "rain_watch", "market_watch", "rnd_agenda"} <= names
    r = client.post("/api/v1/agents/site_analysis/run", json={"site_id": site_id}).json()
    assert r["ok"] and r["needs_review"] and "report_markdown" in r["outputs"]
    mw = client.post("/api/v1/agents/market_watch/run", json={"params": {"month": "2026-12"}}).json()
    assert "2026-12" in mw["outputs"]["report_markdown"]
    ag = client.post("/api/v1/agents/rnd_agenda/run", json={}).json()
    assert any("KIGAM" in i for i in ag["outputs"]["items"])


def test_module_toggle_and_dependency_errors():
    from fastapi.testclient import TestClient

    # risk 없이 기동 → 리스크 API 없음, Agent 는 해당 단계 skipped
    app = create_app(Settings(modules=("coords", "sites", "kigam", "report"), rain_poll_seconds=0))
    with TestClient(app) as c:
        paths = app.openapi()["paths"]
        assert "/api/v1/sites/{site_id}/risk" not in paths
        from tests.conftest import SITE_PAYLOAD

        sid = c.post("/api/v1/sites", json=SITE_PAYLOAD).json()["site_id"]
        r = c.post("/api/v1/agents/site_analysis/run", json={"site_id": sid}).json()
        assert {s["tool"]: s["status"] for s in r["steps"]}["risk"] == "skipped"
    # 의존 모듈 누락 시 명확한 오류
    with pytest.raises(ModuleLoadError):
        create_app(Settings(modules=("sites",)))
