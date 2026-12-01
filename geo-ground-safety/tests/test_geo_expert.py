"""지질 전문가 해석(geo_expert) 모듈 테스트."""

from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

from geosafe.api.app import create_app
from geosafe.core.config import DEFAULT_MODULES, Settings
from geosafe.core.schemas import (
    GeoJSONGeometry,
    GeologyFeature,
    GeologyResult,
    GeologySummary,
)
from geosafe.modules.geo_expert import knowledge as K
from geosafe.modules.geo_expert.interpret import GeologyInterpreter
from geosafe.modules.geo_expert.kinematics import (
    intersection,
    markland,
    slope_ratio_to_angle,
)
from geosafe.modules.geo_expert.models import InterpretRequest
from geosafe.modules.geo_expert.narrative import enrich

from .conftest import SITE_PAYLOAD

DISC = {"discontinuities": [
    {"name": "J1", "kind": "sheeting", "dip": 35, "dip_direction": 140},
    {"name": "J2", "kind": "joint", "dip": 70, "dip_direction": 230},
    {"name": "J3", "kind": "joint", "dip": 80, "dip_direction": 320}]}


# ── 지식베이스 ─────────────────────────────────────────────────────
@pytest.mark.parametrize("text,key", [
    ("흑운모화강암", "granite"), ("호상편마암", "gneiss"), ("석회암(조선누층군)", "limestone"),
    ("흑색셰일", "shale"), ("석회규산염암", "schist"), ("Granodiorite", "granite"), ("현무암", "basalt"),
    ("충적층", "alluvium"), ("알 수 없는 암석", "unknown"), (None, "unknown")])
def test_match_lithology(text, key):
    assert K.match_lithology(text).key == key


def test_kb_integrity():
    for lit in K.LITHOLOGIES:
        assert all(h in K.HAZARDS for h in lit.hazards), lit.key
        assert lit.ucs_fresh_mpa[0] <= lit.ucs_fresh_mpa[1]
    for u in K.GEO_UNITS:
        assert all(h in K.HAZARDS for h in u.hazards)
    assert K.match_geo_unit("오르도비스기").key == "joseon"
    assert K.in_southeast_seismic_zone(129.21, 35.85)  # 경주
    assert not K.in_southeast_seismic_zone(126.98, 37.57)  # 서울


# ── 운동학 해석 ───────────────────────────────────────────────────
def test_slope_angle():
    assert slope_ratio_to_angle("1:1") == pytest.approx(45.0)
    assert slope_ratio_to_angle("1:0.8") == pytest.approx(51.34, abs=0.01)


def test_intersection_symmetric_wedge():
    plunge, trend = intersection(60, 135, 60, 225)
    assert trend == pytest.approx(180.0, abs=0.1)
    assert plunge == pytest.approx(50.77, abs=0.1)  # tan(p)=tan60·cos45


def test_markland_modes():
    res = {(k.mode, k.sets): k.feasible for k in markland(51.3, 135, [("J1", 35, 140), ("J2", 70, 230), ("J3", 80, 320)], 30)}
    assert res[("PLANAR", "J1")] is True
    assert res[("PLANAR", "J2")] is False
    assert res[("TOPPLING", "J3")] is True
    assert res[("WEDGE", "J1×J2")] is True
    # 마찰각보다 완만한 면은 평면파괴 불성립
    assert markland(51.3, 135, [("J", 25, 135)], 30)[0].feasible is False


# ── 엔진 단위 (합성 지질결과) ───────────────────────────────────────
def _site(client: TestClient, **construction):
    p = copy.deepcopy(SITE_PAYLOAD)
    p["construction"].update(construction)
    return client.post("/api/v1/sites", json=p).json()


def _geo_with(site_json, lith: str, age: str | None) -> tuple:
    from geosafe.core.schemas import Site

    site = Site(**site_json)
    b = site.boundary_internal.coordinates[0]
    xs, ys = [p[0] for p in b], [p[1] for p in b]
    ring = [[min(xs) - 500, min(ys) - 500], [max(xs) + 500, min(ys) - 500], [max(xs) + 500, max(ys) + 500],
            [min(xs) - 500, max(ys) + 500], [min(xs) - 500, min(ys) - 500]]
    f = GeologyFeature(dataset_id="geology_50k", lithology=lith, geologic_age=age,
                       geometry=GeoJSONGeometry(type="Polygon", coordinates=[ring], crs="EPSG:5186"))
    geo = GeologyResult(site_id=site.site_id, buffer_m=300, datasets=["geology_50k"], features=[f],
                        summary=GeologySummary(dominant_lithology=lith, lithologies=[lith], feature_count=1))
    return site, geo


def test_limestone_karst(client):
    site, geo = _geo_with(_site(client), "석회암", "오르도비스기")
    r = GeologyInterpreter().interpret(site, geo)
    codes = [h.code for h in r.hazards]
    assert "KARST_CAVITY" in codes and r.hazards[0].code == "KARST_CAVITY"
    assert any("전기비저항" in i.method for i in r.investigations if i.priority == "필수")
    assert "조선누층군" in r.regional.units[0]
    assert r.confidence == "medium" and not r.mock


def test_alluvium_profile_and_groundwater(client):
    site, geo = _geo_with(_site(client, excavation_depth_m=8.0), "충적층(모래·점토)", "제4기")
    r = GeologyInterpreter().interpret(site, geo)
    assert r.profile[1].name == "충적층"
    assert r.groundwater.depth_range_m == (1.0, 3.0) and r.groundwater.excavation_below_gwl
    assert r.excavatability.soil_pct == 100
    assert {"SOFT_CLAY", "BOILING"} <= {h.code for h in r.hazards}


def test_measured_groundwater_overrides(client):
    site, geo = _geo_with(_site(client, excavation_depth_m=5.0), "화강암", "쥐라기")
    r = GeologyInterpreter().interpret(site, geo, InterpretRequest(groundwater_depth_m=9.0))
    assert r.groundwater.measured and not r.groundwater.excavation_below_gwl


def test_no_geology_is_graceful(client):
    from geosafe.core.schemas import Site

    r = GeologyInterpreter().interpret(Site(**_site(client)), None)
    assert r.confidence == "low" and r.dominant is None
    assert any("조회되지 않아" in g for g in r.data_gaps)


# ── API·통합 ──────────────────────────────────────────────────────
def test_interpretation_api_with_kinematics(client):
    sid = _site(client, cut_slope={"height_m": 8.0, "slope_ratio": "1:0.8", "aspect_deg": 135})["site_id"]
    r = client.post(f"/api/v1/sites/{sid}/geology/interpretation", json=DISC)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["mock"] and d["dominant"]["kb_key"] == "granite"
    assert d["structure"]["boundary_crossing"] and d["structure"]["nearest_fault_m"] is not None
    assert {"KIN_PLANAR", "KIN_WEDGE", "KIN_TOPPLE", "FAULT_ZONE", "CONTACT_ZONE"} <= {h["code"] for h in d["hazards"]}
    assert d["profile"][-1]["bottom_m"] is None
    assert d["executive_summary"] and d["key_findings"]
    assert "합성" in d["data_gaps"][0]


def test_report_formats(client, site_id):
    html = client.post(f"/api/v1/sites/{site_id}/geology/report?format=html", json={})
    assert html.status_code == 200 and "<svg" in html.text and "지질 위험요인 평가" in html.text
    md = client.post(f"/api/v1/sites/{site_id}/geology/report?format=md", json={}).text
    assert md.startswith("# ") and "## 7. 조사 권고" in md
    js = client.post(f"/api/v1/sites/{site_id}/geology/report?format=json", json={}).json()
    assert js["kb_version"] == K.KB_VERSION


def test_combined_report_includes_geo_sections(client, site_id):
    client.post(f"/api/v1/sites/{site_id}/geology/interpretation", json={})
    md = client.post(f"/api/v1/sites/{site_id}/reports?format=md").text
    assert "2-1. 지질 종합 소견" in md and "2-3. 지질 위험요인" in md


def test_geology_report_agent(client, site_id):
    r = client.post("/api/v1/agents/geology_report/run", json={"site_id": site_id, "params": {**DISC, "format": "md"}}).json()
    assert r["ok"] and r["outputs"]["format"] == "md" and r["outputs"]["report"].startswith("# ")
    assert [s["tool"] for s in r["steps"]] == ["geology", "geo_expert", "render"]


def test_module_can_be_disabled():
    mods = tuple(m for m in DEFAULT_MODULES if m != "geo_expert")
    with TestClient(create_app(Settings(rain_poll_seconds=0, modules=mods))) as c:
        sid = c.post("/api/v1/sites", json=SITE_PAYLOAD).json()["site_id"]
        assert c.post(f"/api/v1/sites/{sid}/reports?format=md").status_code == 200
        assert c.post(f"/api/v1/sites/{sid}/geology/interpretation", json={}).status_code == 404
        r = c.post("/api/v1/agents/geology_report/run", json={"site_id": sid}).json()
        assert r["ok"] is False


def test_knowledge_endpoint(client):
    d = client.get("/api/v1/geo-expert/knowledge").json()
    assert len(d["lithologies"]) >= 14 and len(d["hazards"]) >= 20


# ── LLM 서술: 사실 묶음 밖 수치는 폐기 ─────────────────────────────────
class _FakeLLM:
    name = "fake"

    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, system: str, prompt: str) -> str:
        return self.text


def test_llm_narrative_grounding(client):
    site, geo = _geo_with(_site(client), "화강암", "쥐라기")
    base = GeologyInterpreter().interpret(site, geo)
    bad = enrich(base.model_copy(deep=True), _FakeLLM("연암은 GL-37.5 m에서 출현한다."))
    assert bad.narrative_by.startswith("template") and bad.executive_summary == base.executive_summary
    good = enrich(base.model_copy(deep=True), _FakeLLM("기반암은 화강암류로 추정된다. 시추로 확인을 권고한다."))
    assert good.narrative_by == "llm:fake"
