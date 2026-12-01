"""AI 기능 모듈 4종 (joints·landslide·rockid·geoprops) 및 현장 AI 판독 Agent 테스트."""

from __future__ import annotations

import numpy as np
import pytest

from geosafe.ml.imageio import encode_b64, to_gray
from geosafe.ml.metrics import iou, precision_recall, roc_auc
from geosafe.modules.coords.crs import transform_point


# ── ① 절리 ───────────────────────────────────────────────────────
def test_joint_extraction_benchmark_synthetic() -> None:
    """합성 암반면 정답 대비 IoU ≥ 0.45 (C31 R-DoGAN 공개 기준선 0.453)."""
    from geosafe.modules.joints.extract import extract, rasterize_segments
    from geosafe.modules.joints.synthetic import rock_face

    for seed in (7, 11):
        rgb, truth = rock_face(seed=seed)
        ex = extract(to_gray(rgb))
        pred = rasterize_segments(ex.segments, truth.shape, 3)
        assert iou(pred, truth) >= 0.45
        p, r = precision_recall(pred, truth, tol_px=2)
        assert p >= 0.8 and r >= 0.8


def test_joint_sets_and_orientation() -> None:
    from geosafe.modules.joints import geometry as G
    from geosafe.modules.joints.extract import extract
    from geosafe.modules.joints.synthetic import rock_face

    rgb, _ = rock_face(seed=7, sets=((35.0, 70.0), (125.0, 95.0)))
    sets = G.classify_sets(extract(to_gray(rgb)).segments, rgb.shape[:2])
    angles = sorted(s.mean_angle_deg for s in sets)
    assert len(sets) == 2
    assert abs(angles[0] - 35) < 5 and abs(angles[1] - 125) < 5
    spacing = {round(s.mean_angle_deg / 10): s.spacing_px for s in sets}
    assert 60 < spacing[4] < 80 and 80 < spacing[12] < 110  # 설계 간격 70·95 px
    # 정면 사면(65/180) 위 수평 트레이스 → 주향 방향(270°), 수직 트레이스 → 경사방향 선(180/65)
    t, p = G.face_trace_to_line(0, 65, 180)
    assert (round(t) % 180, round(p)) == (90, 0)
    t, p = G.face_trace_to_line(90, 65, 180)
    assert (round(t), round(p)) == (180, 65)
    assert G.rqd_priest_hudson(0.0) == pytest.approx(100.0)
    assert G.rqd_priest_hudson(10.0) == pytest.approx(73.6, abs=0.1)


def test_kinematics_markland_and_smr() -> None:
    from geosafe.modules.joints.kinematics import Plane, analyze, fit_plane

    face = Plane(65, 180, "face")
    r = analyze(face, [Plane(50, 175, "J1"), Plane(70, 10, "J2"), Plane(60, 230, "J3")], 30, rmr_basic=60)
    assert r.critical == ["평면파괴(J1)", "전도파괴(J2)", "쐐기파괴(J1×J3)"]
    j1 = next(s for s in r.smr if s["joint"] == "J1")
    assert j1["SMR"] == pytest.approx(10.0, abs=0.2) and j1["class"] == "V"
    # 북쪽으로 30° 기운 평면
    pts = np.array([[0, 0, 0], [10, 0, 0], [0, 10, -5.7735], [10, 10, -5.7735], [5, 5, -2.8868]])
    p, rms = fit_plane(pts)
    assert p.dip == pytest.approx(30, abs=0.1) and p.dip_dir in (0.0, 360.0) and rms < 1e-3


def test_joint_api_with_site(client, site_id) -> None:
    from geosafe.modules.joints.synthetic import rock_face

    rgb, _ = rock_face(seed=11)
    r = client.post("/api/v1/joints/extract", json={
        "image_b64": encode_b64(rgb), "site_id": site_id, "label": "사면#1",
        "georef": {"mode": "face", "gsd_m": 0.01}, "face": {"dip": 65, "dip_dir": 180}})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["trace_count"] > 10 and len(j["sets"]) == 2
    assert j["sets"][0]["spacing_m"] is not None and j["rqd_priest_hudson"] is not None
    assert j["overlay_png_b64"] and j["backend"]["kind"] == "baseline"
    k = client.post("/api/v1/joints/kinematics", json={
        "site_id": site_id, "face": {"dip": 65, "dip_dir": 180}, "friction_deg": 30,
        "joints": [{"dip": 50, "dip_dir": 175}, {"dip": 70, "dip_dir": 10}]}).json()
    assert "평면파괴(J1)" in k["critical_modes"] and k["stereonet_svg"].startswith("<svg")
    # 운동학 결과가 절토사면 리스크 요인으로 반영
    risk = client.post(f"/api/v1/sites/{site_id}/risk", json={}).json()
    cs = next(c for c in risk["components"] if c["risk_type"] == "CUT_SLOPE_FAILURE")
    assert cs["factor_scores"]["discontinuity"] == pytest.approx(k["hazard_index"], abs=1e-3)
    assert any("절리 운동학" in d for d in cs["drivers"])
    assert client.post("/api/v1/joints/extract", json={"image_b64": "not-an-image"}).status_code == 400


def test_joint_ortho_georef_absolute_coordinates(client) -> None:
    from geosafe.modules.joints.synthetic import rock_face

    rgb, _ = rock_face(h=256, w=256, seed=3)
    x0, y0 = transform_point(126.95, 37.48, "EPSG:4326", "EPSG:5186")
    j = client.post("/api/v1/joints/extract", json={
        "image_b64": encode_b64(rgb), "return_overlay": False,
        "georef": {"mode": "ortho", "gsd_m": 0.05, "x0": x0, "y0": y0, "crs": "EPSG:5186"}}).json()
    assert j["traces_geojson"]["features"]
    for f in j["traces_geojson"]["features"]:
        for x, y in f["geometry"]["coordinates"]:
            assert x0 - 0.1 <= x <= x0 + 256 * 0.05 + 0.1 and y0 - 256 * 0.05 - 0.1 <= y <= y0 + 0.1
    assert j["position_internal"]["x"] == pytest.approx(x0 + 6.4, abs=0.01)
    assert all(s["strike_deg"] is not None for s in j["sets"])


# ── ② 산사태 취약성 ─────────────────────────────────────────────
def test_terrain_factors_on_plane() -> None:
    from geosafe.modules.landslide.terrain import derivatives

    yy, xx = np.mgrid[0:20, 0:20].astype(float)
    z = 100 - 0.5 * xx * 5.0  # 동쪽으로 내려가는 평면, 셀 5 m → 경사 26.57°
    d = derivatives(z, 5.0)
    assert d["slope"][10, 10] == pytest.approx(26.565, abs=0.01)
    assert d["aspect"][10, 10] == pytest.approx(90.0, abs=0.01)


def test_infinite_slope_fs_reference() -> None:
    from geosafe.modules.landslide.models import infinite_slope_fs

    fs, m = infinite_slope_fs(np.array([30.0]), np.array([0.0]), 0.0, c_kpa=0, phi_deg=30)
    assert fs[0] == pytest.approx(1.0, abs=1e-6) and m[0] == 0  # 건조 무점착: FS = tanφ/tanβ
    fs_wet, m_wet = infinite_slope_fs(np.array([30.0]), np.array([1e6]), 200.0, c_kpa=0, phi_deg=30)
    assert m_wet[0] == 1 and fs_wet[0] < fs[0]


def test_landslide_api_and_realtime_rain(client, site_id) -> None:
    r = client.post(f"/api/v1/sites/{site_id}/landslide", json={"cell_m": 10, "rain_mm_day": 50})
    assert r.status_code == 200, r.text
    j = r.json()
    assert 0 <= j["site_mean"] <= 1 and j["grid"]["crs"] == "EPSG:5186"
    assert abs(sum(j["class_share_buffer"].values()) - 100) < 0.5
    assert j["hotspots"] and j["hotspots"][0]["position_internal"]["crs"] == "EPSG:5186"
    png = client.get(f"/api/v1/sites/{site_id}/landslide/overlay.png")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    # 강우 경보 → 자동 재평가 (rain_mm_day 갱신)
    client.put(f"/api/v1/sites/{site_id}/rain/mock", json={"hourly_mm": 55, "cumulative_24h_mm": 220, "forecast_6h_mm": 90})
    after = client.get(f"/api/v1/sites/{site_id}/landslide").json()
    assert after["rain_mm_day"] == pytest.approx(310.0) and after["min_fs_site"] <= j["min_fs_site"]
    ev = client.get(f"/api/v1/sites/{site_id}/events").json()
    assert any(e["topic"] == "landslide.updated" for e in ev)


def test_landslide_user_dem_and_auc(client, site_id) -> None:
    site = client.get(f"/api/v1/sites/{site_id}").json()
    c = site["centroid_internal"]
    n, cell = 40, 10.0
    x0, y0 = c["x"] - n * cell / 2, c["y"] - n * cell / 2
    yy, xx = np.mgrid[0:n, 0:n]
    z = 50 + 0.8 * yy * cell * (xx > n / 2)  # 동쪽 절반만 급경사
    rows = "\n".join(" ".join(f"{v:.2f}" for v in row) for row in z)
    asc = f"ncols {n}\nnrows {n}\nxllcorner {x0}\nyllcorner {y0}\ncellsize {cell}\nNODATA_value -9999\n{rows}"
    inv = [{"x": c["x"] + 120, "y": c["y"] + 50, "crs": "EPSG:5186"}, {"x": c["x"] + 150, "y": c["y"] - 80, "crs": "EPSG:5186"}]
    j = client.post(f"/api/v1/sites/{site_id}/landslide", json={"dem_ascii": asc, "rain_mm_day": 100,
                                                                  "inventory": inv, "buffer_m": 150})
    assert j.status_code == 200, j.text
    j = j.json()
    assert j["dem_source"] == "사용자 DEM"
    assert j["validation_auc"] is not None and j["validation_auc"] > 0.7


def test_auc_metric() -> None:
    assert roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)


# ── ③ 암석 판별 ─────────────────────────────────────────────────
def test_rock_rules_on_synthetic() -> None:
    from geosafe.modules.rockid.classifier import CLASSES, rule_scores, softmax
    from geosafe.modules.rockid.features import features
    from geosafe.modules.rockid.synthetic import rock_photo

    hits = sum(max(p := softmax(rule_scores(features(rock_photo(k, seed=s)))), key=p.get) == k
               for k in CLASSES for s in range(3))
    assert hits >= 15  # 18 중


def test_yolo_output_parsing() -> None:
    from geosafe.modules.rockid.classifier import nms, parse_yolo

    nc = 6
    v8 = np.zeros((1, 4 + nc, 3), np.float32)
    v8[0, :4, 0] = [100, 100, 50, 50]
    v8[0, 4 + 4, 0] = 0.9  # granite
    v8[0, :4, 1] = [102, 101, 50, 50]
    v8[0, 4 + 4, 1] = 0.8  # 중복 박스
    v8[0, :4, 2] = [300, 300, 40, 40]
    v8[0, 4 + 1, 2] = 0.1  # 임계 미만
    xyxy, sc, cl = parse_yolo(v8, nc, 0.25)
    assert len(sc) == 2 and list(xyxy[0]) == [75, 75, 125, 125]
    assert nms(xyxy, sc) == [0] and cl[0] == 4
    v5 = np.zeros((1, 2, 5 + nc), np.float32)
    v5[0, 0, :5] = [50, 50, 20, 20, 0.9]
    v5[0, 0, 5 + 3] = 0.9
    _, s5, c5 = parse_yolo(v5, nc, 0.25)
    assert len(s5) == 1 and c5[0] == 3 and s5[0] == pytest.approx(0.81)


def test_rockid_api_feedback_loop(client, site_id, tmp_path, monkeypatch) -> None:
    from geosafe.modules.rockid.synthetic import rock_photo

    svc = client.app.state.ctx.services["rockid"]
    svc.data_dir = tmp_path / "rockid"
    site = client.get(f"/api/v1/sites/{site_id}").json()
    c = site["centroid_internal"]
    client.post(f"/api/v1/sites/{site_id}/risk", json={})  # 지질 조회(캐시) 유도
    r = client.post("/api/v1/rockid/classify", json={
        "image_b64": encode_b64(rock_photo("granite", seed=1)), "site_id": site_id,
        "position": {"x": c["x"] - 20, "y": c["y"], "crs": "EPSG:5186"}})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["top"]["class"] == "granite" and j["needs_confirmation"]
    assert len(j["candidates"]) == 3 and j["position_wgs84"]["crs"] == "EPSG:4326"
    assert j["geology_check"]["map_lithology"] == "화강암" and j["geology_check"]["agrees"]
    fb = client.post("/api/v1/rockid/feedback", json={"result_id": j["result_id"], "label": "화강암"}).json()
    assert fb["label"] == "granite" and fb["knn_samples"] == 1
    assert (tmp_path / "rockid" / "labels" / f"{j['result_id']}.txt").read_text().startswith("4 ")
    assert client.post("/api/v1/rockid/feedback", json={"result_id": j["result_id"], "label": "운석"}).status_code == 400
    # 확인 라벨이 쌓이면 kNN 이 결합된다
    for k, s in [("basalt", 1), ("basalt", 2), ("gneiss", 1), ("gneiss", 2), ("granite", 2)]:
        rid = client.post("/api/v1/rockid/classify", json={"image_b64": encode_b64(rock_photo(k, seed=s))}).json()["result_id"]
        client.post("/api/v1/rockid/feedback", json={"result_id": rid, "label": k})
    st = client.get("/api/v1/rockid/dataset").json()
    assert st["confirmed"] == 6 and st["knn_active"]
    again = client.post("/api/v1/rockid/classify", json={"image_b64": encode_b64(rock_photo("basalt", seed=4))}).json()
    assert again["top"]["class"] == "basalt" and "kNN" in again["backend"]["note"]


# ── ④ 결측 지반물성 ─────────────────────────────────────────────
def test_vs30_site_class() -> None:
    from geosafe.modules.geoprops.engine import vs30_and_class, vs_imai_tonouchi

    assert vs_imai_tonouchi(10) == pytest.approx(97.0 * 10 ** 0.314)
    prof = [(d, 200.0, "풍화토") for d in range(1, 10)] + [(d, 1000.0, "연암") for d in range(10, 31)]
    r = vs30_and_class(prof)
    assert r["bedrock_depth_m"] == pytest.approx(9.5) and r["site_class"] == "S3"  # H≤20, Vs,soil 200 < 260
    assert r["vs30"] == pytest.approx(30 / (9.5 / 200 + 20.5 / 1000), rel=1e-3)
    deep = vs30_and_class([(d, 300.0, "풍화토") for d in range(1, 31)])
    assert deep["site_class"] == "S4" and not deep["bedrock_reached"]


def test_geoprops_imputation_accuracy(client, site_id) -> None:
    """합성 시추자료: 측정 Vs 를 일부 숨기고 추정 → 공 단위 교차검증 R² 및 은닉값 오차 확인."""
    from geosafe.modules.geoprops import mock_boreholes

    site = client.app.state.ctx.service("sites").get(site_id)
    bhs = mock_boreholes(site)
    hidden = []
    for b in bhs:
        if b.boring_id == "MB-3":
            for s in b.samples:
                if s.vs_mps is not None and s.layer in ("퇴적층", "풍화토"):
                    hidden.append((s.depth_m, s.vs_mps))
                    s.vs_mps = None
    body = {"boreholes": [b.model_dump() for b in bhs]}
    j = client.post(f"/api/v1/sites/{site_id}/geoprops/impute", json=body).json()
    n_info = next(t for t in j["targets"] if t["target"] == "n_value")
    assert n_info["cv"]["r2"] > 0.5
    est = {v["depth_m"]: v for v in j["values"] if v["boring_id"] == "MB-3"}
    err = [abs(est[d]["vs_mps"] - vs) / vs for d, vs in hidden]
    assert hidden and np.mean(err) < 0.2  # 평균 상대오차 20% 미만
    assert all(est[d]["vs_source"] != "측정" for d, _ in hidden)
    assert j["governing_site_class"] in ("S2", "S3", "S4") and len(j["recommendations"]) == 2
    for rc in j["recommendations"]:
        assert rc["position_internal"]["crs"] == "EPSG:5186"


# ── Agent·통합 ──────────────────────────────────────────────────
def test_geotech_ai_agent_and_report(client, site_id) -> None:
    from geosafe.modules.joints.synthetic import rock_face
    from geosafe.modules.rockid.synthetic import rock_photo

    face, _ = rock_face(h=384, w=512, seed=5)
    params = {
        "landslide": {"cell_m": 10},
        "joint_images": [{"image_b64": encode_b64(face), "label": "사면#1", "georef": {"mode": "face", "gsd_m": 0.01},
                          "face": {"dip": 65, "dip_dir": 180}}],
        "kinematics": {"face": {"dip": 65, "dip_dir": 180}, "joints": [{"dip": 50, "dip_dir": 175, "name": "J1"}],
                       "friction_deg": 30},
        "rock_images": [{"image_b64": encode_b64(rock_photo("gneiss", seed=2))}],
    }
    r = client.post("/api/v1/agents/geotech_ai/run", json={"site_id": site_id, "params": params}).json()
    assert r["ok"], r
    assert [s["tool"] for s in r["steps"]] == ["landslide", "joints", "rockid", "geoprops", "risk"]
    assert all(s["status"] == "ok" for s in r["steps"])
    assert r["outputs"]["review_items"]
    html = client.post(f"/api/v1/sites/{site_id}/reports?format=html").text
    for kw in ("AI 현장판독", "6.1 사면", "6.2 암반 절리", "6.3 현장 사진 암석", "6.4 결측 지반물성", "<svg", "7. 데이터 출처"):
        assert kw in html
    md = client.post(f"/api/v1/sites/{site_id}/reports?format=md").text
    assert "Vs30" in md and "평사투영" in md
    m = client.get(f"/api/v1/sites/{site_id}/map").text
    assert "image_overlay" in m and "AI 현장판독" in m
    agenda = client.post("/api/v1/agents/rnd_agenda/run", json={}).json()["outputs"]["agenda_markdown"]
    assert "AI 학습 가중치 미배치" in agenda


def test_ai_modules_can_be_disabled() -> None:
    from fastapi.testclient import TestClient

    from geosafe.api.app import create_app
    from geosafe.core.config import Settings

    mods = ("sites", "coords", "kigam", "risk", "report", "joints")
    with TestClient(create_app(Settings(rain_poll_seconds=0, modules=mods))) as c:
        names = [m["name"] for m in c.get("/api/v1/modules").json()]
        assert "joints" in names and "landslide" not in names
        agents = {a["name"]: a for a in c.get("/api/v1/agents").json()}
        assert "landslide" not in agents["geotech_ai"]["available"]
