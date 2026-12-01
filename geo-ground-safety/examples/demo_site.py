"""엔드투엔드 시연: 대지 등록 → 강우 주입 → 현장 AI 판독 Agent → 종합분석 Agent → 지도·보고서 저장.

실행:  python examples/demo_site.py   (결과: out/demo_map.html, out/demo_report.html, out/demo_report.md)
KIGAM·KMA 키가 없으면 mock 자료로 동작한다.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from geosafe.api.app import create_app  # noqa: E402
from geosafe.modules.coords.crs import transform_point  # noqa: E402

OUT = ROOT / "out"


def demo_boundary() -> dict:
    """서울 관악구 일대 가상 대지 (WGS84 기준점 → EPSG:5186 에서 70×69 m 사각형)."""
    x0, y0 = transform_point(126.9520, 37.4780, "EPSG:4326", "EPSG:5186")
    ring = [[x0, y0], [x0 + 70, y0 + 2], [x0 + 68, y0 + 71], [x0 - 2, y0 + 69], [x0, y0]]
    return {"type": "Polygon", "coordinates": [ring], "crs": "EPSG:5186"}


def demo_ai_params(site: dict) -> dict:
    """합성 드론 사면 사진(정답 포함)·암석 사진·사면/절리 방향으로 AI 4개 기능 입력 구성."""
    from geosafe.ml.imageio import encode_b64
    from geosafe.modules.joints.synthetic import rock_face
    from geosafe.modules.rockid.synthetic import rock_photo

    face, _ = rock_face(seed=7)
    c = site["centroid_internal"]
    (OUT / "demo_joint_photo.png").write_bytes(__import__("base64").b64decode(encode_b64(face)))
    return {
        "joint_images": [{"image_b64": encode_b64(face), "label": "북측 절토사면 드론 정면사진 #1",
                          "georef": {"mode": "face", "gsd_m": 0.01,
                                     "camera": {"x": c["x"] + 5, "y": c["y"] + 40, "crs": c["crs"]}},
                          "face": {"dip": 65, "dip_dir": 180}}],
        "kinematics": {"face": {"dip": 65, "dip_dir": 180, "name": "절토사면"},
                       "joints": [{"dip": 50, "dip_dir": 175, "name": "J1"}, {"dip": 70, "dip_dir": 10, "name": "J2"},
                                  {"dip": 60, "dip_dir": 230, "name": "J3"}],
                       "friction_deg": 30, "rmr_basic": 62},
        "rock_images": [{"image_b64": encode_b64(rock_photo("granite", seed=1)), "context": "outcrop",
                         "position": {"x": c["x"] - 20, "y": c["y"] + 10, "crs": c["crs"]}},
                        {"image_b64": encode_b64(rock_photo("gneiss", seed=2)), "context": "excavation",
                         "position": {"x": c["x"] + 30, "y": c["y"] - 15, "crs": c["crs"]}}],
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with TestClient(create_app()) as c:
        site = c.post("/api/v1/sites", json={
            "project_name": "OO 공동주택 신축공사 (시연)",
            "address": "서울특별시 관악구 (가상)",
            "boundary": demo_boundary(),
            "construction": {"excavation_depth_m": 12.0, "basement_floors": 3,
                             "cut_slope": {"height_m": 8.0, "slope_ratio": "1:0.8", "length_m": 120.0},
                             "adjacent_structures": True, "underground_utilities": True},
        }).json()
        sid = site["site_id"]
        print(f"[1] 대지 등록 {sid}  면적 {site['area_m2']} m²  중심 {site['centroid_wgs84']}")

        alert = c.put(f"/api/v1/sites/{sid}/rain/mock",
                      json={"hourly_mm": 32.5, "cumulative_24h_mm": 128.0, "forecast_6h_mm": 45.0}).json()
        print(f"[2] 강우 경보 {alert['alert_level']}")

        # [2-1] 현장 AI 판독 Agent: 드론 사면 사진 절리 추출 · 운동학 · 암석 판별 · 결측 물성 · 사면 취약성
        ai = c.post("/api/v1/agents/geotech_ai/run", json={"site_id": sid, "params": demo_ai_params(site)}).json()
        print(f"[2-1] 현장 AI 판독 Agent: {ai['summary']}")
        for s in ai["steps"]:
            print(f"     - {s['tool']}: {s['status']} {s['detail']}")
        for item in ai["outputs"].get("review_items", []):
            print(f"     ! {item}")

        res = c.post("/api/v1/agents/site_analysis/run", json={"site_id": sid}).json()
        print(f"[3] Agent: {res['summary']}")
        for s in res["steps"]:
            print(f"     - {s['tool']}: {s['status']} {s['detail']}")

        ev = c.post(f"/api/v1/sites/{sid}/monitoring", json={
            "sensor_id": "SLOPE-INCL-01", "sensor_type": "INCLINOMETER",
            "value": {"inclination_deg": 1.85, "displacement_mm": 18.4},
            "threshold": {"warning_mm": 15.0, "action_mm": 25.0}}).json()
        print(f"[4] 계측 {ev['alert_level']}: {ev['message']}")

        (OUT / "demo_map.html").write_text(c.get(f"/api/v1/sites/{sid}/map").text, encoding="utf-8")
        (OUT / "demo_report.html").write_text(c.post(f"/api/v1/sites/{sid}/reports?format=html").text, encoding="utf-8")
        (OUT / "demo_report.md").write_text(c.post(f"/api/v1/sites/{sid}/reports?format=md").text, encoding="utf-8")
        (OUT / "demo_borings.geojson").write_text(
            json.dumps(c.post(f"/api/v1/sites/{sid}/reports?format=geojson").json(), ensure_ascii=False, indent=2),
            encoding="utf-8")
        surveys = c.app.state.ctx.store.repo("joint_surveys").get(sid) or []
        if surveys and surveys[-1].overlay_png_b64:
            (OUT / "demo_joints_overlay.png").write_bytes(__import__("base64").b64decode(surveys[-1].overlay_png_b64))
        kin = c.app.state.ctx.store.repo("slope_kinematics").get(sid)
        if kin:
            (OUT / "demo_stereonet.svg").write_text(kin.stereonet_svg, encoding="utf-8")
        (OUT / "demo_landslide.png").write_bytes(c.get(f"/api/v1/sites/{sid}/landslide/overlay.png").content)
        agenda = c.post("/api/v1/agents/rnd_agenda/run", json={}).json()
        (OUT / "weekly_agenda.md").write_text(agenda["outputs"]["agenda_markdown"], encoding="utf-8")
        print(f"[5] 산출물 저장: {OUT}")


if __name__ == "__main__":
    main()
