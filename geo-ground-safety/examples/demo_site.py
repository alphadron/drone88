"""엔드투엔드 시연: 대지 등록 → 강우 주입 → 종합분석 Agent → 지도·보고서 저장.

실행:  python examples/demo_site.py   (결과: out/demo_map.html, out/demo_report.html, out/demo_geology_report.html 등)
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


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with TestClient(create_app()) as c:
        site = c.post("/api/v1/sites", json={
            "project_name": "OO 공동주택 신축공사 (시연)",
            "address": "서울특별시 관악구 (가상)",
            "boundary": demo_boundary(),
            "construction": {"excavation_depth_m": 12.0, "basement_floors": 3,
                             "cut_slope": {"height_m": 8.0, "slope_ratio": "1:0.8", "length_m": 120.0,
                                           "aspect_deg": 135.0},
                             "adjacent_structures": True, "underground_utilities": True},
        }).json()
        sid = site["site_id"]
        print(f"[1] 대지 등록 {sid}  면적 {site['area_m2']} m²  중심 {site['centroid_wgs84']}")

        alert = c.put(f"/api/v1/sites/{sid}/rain/mock",
                      json={"hourly_mm": 32.5, "cumulative_24h_mm": 128.0, "forecast_6h_mm": 45.0}).json()
        print(f"[2] 강우 경보 {alert['alert_level']}")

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
        # 지반·지질 분석 보고서 (geo_expert) — 드론 사진측량으로 얻은 불연속면 3조를 함께 입력
        geo_req = {"discontinuities": [
            {"name": "J1", "kind": "sheeting", "dip": 35, "dip_direction": 140, "source": "드론 사진측량(시연값)"},
            {"name": "J2", "kind": "joint", "dip": 70, "dip_direction": 230, "source": "드론 사진측량(시연값)"},
            {"name": "J3", "kind": "joint", "dip": 80, "dip_direction": 320, "source": "드론 사진측량(시연값)"}]}
        geo_rep = c.post("/api/v1/agents/geology_report/run", json={"site_id": sid, "params": geo_req}).json()
        (OUT / "demo_geology_report.html").write_text(geo_rep["outputs"]["report"], encoding="utf-8")
        (OUT / "demo_geology_report.md").write_text(
            c.post(f"/api/v1/sites/{sid}/geology/report?format=md", json=geo_req).text, encoding="utf-8")
        print(f"[5] 지질 보고서 Agent: {geo_rep['summary']}")

        agenda = c.post("/api/v1/agents/rnd_agenda/run", json={}).json()
        (OUT / "weekly_agenda.md").write_text(agenda["outputs"]["agenda_markdown"], encoding="utf-8")
        print(f"[6] 산출물 저장: {OUT}")


if __name__ == "__main__":
    main()
