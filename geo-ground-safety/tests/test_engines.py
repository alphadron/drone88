import math

from geosafe.core.schemas import (
    AlertLevel,
    Construction,
    CutSlope,
    GeologySummary,
    Rainfall,
    RiskLevel,
    RiskRequest,
    SensorReading,
)
from geosafe.modules.kigam.normalize import normalize_feature_collection
from geosafe.modules.monitoring import evaluate
from geosafe.modules.risk.engine import SiteContext, score_cut_slope, score_excavation, slope_angle_deg
from geosafe.modules.weather.alerts import classify
from geosafe.modules.weather.kma import latlon_to_grid, parse_pcp, village_base


def test_slope_angle():
    assert math.isclose(slope_angle_deg("1:1"), 45.0)
    assert round(slope_angle_deg("1:0.8"), 1) == 51.3
    assert round(slope_angle_deg("1:1.5"), 1) == 33.7


def _ctx(**geo):
    return SiteContext(
        construction=Construction(excavation_depth_m=12, cut_slope=CutSlope(height_m=8, slope_ratio="1:0.8"),
                                  adjacent_structures=True, underground_utilities=True),
        geology=GeologySummary(**geo),
    )


def test_excavation_risk_increases_with_fault_proximity():
    far = score_excavation(RiskRequest(), _ctx(nearest_fault_distance_m=None))
    near = score_excavation(RiskRequest(), _ctx(nearest_fault_distance_m=60, geologic_boundary_crossing=True))
    assert near.score > far.score
    assert any("단층" in d for d in near.drivers)
    assert near.risk_level in (RiskLevel.HIGH, RiskLevel.VERY_HIGH)


def test_cut_slope_flags_structural_review():
    c = score_cut_slope(RiskRequest(), _ctx())
    assert any("옹벽" in a for a in c.recommended_actions)
    gentle = score_cut_slope(RiskRequest(cut_slope=CutSlope(height_m=3, slope_ratio="1:2.0")), _ctx())
    assert gentle.score < c.score
    assert not any("옹벽" in a for a in gentle.recommended_actions)


def test_rain_classification_matches_design_example():
    # API 연동 상세 설계 §6.1 예시 (32.5 mm/h, 24h 128 mm, 6h 45 mm) → ORANGE
    assert classify(Rainfall(hourly_mm=32.5, cumulative_24h_mm=128.0, forecast_6h_mm=45.0)) == AlertLevel.ORANGE
    assert classify(Rainfall(hourly_mm=0, cumulative_24h_mm=0, forecast_6h_mm=0)) == AlertLevel.GREEN
    assert classify(Rainfall(hourly_mm=55, cumulative_24h_mm=0, forecast_6h_mm=0)) == AlertLevel.RED


def test_kma_grid_seoul():
    assert latlon_to_grid(37.5665, 126.9780) == (60, 127)  # 서울 중구 (기상청 격자표)
    assert latlon_to_grid(35.1796, 129.0756) == (98, 76)  # 부산


def test_kma_pcp_parsing_and_base_time():
    from datetime import datetime, timezone

    assert parse_pcp("강수없음") == 0.0
    assert parse_pcp("1mm 미만") == 0.5
    assert parse_pcp("30.0~50.0mm") == 50.0
    assert parse_pcp("6.5mm") == 6.5
    # 2026-11-30 15:31 UTC = 2026-12-01 00:31 KST → 전일 23시 발표
    assert village_base(datetime(2026, 11, 30, 15, 31, tzinfo=timezone.utc)) == ("20261130", "2300")


def test_sensor_threshold_matching():
    r = SensorReading(sensor_id="S1", sensor_type="INCLINOMETER",
                      value={"inclination_deg": 1.85, "displacement_mm": 18.4},
                      threshold={"warning_mm": 15.0, "action_mm": 25.0})
    ev = evaluate(r)
    assert ev.alert_level == "WARNING" and ev.next_measurement_minutes == 30
    r.value["displacement_mm"] = 30.0
    assert evaluate(r).alert_level == "ACTION"


def test_normalize_kigam_aliases_and_crs():
    fc = {"type": "FeatureCollection", "features": [{
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[[14135200, 4518200], [14139900, 4518300],
                                                          [14139800, 4522900], [14135300, 4522800],
                                                          [14135200, 4518200]]]},
        "properties": {"ROCK_TYPE": "화강암", "AGE": "백악기", "fault_flag": True}}]}
    out = normalize_feature_collection(fc, "geology_50k", "EPSG:3857", "EPSG:5186")
    f = out[0]
    assert f.lithology == "화강암" and f.geologic_age == "백악기" and f.structure_type == "단층"
    assert f.geometry.crs == "EPSG:5186"
    x = f.geometry.coordinates[0][0][0]
    assert 100_000 < x < 400_000  # TM 좌표 범위
