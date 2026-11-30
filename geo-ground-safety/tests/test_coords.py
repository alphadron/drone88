import math

import pytest
from shapely.geometry import Polygon

from geosafe.modules.coords import crs as C


def test_seoul_cityhall_to_5186_and_back():
    lon, lat = 126.97843, 37.56668
    x, y = C.transform_point(lon, lat, "EPSG:4326", "EPSG:5186")
    # 중부원점(127°E, 38°N) 가산값 X=200,000 / Y=600,000 기준 서쪽·남쪽
    assert 197_000 < x < 199_000
    assert 551_000 < y < 553_000
    lon2, lat2 = C.transform_point(x, y, "EPSG:5186", "EPSG:4326")
    assert math.isclose(lon, lon2, abs_tol=1e-8) and math.isclose(lat, lat2, abs_tol=1e-8)


@pytest.mark.parametrize("code", ["EPSG:5179", "EPSG:5185", "EPSG:5187", "EPSG:3857"])
def test_roundtrip_all_supported(code):
    x, y = C.transform_point(128.6, 35.87, "EPSG:4326", code)
    lon, lat = C.transform_point(x, y, code, "EPSG:4326")
    assert abs(lon - 128.6) < 1e-7 and abs(lat - 35.87) < 1e-7


def test_normalize_crs_variants():
    assert C.normalize_crs(5186) == "EPSG:5186"
    assert C.normalize_crs("urn:ogc:def:crs:EPSG::4326") == "EPSG:4326"
    with pytest.raises(C.CoordinateError):
        C.normalize_crs("EPSG:999999")


def test_korea_bounds_rejects_swapped_axes():
    swapped = Polygon([(37.5, 127.0), (37.6, 127.0), (37.6, 127.1), (37.5, 127.0)])
    with pytest.raises(C.CoordinateError):
        C.validate_korea(swapped)


def test_suggest_tm_zone():
    assert C.suggest_tm_crs(125.5) == "EPSG:5185"
    assert C.suggest_tm_crs(127.0) == "EPSG:5186"
    assert C.suggest_tm_crs(129.3) == "EPSG:5187"
    assert C.suggest_tm_crs(130.9) == "EPSG:5188"


def test_3857_is_not_metric_for_analysis():
    assert not C.is_projected_metre("EPSG:3857")
    assert C.is_projected_metre("EPSG:5186")
