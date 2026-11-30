"""절대좌표 처리 — 좌표계 카탈로그, 변환, 검증, 면적·거리 계산.

원칙
----
* 모든 입력 좌표는 CRS 를 명시한다(없으면 거부).
* 거리·면적·버퍼 등 기하 연산은 **미터 단위 투영좌표(기본 EPSG:5186)** 에서만 수행한다.
* 지도 표출·외부 교환은 EPSG:4326(lon, lat 순서, ``always_xy=True``) 로 한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from pyproj import CRS, Transformer
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
import shapely


@dataclass(frozen=True)
class CrsInfo:
    code: str
    name: str
    unit: str
    usage: str


#: 플랫폼에서 공식 지원하는 좌표계
CRS_CATALOG: dict[str, CrsInfo] = {
    "EPSG:4326": CrsInfo("EPSG:4326", "WGS 84 (경위도)", "degree", "지도 표출·GPS·드론 위치·외부 교환"),
    "EPSG:3857": CrsInfo("EPSG:3857", "WGS 84 / Pseudo-Mercator", "metre*", "웹 타일(WMS) 요청 — 거리 계산 금지"),
    "EPSG:5179": CrsInfo("EPSG:5179", "Korea 2000 / UTM-K", "metre", "국가 단일좌표(도로명주소·행정경계)"),
    "EPSG:5185": CrsInfo("EPSG:5185", "Korea 2000 / West Belt 2010 (서부원점)", "metre", "125°E 기준 TM"),
    "EPSG:5186": CrsInfo("EPSG:5186", "Korea 2000 / Central Belt 2010 (중부원점)", "metre", "127°E 기준 TM — 내부 기본"),
    "EPSG:5187": CrsInfo("EPSG:5187", "Korea 2000 / East Belt 2010 (동부원점)", "metre", "129°E 기준 TM"),
    "EPSG:5188": CrsInfo("EPSG:5188", "Korea 2000 / East Sea Belt 2010 (동해원점)", "metre", "131°E 기준 TM (울릉·독도)"),
}

#: 대한민국 영역(여유 포함, EPSG:4326)
KOREA_BOUNDS = (124.0, 33.0, 132.0, 39.0)  # min_lon, min_lat, max_lon, max_lat


class CoordinateError(ValueError):
    pass


def normalize_crs(code: str | int) -> str:
    s = str(code).strip().upper()
    if s.isdigit():
        s = f"EPSG:{s}"
    if s.startswith("URN:OGC:DEF:CRS:EPSG::"):
        s = "EPSG:" + s.rsplit(":", 1)[-1]
    try:
        CRS.from_user_input(s)
    except Exception as e:  # pyproj.exceptions.CRSError
        raise CoordinateError(f"알 수 없는 좌표계: {code}") from e
    return s


@lru_cache(maxsize=64)
def transformer(src: str, dst: str) -> Transformer:
    return Transformer.from_crs(normalize_crs(src), normalize_crs(dst), always_xy=True)


def transform_point(x: float, y: float, src: str, dst: str) -> tuple[float, float]:
    if normalize_crs(src) == normalize_crs(dst):
        return x, y
    return transformer(src, dst).transform(x, y)


def transform_shape(geom: BaseGeometry, src: str, dst: str) -> BaseGeometry:
    if normalize_crs(src) == normalize_crs(dst):
        return geom
    t = transformer(src, dst)
    return shapely.transform(geom, lambda x, y: t.transform(x, y), interleaved=False)


def geojson_to_shape(geojson: dict[str, Any]) -> BaseGeometry:
    g = shape({"type": geojson["type"], "coordinates": geojson["coordinates"]})
    if not g.is_valid:
        g = g.buffer(0)
    if g.is_empty:
        raise CoordinateError("빈 도형입니다.")
    return g


def shape_to_geojson(geom: BaseGeometry, crs: str) -> dict[str, Any]:
    m = mapping(geom)
    return {"type": m["type"], "coordinates": _listify(m["coordinates"]), "crs": crs}


def _listify(c: Any) -> Any:
    if isinstance(c, (list, tuple)):
        if c and isinstance(c[0], (int, float)):
            return [round(float(v), 8) for v in c]
        return [_listify(v) for v in c]
    return c


def validate_korea(geom_wgs84: BaseGeometry) -> None:
    minx, miny, maxx, maxy = geom_wgs84.bounds
    bx0, by0, bx1, by1 = KOREA_BOUNDS
    if minx < bx0 or maxx > bx1 or miny < by0 or maxy > by1:
        raise CoordinateError(
            f"좌표가 대한민국 범위를 벗어납니다 (bounds={geom_wgs84.bounds}). "
            "CRS 지정 또는 x/y 순서(lon, lat)를 확인하세요."
        )


def suggest_tm_crs(lon: float) -> str:
    """경도에 맞는 Korea 2000 TM 원점(2010) 추천."""
    if lon < 126.0:
        return "EPSG:5185"
    if lon < 128.0:
        return "EPSG:5186"
    if lon < 130.0:
        return "EPSG:5187"
    return "EPSG:5188"


def is_projected_metre(code: str) -> bool:
    c = CRS.from_user_input(normalize_crs(code))
    return c.is_projected and normalize_crs(code) != "EPSG:3857"
