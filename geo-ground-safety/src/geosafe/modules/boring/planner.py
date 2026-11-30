"""보링(시추) 계획 초안 생성기.

알고리즘 (모든 연산은 내부 투영좌표, 단위 m)
1. 목표 공수 n = clamp(ceil(대지면적 / 격자간격²), min, max) + 리스크 지점 보정
2. 후보점 생성
   * HIGH  : 지질경계가 대지를 통과하는 구간 중점, 단층에 가장 가까운 대지 내부점, 사면 상단
   * MEDIUM: 대지 모서리(경계에서 내측 offset)
   * LOW   : 격자점(대지 내부)
3. 우선순위 → 최원점(farthest-point) 순으로 최소 이격(간격×0.5)을 만족하며 선택
4. 기존 보링이 재사용 반경 내·심도 충분하면 신규 공을 생략하고 재사용 목록에 기록
5. 심도 = 굴착심도 + max(5 m, 0.5×굴착심도), 최소 10 m, 풍화·연약층 +2 m, 단층 인접 +3 m,
   사면 상단은 1.5×사면고 이상
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from geosafe.core.geoterms import WEAK_LITHOLOGY, is_fault
from geosafe.core.schemas import BoringPlanRequest, Construction, ExistingBoring, GeologyResult
from geosafe.modules.coords import crs as C


@dataclass
class Candidate:
    pt: Point
    priority: str  # HIGH | MEDIUM | LOW
    reason: str
    purpose: tuple[str, ...]


_PRI = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def _inner(boundary: BaseGeometry, offset: float) -> BaseGeometry:
    inner = boundary.buffer(-offset)
    return inner if not inner.is_empty else boundary


def _corners(boundary: BaseGeometry, offset: float) -> list[Point]:
    inner = _inner(boundary, offset)
    polys = getattr(inner, "geoms", [inner])
    pts: list[Point] = []
    for p in polys:
        simp = p.simplify(offset, preserve_topology=True)
        pts += [Point(xy) for xy in list(simp.exterior.coords)[:-1]]
    return pts


def _grid(boundary: BaseGeometry, spacing: float) -> list[Point]:
    minx, miny, maxx, maxy = boundary.bounds
    pts = []
    y = miny + spacing / 2
    while y < maxy:
        x = minx + spacing / 2
        while x < maxx:
            p = Point(x, y)
            if boundary.contains(p):
                pts.append(p)
            x += spacing
        y += spacing
    if not pts:
        pts.append(boundary.representative_point())
    return pts


def _risk_points(boundary: BaseGeometry, geo: GeologyResult | None, c: Construction, offset: float) -> list[Candidate]:
    out: list[Candidate] = []
    if geo is None:
        return out
    inner = _inner(boundary, offset)
    # 지질경계 통과 구간
    polys = [C.geojson_to_shape(f.geometry.model_dump()) for f in geo.features
             if f.lithology and f.geometry.type in ("Polygon", "MultiPolygon")]
    for poly in polys:
        edge = poly.boundary.intersection(inner)
        if edge.is_empty or not isinstance(edge, (LineString, MultiLineString)):
            continue
        out.append(Candidate(edge.interpolate(0.5, normalized=True), "HIGH",
                             "지질경계 통과 구간 — 지층 변화 확인", ("geology", "foundation")))
        break
    # 단층 최근접 지점
    faults = [C.geojson_to_shape(f.geometry.model_dump()) for f in geo.features if is_fault(f)]
    if faults:
        nearest = min(faults, key=inner.distance)
        p = nearest_points(inner, nearest)[0]
        d = boundary.distance(nearest)
        out.append(Candidate(p, "HIGH", f"단층 인접 구간(대지경계에서 {d:.0f} m) — 파쇄대·절리 확인",
                             ("geology", "groundwater", "slope")))
    return out


def _depth(c: Construction, weak: bool, fault: bool, slope_crest: bool) -> float:
    exc = c.excavation_depth_m
    d = max(10.0, exc + max(5.0, 0.5 * exc))
    if weak:
        d += 2.0  # 풍화·연약층: 기반암 확인 여유
    if fault:
        d += 3.0  # 단층 파쇄대 관통 확인
    if slope_crest and c.cut_slope:
        d = max(d, 1.5 * c.cut_slope.height_m)
    return float(math.ceil(d))


def plan_borings(
    boundary: Polygon, construction: Construction, geo: GeologyResult | None, req: BoringPlanRequest,
    existing_internal: list[tuple[ExistingBoring, Point]] | None = None,
) -> tuple[list[tuple[Candidate, float, list[str]]], list[str]]:
    """선택된 (후보, 심도, 시험항목) 목록과 재사용된 기존 보링 ID 를 반환."""
    spacing = req.grid_spacing_m
    offset = min(5.0, math.sqrt(boundary.area) * 0.05)
    risk = _risk_points(boundary, geo, construction, offset)
    n = math.ceil(boundary.area / spacing**2)
    n = max(req.min_boring_count, min(req.max_boring_count, n + max(0, len(risk) - 1)))

    cands = risk + [
        Candidate(p, "MEDIUM", "대지 모서리 — 지층 분포 범위 확인", ("geology", "foundation")) for p in _corners(boundary, offset)
    ] + [Candidate(p, "LOW", "격자 배치 — 대지 전반 지층 확인", ("geology", "foundation")) for p in _grid(boundary, spacing)]
    if construction.cut_slope:
        # 사면 상단: 사면 방향 정보가 없으면 대지 최북단(상부) 경계 내측으로 가정
        top = max(_corners(boundary, offset), key=lambda p: p.y)
        cands.insert(len(risk), Candidate(top, "HIGH", "절토사면 상단 — 사면 안정·지하수 확인", ("slope", "groundwater")))

    min_sep = spacing * 0.5
    chosen: list[Candidate] = []
    for pri in ("HIGH", "MEDIUM", "LOW"):
        pool = [c for c in cands if c.priority == pri]
        while pool and len(chosen) < n:
            # 최원점 선택
            best = max(pool, key=lambda c: min((c.pt.distance(s.pt) for s in chosen), default=math.inf))
            pool.remove(best)
            if all(best.pt.distance(s.pt) >= min_sep for s in chosen):
                chosen.append(best)

    lith = " ".join(geo.summary.lithologies if geo else [])
    weak = any(k in lith for k in WEAK_LITHOLOGY) or any(
        (f.weathering_grade or "").startswith("풍화") for f in (geo.features if geo else []))
    reused: list[str] = []
    out: list[tuple[Candidate, float, list[str]]] = []
    for cnd in chosen:
        is_fault_pt = "단층" in cnd.reason
        depth = _depth(construction, weak, is_fault_pt, "사면" in cnd.reason)
        hit = next((eb for eb, ept in (existing_internal or [])
                    if ept.distance(cnd.pt) <= req.reuse_radius_m and eb.depth_m >= depth), None)
        if hit:
            reused.append(hit.boring_id)
            continue
        tests = ["SPT"]
        if cnd.priority == "HIGH" or "groundwater" in req.plan_purpose:
            tests.append("groundwater_level")
        if weak:
            tests.append("undisturbed_sampling")
        if is_fault_pt or "slope" in cnd.purpose:
            tests.append("core_logging_RQD")
        out.append((cnd, depth, tests))
    return out, reused
