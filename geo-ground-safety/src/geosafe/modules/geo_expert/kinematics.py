"""암반사면 운동학적 안정 판정 (Markland test).

* 평면파괴: 불연속면 경사방향이 사면 경사방향 ±20° 이내, 마찰각 < 불연속면 경사 < 사면 경사
  (Wyllie & Mah 2004)
* 쐐기파괴: 두 불연속면 교선의 침강각이 마찰각보다 크고, 교선 방향의 사면 겉보기경사보다 작음
  (Hoek & Bray 1981)
* 전도파괴: 불연속면 경사방향이 사면 경사방향의 반대 ±10° 이내이고 (90° − 경사) ≤ 사면경사 − 마찰각
  (Goodman & Bray 1976)

각도는 모두 도(°), 방위는 진북 기준 시계방향. 입력 불연속면은 경사/경사방향(dip/dip direction) 표기다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations


def slope_ratio_to_angle(ratio: str) -> float:
    """'1:0.8'(수직:수평) → 경사각(°)."""
    v, h = (float(x) for x in ratio.split(":"))
    if h <= 0:
        return 90.0
    return math.degrees(math.atan2(v, h))


def ang_diff(a: float, b: float) -> float:
    """두 방위의 최소 각도차 (0~180)."""
    d = abs((a - b) % 360.0)
    return 360.0 - d if d > 180 else d


def _normal(dip: float, dd: float) -> tuple[float, float, float]:
    """면의 하향 법선이 아닌 상향 극 벡터 (E, N, Up)."""
    di, a = math.radians(dip), math.radians(dd)
    return (math.sin(di) * math.sin(a), math.sin(di) * math.cos(a), math.cos(di))


def intersection(dip1: float, dd1: float, dip2: float, dd2: float) -> tuple[float, float] | None:
    """두 면 교선의 (침강각 plunge, 방향 trend). 평행하면 None."""
    n1, n2 = _normal(dip1, dd1), _normal(dip2, dd2)
    lx = n1[1] * n2[2] - n1[2] * n2[1]
    ly = n1[2] * n2[0] - n1[0] * n2[2]
    lz = n1[0] * n2[1] - n1[1] * n2[0]
    norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    if norm < 1e-9:
        return None
    lx, ly, lz = lx / norm, ly / norm, lz / norm
    if lz > 0:  # 하향 벡터로 통일
        lx, ly, lz = -lx, -ly, -lz
    plunge = math.degrees(math.asin(-lz))
    trend = math.degrees(math.atan2(lx, ly)) % 360.0
    return plunge, trend


@dataclass
class KinematicFinding:
    mode: str  # PLANAR | WEDGE | TOPPLING
    sets: str
    feasible: bool
    detail: str


def markland(slope_angle: float, slope_dd: float, sets: list[tuple[str, float, float]], phi: float,
             lateral_limit: float = 20.0, topple_limit: float = 10.0) -> list[KinematicFinding]:
    """sets: [(이름, 경사, 경사방향)]. 모든 판정 결과(가능·불가)를 반환한다."""
    out: list[KinematicFinding] = []
    for name, dip, dd in sets:
        d = ang_diff(dd, slope_dd)
        ok = d <= lateral_limit and phi < dip < slope_angle
        out.append(KinematicFinding(
            "PLANAR", name, ok,
            f"{name} {dip:.0f}°/{dd:03.0f}° · 사면 {slope_angle:.0f}°/{slope_dd:03.0f}° · 방향차 {d:.0f}° (한계 {lateral_limit:.0f}°), "
            f"φ {phi:.0f}° < 경사 {dip:.0f}° < 사면경사 {slope_angle:.0f}° → {'성립' if ok else '불성립'}"))
        dt = ang_diff(dd, (slope_dd + 180.0) % 360.0)
        ok_t = dt <= topple_limit and (90.0 - dip) <= (slope_angle - phi)
        out.append(KinematicFinding(
            "TOPPLING", name, ok_t,
            f"{name} 역방향 차 {dt:.0f}° (한계 {topple_limit:.0f}°), 90−{dip:.0f}={90 - dip:.0f}° ≤ 사면경사−φ "
            f"{slope_angle - phi:.0f}° → {'성립' if ok_t else '불성립'}"))
    for (n1, dip1, dd1), (n2, dip2, dd2) in combinations(sets, 2):
        it = intersection(dip1, dd1, dip2, dd2)
        if it is None:
            continue
        plunge, trend = it
        dt = ang_diff(trend, slope_dd)
        if dt >= 90:
            app = 0.0
        else:
            app = math.degrees(math.atan(math.tan(math.radians(slope_angle)) * math.cos(math.radians(dt))))
        ok = dt < 90 and phi < plunge < app
        out.append(KinematicFinding(
            "WEDGE", f"{n1}×{n2}", ok,
            f"교선 {plunge:.0f}°→{trend:03.0f}°, 교선 방향 사면 겉보기경사 {app:.0f}°, φ {phi:.0f}° → {'성립' if ok else '불성립'}"))
    return out
