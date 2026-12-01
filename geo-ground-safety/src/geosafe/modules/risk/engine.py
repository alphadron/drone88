"""지반 리스크 스크리닝 엔진 (규칙 기반, 설명 가능).

각 위험요소 점수 = 100 × Σ(가중치 × 요인값[0‥1]).  요인값과 가중치를 모두 결과에 노출하여
지반기술자가 근거를 추적·보정할 수 있게 한다. 가중치는 초기 가정값이며
조사·계측 결과 축적 후 ML(예: 로지스틱/GBM) 모델로 대체할 수 있도록 ``Scorer`` 인터페이스를 분리했다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from geosafe.core.schemas import (
    AlertLevel,
    Construction,
    CutSlope,
    GeologySummary,
    RiskComponent,
    RiskLevel,
    RiskRequest,
)

from geosafe.core.geoterms import WEAK_LITHOLOGY, WEATHERED


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def slope_angle_deg(ratio: str) -> float:
    """'1:0.8' (수직:수평) → 경사각(°)."""
    v, h = (float(p) for p in ratio.replace(" ", "").split(":"))
    if v <= 0:
        raise ValueError(f"잘못된 사면 경사: {ratio}")
    return math.degrees(math.atan2(v, h)) if h > 0 else 90.0


def fault_proximity(d: float | None, near: float = 50.0, far: float = 500.0) -> float:
    if d is None:
        return 0.0
    return clamp((far - d) / (far - near))


@dataclass
class SiteContext:
    construction: Construction
    geology: GeologySummary
    weathering: list[str] = field(default_factory=list)
    rain_alert: AlertLevel | None = None
    #: AI 모듈 결과 (선택): name -> (0..1 위험값, 근거 문구). 예: kinematics, landslide, landslide_fs
    ai: dict[str, tuple[float, str]] = field(default_factory=dict)


class Scorer(Protocol):
    def __call__(self, req: RiskRequest, sc: SiteContext) -> RiskComponent: ...


def _component(risk_type: str, factors: dict[str, tuple[float, float, str]], actions: list[str]) -> RiskComponent:
    """factors: name -> (weight, value, driver_text)."""
    wsum = sum(w for w, _, _ in factors.values())
    score = 100.0 * sum(w * v for w, v, _ in factors.values()) / wsum
    drivers = [txt for w, v, txt in factors.values() if v >= 0.5 and txt]
    return RiskComponent(
        risk_type=risk_type, risk_level=RiskLevel.from_score(score), score=round(score, 1),
        drivers=drivers, recommended_actions=actions,
        factor_scores={k: round(v, 3) for k, (_, v, _) in factors.items()},
    )


def _weak_geology(sc: SiteContext) -> float:
    lith = " ".join(sc.geology.lithologies + sc.weathering)
    return clamp(0.5 * any(k in lith for k in WEAK_LITHOLOGY) + 0.5 * any(k in lith for k in WEATHERED))


def score_excavation(req: RiskRequest, sc: SiteContext) -> RiskComponent:
    depth = req.excavation_depth_m if req.excavation_depth_m is not None else sc.construction.excavation_depth_m
    gw = abs(req.groundwater.assumed_level_m)
    c = sc.construction
    g = sc.geology
    factors = {
        "depth": (0.30, clamp(depth / 15.0), f"굴착심도 {depth:g}m"),
        "groundwater": (0.20, 1.0 if gw < depth else 0.3, f"지하수위 추정 -{gw:g}m (굴착저면 상부)"),
        "geology": (0.20, clamp(0.5 * g.geologic_boundary_crossing + 0.5 * _weak_geology(sc)),
                    "지질경계 통과·풍화/연약층 가능"),
        "fault": (0.15, fault_proximity(g.nearest_fault_distance_m),
                  f"단층 인접 {g.nearest_fault_distance_m:g}m" if g.nearest_fault_distance_m is not None else ""),
        "adjacent": (0.15, 0.5 * c.adjacent_structures + 0.5 * c.underground_utilities, "인접 구조물·지하매설물"),
    }
    actions = ["굴착 전 보링·SPT·지하수위 관측", "굴착면 경사 및 흙막이 공법 검토", "굴착토 적치 이격거리 확인"]
    if factors["groundwater"][1] >= 0.5:
        actions.append("용수 유입 대비 집수정·웰포인트·차수 검토")
    if c.adjacent_structures or c.underground_utilities:
        actions.append("인접 구조물·매설물 침하·균열 계측 계획 수립")
    actions.append("변위·지하수위 계측 계획 수립")
    return _component("EXCAVATION_COLLAPSE", factors, actions)


def score_cut_slope(req: RiskRequest, sc: SiteContext) -> RiskComponent:
    cs: CutSlope | None = req.cut_slope or sc.construction.cut_slope
    if cs is None:
        return RiskComponent(risk_type="CUT_SLOPE_FAILURE", risk_level=RiskLevel.LOW, score=0.0,
                             drivers=["절토사면 없음"], recommended_actions=[])
    angle = slope_angle_deg(cs.slope_ratio)
    g = sc.geology
    gw = abs(req.groundwater.assumed_level_m)
    factors = {
        "height": (0.25, clamp(cs.height_m / 15.0), f"사면 높이 {cs.height_m:g}m"),
        "angle": (0.25, clamp((angle - 30.0) / 30.0), f"경사 {cs.slope_ratio} ({angle:.1f}°)"),
        "discontinuity": (0.20, max(fault_proximity(g.nearest_fault_distance_m), 0.6 * g.geologic_boundary_crossing),
                          "절리·단층·지질경계 추정 구간"),
        "weak_geology": (0.15, _weak_geology(sc), "풍화암·풍화토 분포"),
        "drainage": (0.15, 1.0 if gw <= cs.height_m else 0.4, "상부 유입수·지하수 영향 취약"),
    }
    if "kinematics" in sc.ai:  # 절리 운동학 해석 결과가 있으면 불연속면 요인을 실측 기반으로 대체
        v, txt = sc.ai["kinematics"]
        factors["discontinuity"] = (0.25, max(v, factors["discontinuity"][1] * 0.5), txt)
    if "landslide" in sc.ai:
        v, txt = sc.ai["landslide"]
        factors["susceptibility"] = (0.15, v, txt)
    actions = ["사면 배수로·집수정 설치 검토", "절토사면 비닐보양·식생 검토", "강우 중 출입통제 기준 설정",
               "사면 변위·지하수위 계측"]
    h_ratio = float(cs.slope_ratio.split(":")[1])
    if h_ratio < 1.5 and cs.height_m >= 1.0:
        actions.insert(0, "경사 1:1.5 보다 급하고 높이 1m 이상 → 옹벽 등 구조적 안전검토 대상")
    if factors["discontinuity"][1] >= 0.5:
        actions.append("불연속면(절리·단층) 방향성 조사 — 평면·쐐기 파괴 검토")
    return _component("CUT_SLOPE_FAILURE", factors, actions)


_RAIN_LIVE = {None: 0.0, AlertLevel.GREEN: 0.0, AlertLevel.YELLOW: 0.4, AlertLevel.ORANGE: 0.75, AlertLevel.RED: 1.0}


def score_rainfall(req: RiskRequest, sc: SiteContext) -> RiskComponent:
    rs = req.rainfall_scenario
    c = sc.construction
    factors = {
        "design_storm": (0.30, clamp(math.log10(max(rs.return_period_year, 1)) / 2.0),
                         f"{rs.return_period_year}년 빈도 {rs.duration_hour}시간 강우 시나리오"),
        "live_rain": (0.15, _RAIN_LIVE[sc.rain_alert], f"현재 강우 경보 {sc.rain_alert.value}" if sc.rain_alert else ""),
        "slope_exposure": (0.20, 1.0 if c.cut_slope else 0.2, "절토사면 노출"),
        "permeability": (0.15, _weak_geology(sc), "표층 침식·침투 취약 지층"),
        "open_excavation": (0.10, clamp(c.excavation_depth_m / 10.0), "개착 굴착면 노출"),
        "drainage_unknown": (0.10, 1.0, "배수로 용량 미확정"),
    }
    if "landslide_fs" in sc.ai:
        v, txt = sc.ai["landslide_fs"]
        factors["infiltration_fs"] = (0.15, v, txt)
    actions = ["배수로·집수정 용량 검토", "강우 강도별 작업중지 기준 설정", "강우 후 지반·가설구조물 점검"]
    return _component("RAINFALL_TRIGGERED_FAILURE", factors, actions)


SCORERS: dict[str, Scorer] = {
    "excavation": score_excavation,
    "cut_slope": score_cut_slope,
    "rainfall": score_rainfall,
}


def overall(components: list[RiskComponent]) -> float:
    scores = [c.score for c in components if c.score > 0] or [0.0]
    return round(0.6 * max(scores) + 0.4 * sum(scores) / len(scores), 1)
