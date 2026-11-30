"""강우 → 경보등급·현장 조치 권고.

임계값은 초기 가정값(현장·지자체 기준으로 보정 필요)이며 ``RainThresholds`` 로 분리했다.
조치 권고는 고용노동부 장마철 건설현장 안전 지침(배수로, 비닐보양, 출입통제, 작업중지)을 반영.
"""

from __future__ import annotations

from dataclasses import dataclass

from geosafe.core.schemas import AlertLevel, Construction, Rainfall, RiskLevel


@dataclass(frozen=True)
class RainThresholds:
    # (시간강우 mm, 24h 누적 mm, 6h 예보 mm)
    yellow: tuple[float, float, float] = (10.0, 60.0, 30.0)
    orange: tuple[float, float, float] = (30.0, 120.0, 60.0)
    red: tuple[float, float, float] = (50.0, 200.0, 100.0)


ACTIONS: dict[AlertLevel, list[str]] = {
    AlertLevel.GREEN: ["일상 점검 유지", "배수로·집수정 정상 작동 확인"],
    AlertLevel.YELLOW: [
        "배수로·집수정 막힘 점검",
        "굴착면·절토사면 비닐보양 상태 확인",
        "강우 예보 모니터링 강화(1시간 간격)",
    ],
    AlertLevel.ORANGE: [
        "절토사면·굴착면 하부 출입통제",
        "배수로·집수정 막힘 점검 및 양수기 가동 준비",
        "사면·굴착면 비닐보양 상태 확인",
        "흙막이·지보공 변형 확인, 계측 주기 단축",
        "위험 징후 발생 시 작업중지 및 대피",
    ],
    AlertLevel.RED: [
        "굴착·사면 인접 작업 전면 중지 및 인원 대피",
        "위험구역 출입금지 및 비상연락망 가동",
        "계측 실시간 감시(10분 이하 주기)",
        "강우 종료 후 지반·가설구조물 안전점검 완료 전 재작업 금지",
    ],
}


def classify(r: Rainfall, th: RainThresholds = RainThresholds()) -> AlertLevel:
    v = (r.hourly_mm, r.cumulative_24h_mm, r.forecast_6h_mm)
    for level, t in ((AlertLevel.RED, th.red), (AlertLevel.ORANGE, th.orange), (AlertLevel.YELLOW, th.yellow)):
        if any(a >= b for a, b in zip(v, t)):
            return level
    return AlertLevel.GREEN


_BASE = {AlertLevel.GREEN: RiskLevel.LOW, AlertLevel.YELLOW: RiskLevel.MEDIUM,
         AlertLevel.ORANGE: RiskLevel.HIGH, AlertLevel.RED: RiskLevel.VERY_HIGH}
_ORDER = list(RiskLevel)


def _shift(level: RiskLevel, n: int) -> RiskLevel:
    return _ORDER[max(0, min(len(_ORDER) - 1, _ORDER.index(level) + n))]


def site_rain_risk(level: AlertLevel, c: Construction) -> dict[str, RiskLevel]:
    """대지 조건(사면 유무, 굴착심도)에 따라 구성요소별 위험을 조정."""
    base = _BASE[level]
    out: dict[str, RiskLevel] = {"drainage": _shift(base, -1) if level != AlertLevel.RED else base}
    out["cut_slope"] = base if c.cut_slope else _shift(base, -2)
    out["excavation"] = base if c.excavation_depth_m >= 5 else _shift(base, -1)
    return out
