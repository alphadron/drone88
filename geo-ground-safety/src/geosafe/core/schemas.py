"""플랫폼 공통 데이터 스키마.

외부 API(KIGAM·기상청·계측)의 용어·좌표체계·속성명은 바뀔 수 있으므로 내부에서는
아래 정규화 스키마만 사용한다. 모든 좌표는 ``crs`` 를 명시한 절대좌표로 다룬다.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── 좌표 ──────────────────────────────────────────────────────────
class GeoJSONGeometry(BaseModel):
    """GeoJSON geometry + 명시적 CRS (RFC 7946 은 4326 고정이지만 내부에서는 투영좌표도 허용)."""

    type: Literal["Point", "LineString", "Polygon", "MultiPolygon", "MultiLineString"]
    coordinates: Any
    crs: str = Field("EPSG:4326", description="예: EPSG:4326, EPSG:5186, EPSG:3857")


class XY(BaseModel):
    x: float
    y: float
    crs: str


# ── 위험 등급 ─────────────────────────────────────────────────────
class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    VERY_HIGH = "VERY_HIGH"

    @classmethod
    def from_score(cls, score: float) -> "RiskLevel":
        if score >= 85:
            return cls.VERY_HIGH
        if score >= 65:
            return cls.HIGH
        if score >= 40:
            return cls.MEDIUM
        return cls.LOW


class AlertLevel(str, Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    ORANGE = "ORANGE"
    RED = "RED"


# ── 출처·신뢰도 (운영 원칙: 모든 자동 분석 결과에 표시) ─────────────
class Provenance(BaseModel):
    sources: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=utcnow)
    model_version: str = "rules-0.1"
    assumptions: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    review_required: bool = True
    disclaimer: str = (
        "자동 분석 결과는 참고용 초안입니다. 최종 보링 위치·심도·시험항목·안전대책은 "
        "지반기술자와 안전관리자의 검토·승인을 거쳐야 합니다."
    )


# ── 대지 ──────────────────────────────────────────────────────────
class CutSlope(BaseModel):
    height_m: float
    slope_ratio: str = Field(..., description="수직:수평, 예 '1:0.8'")
    length_m: float | None = None
    aspect_deg: float | None = Field(None, description="사면 방향(방위각)")


class Construction(BaseModel):
    excavation_depth_m: float = 0.0
    basement_floors: int = 0
    structure_type: str = "building"
    cut_slope: CutSlope | None = None
    adjacent_structures: bool = False
    underground_utilities: bool = False


class SiteCreate(BaseModel):
    project_name: str
    address: str | None = None
    boundary: GeoJSONGeometry
    construction: Construction = Field(default_factory=Construction)


class Site(BaseModel):
    site_id: str
    project_name: str
    address: str | None = None
    boundary_internal: GeoJSONGeometry  # internal_crs (m)
    boundary_wgs84: GeoJSONGeometry  # EPSG:4326
    centroid_internal: XY
    centroid_wgs84: XY
    area_m2: float
    construction: Construction
    status: str = "REGISTERED"
    created_at: datetime = Field(default_factory=utcnow)


# ── 지질 (API 연동 상세 설계 §3.4 정규화 스키마) ────────────────────
class GeologyFeature(BaseModel):
    site_id: str | None = None
    source_system: str = "KIGAM"
    dataset_id: str
    geometry: GeoJSONGeometry
    lithology: str | None = None
    geologic_age: str | None = None
    structure_type: str | None = Field(None, description="단층, 절리, 습곡 등")
    weathering_grade: str | None = None
    groundwater_hint: str | None = None
    risk_score: float | None = Field(None, ge=0, le=100)
    confidence: Literal["high", "medium", "low"] = "medium"
    retrieved_at: datetime = Field(default_factory=utcnow)
    license_note: str = "출처: 한국지질자원연구원 지오빅데이터 오픈플랫폼"
    raw: dict[str, Any] = Field(default_factory=dict, exclude=True)


class GeologySummary(BaseModel):
    dominant_lithology: str | None = None
    lithologies: list[str] = Field(default_factory=list)
    fault_within_buffer: bool = False
    nearest_fault_distance_m: float | None = None
    geologic_boundary_crossing: bool = False
    feature_count: int = 0


class GeologyResult(BaseModel):
    site_id: str
    buffer_m: float
    datasets: list[str]
    features: list[GeologyFeature]
    summary: GeologySummary
    stale: bool = Field(False, description="외부 API 장애로 캐시값을 제공한 경우 True")
    mock: bool = False
    retrieved_at: datetime = Field(default_factory=utcnow)


# ── 리스크 ────────────────────────────────────────────────────────
class RainfallScenario(BaseModel):
    return_period_year: int = 50
    duration_hour: int = 24
    design_rain_mm: float | None = None
    forecast_mode: bool = True


class Groundwater(BaseModel):
    assumed_level_m: float = Field(-3.0, description="지표 기준, 음수=지표 아래")
    observation_required: bool = True


class RiskRequest(BaseModel):
    analysis_type: list[Literal["excavation", "cut_slope", "rainfall"]] = Field(
        default_factory=lambda: ["excavation", "cut_slope", "rainfall"]
    )
    excavation_depth_m: float | None = None
    cut_slope: CutSlope | None = None
    rainfall_scenario: RainfallScenario = Field(default_factory=RainfallScenario)
    groundwater: Groundwater = Field(default_factory=Groundwater)


class RiskComponent(BaseModel):
    risk_type: str
    risk_level: RiskLevel
    score: float
    drivers: list[str]
    recommended_actions: list[str]
    factor_scores: dict[str, float] = Field(default_factory=dict)


class RiskResult(BaseModel):
    site_id: str
    overall_risk: RiskLevel
    risk_score: float
    components: list[RiskComponent]
    provenance: Provenance


# ── 보링 계획 ─────────────────────────────────────────────────────
class ExistingBoring(BaseModel):
    boring_id: str
    x: float
    y: float
    crs: str = "EPSG:5186"
    depth_m: float


class BoringPlanRequest(BaseModel):
    plan_purpose: list[str] = Field(default_factory=lambda: ["geology", "groundwater", "foundation"])
    grid_spacing_m: float = Field(30.0, gt=5)
    existing_borings: list[ExistingBoring] = Field(default_factory=list)
    reuse_radius_m: float = 15.0
    min_boring_count: int = 3
    max_boring_count: int = 12


class PlannedBoring(BaseModel):
    boring_id: str
    position_internal: XY
    position_wgs84: XY
    planned_depth_m: float
    priority: Literal["HIGH", "MEDIUM", "LOW"]
    purpose: list[str]
    tests: list[str]
    reason: str


class BoringPlan(BaseModel):
    plan_id: str
    site_id: str
    status: str = "DRAFT"
    recommended_boring_count: int
    borings: list[PlannedBoring]
    reused_existing: list[str] = Field(default_factory=list)
    provenance: Provenance


# ── 실시간 (강우·계측) ─────────────────────────────────────────────
class Rainfall(BaseModel):
    hourly_mm: float
    cumulative_24h_mm: float
    forecast_6h_mm: float
    observed_at: datetime = Field(default_factory=utcnow)
    source: str = "KMA"
    mock: bool = False


class RainAlert(BaseModel):
    site_id: str
    alert_level: AlertLevel
    rainfall: Rainfall
    risk: dict[str, RiskLevel]
    recommended_actions: list[str]
    issued_at: datetime = Field(default_factory=utcnow)


class SensorReading(BaseModel):
    sensor_id: str
    sensor_type: Literal["INCLINOMETER", "PIEZOMETER", "SETTLEMENT", "RAIN_GAUGE", "STRAIN", "TILT"]
    measured_at: datetime = Field(default_factory=utcnow)
    position: XY | None = None
    value: dict[str, float]
    threshold: dict[str, float] = Field(default_factory=dict, description="warning_*, action_* 키")


class SensorEvaluation(BaseModel):
    status: Literal["NORMAL", "ALERT"]
    alert_level: Literal["NORMAL", "WARNING", "ACTION"]
    message: str
    exceeded: dict[str, float] = Field(default_factory=dict)
    actions: list[str] = Field(default_factory=list)
    next_measurement_minutes: int = 60
