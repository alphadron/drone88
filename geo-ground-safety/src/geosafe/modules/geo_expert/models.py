"""지질 해석(geo_expert) 모듈 전용 스키마. 다른 모듈은 이 결과를 dict 로만 소비한다."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from geosafe.core.schemas import Provenance, utcnow

Priority = Literal["필수", "권장", "선택"]
Grade = Literal["LOW", "MEDIUM", "HIGH", "VERY_HIGH"]


class DiscontinuitySet(BaseModel):
    """불연속면 군. 경사/경사방향 표기 (예: 55/120). 드론 사진측량·AI 절리추출·현장조사 결과를 넣는다."""

    name: str = "J1"
    kind: Literal["joint", "foliation", "bedding", "fault", "sheeting"] = "joint"
    dip: float = Field(..., ge=0, le=90)
    dip_direction: float = Field(..., ge=0, lt=360)
    source: str = "입력값"


class InterpretRequest(BaseModel):
    buffer_m: float = Field(300.0, ge=50, le=5000)
    discontinuities: list[DiscontinuitySet] = Field(default_factory=list)
    groundwater_depth_m: float | None = Field(None, ge=0, description="실측 지하수위(지표 하, m). 없으면 암종 기반 추정")
    refresh_geology: bool = False


class LithoUnit(BaseModel):
    name_raw: str
    kb_key: str
    name_ko: str
    group: str
    age_raw: str | None = None
    geo_unit: str | None = None
    site_area_ratio: float = 0.0
    buffer_area_ratio: float = 0.0
    weathering_hint: str | None = None


class RegionalSetting(BaseModel):
    units: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    seismic_review_zone: bool = False


class KinematicResult(BaseModel):
    mode: Literal["PLANAR", "WEDGE", "TOPPLING"]
    sets: str
    feasible: bool
    detail: str


class StructureAssessment(BaseModel):
    nearest_fault_m: float | None = None
    fault_zone_class: str = "단층 자료 없음"
    boundary_crossing: bool = False
    discontinuities: list[DiscontinuitySet] = Field(default_factory=list)
    slope_angle_deg: float | None = None
    slope_dip_direction: float | None = None
    friction_angle_deg: float | None = None
    kinematics: list[KinematicResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ProfileLayer(BaseModel):
    name: str
    top_m: float
    bottom_m: float | None  # None = 시추 종료 심도 이하로 연속
    thickness_range: str
    description: str
    color: str = "#cccccc"


class GroundwaterAssessment(BaseModel):
    depth_range_m: tuple[float, float]
    measured: bool = False
    aquifer: str
    permeability: str
    excavation_below_gwl: bool = False
    notes: list[str] = Field(default_factory=list)


class ParamRow(BaseModel):
    layer: str
    classification: str
    spt_n: str
    unit_weight: str
    phi_deg: str
    cohesion_kpa: str
    ucs_mpa: str
    rmr: str


class Excavatability(BaseModel):
    target_depth_m: float
    soil_pct: float
    rippable_pct: float
    blasting_pct: float
    note: str


class HazardItem(BaseModel):
    code: str
    title: str
    likelihood: int = Field(..., ge=1, le=5)
    consequence: int = Field(..., ge=1, le=5)
    score: int
    grade: Grade
    mechanism: str
    evidence: list[str] = Field(default_factory=list)
    mitigation: str


class InvestigationItem(BaseModel):
    category: str
    method: str
    detail: str
    trigger: str
    priority: Priority


class GeoInterpretation(BaseModel):
    site_id: str
    project_name: str
    kb_version: str
    map_scale: str | None = None
    mock: bool = False
    stale: bool = False
    lithology_units: list[LithoUnit] = Field(default_factory=list)
    dominant: LithoUnit | None = None
    regional: RegionalSetting = Field(default_factory=RegionalSetting)
    structure: StructureAssessment = Field(default_factory=StructureAssessment)
    profile: list[ProfileLayer] = Field(default_factory=list)
    profile_basis: str = ""
    groundwater: GroundwaterAssessment | None = None
    parameters: list[ParamRow] = Field(default_factory=list)
    excavatability: Excavatability | None = None
    hazards: list[HazardItem] = Field(default_factory=list)
    investigations: list[InvestigationItem] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    executive_summary: str = ""
    narrative_by: str = "template"
    data_gaps: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    provenance: Provenance = Field(default_factory=Provenance)
    generated_at: datetime = Field(default_factory=utcnow)
