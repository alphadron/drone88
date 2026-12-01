"""결측 지반물성 추정 모듈 (geoprops) — 전수조사 C21(S파 속도 추론) 이식.

* ``POST /api/v1/sites/{site_id}/geoprops/impute`` — 시추공 자료(절대좌표) 의 결측 N값·Vs·φ 추정,
  공별 Vs30·기반암 깊이·KDS 지반분류, 불확실성 기반 **추가 시추·시험 권장 위치** 제시
* 시추자료가 없으면 대지 주변 합성(mock) 시추공으로 동작한다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from geosafe.core.events import Event
from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import XY, Provenance, Site
from geosafe.modules.coords import crs as C
from geosafe.modules.sites import get_site_or_404

from .engine import ROCK_VS, SOIL_LAYERS, Row, impute_target, phi_from_n, vs30_and_class, vs_imai_tonouchi


class Sample(BaseModel):
    depth_m: float = Field(..., ge=0)
    layer: str = Field(..., description="매립층·퇴적층·풍화토·풍화암·연암·경암")
    n_value: float | None = Field(None, ge=0, le=100, description="SPT N (50 이상은 50)")
    vs_mps: float | None = Field(None, gt=0)
    phi_deg: float | None = None
    unit_weight: float | None = None


class Borehole(BaseModel):
    boring_id: str
    x: float
    y: float
    crs: str = "EPSG:5186"
    ground_elev_m: float
    samples: list[Sample] = Field(..., min_length=1)


class ImputeRequest(BaseModel):
    boreholes: list[Borehole] = Field(default_factory=list)
    recommend_count: int = Field(2, ge=0, le=6)


class ImputedValue(BaseModel):
    boring_id: str
    depth_m: float
    elevation_m: float
    layer: str
    n_value: float | None
    n_source: str
    vs_mps: float | None
    vs_std: float | None
    vs_source: str
    phi_deg: float | None
    phi_source: str


class BoreholeSummary(BaseModel):
    boring_id: str
    position_internal: XY
    position_wgs84: XY
    vs30: float | None
    bedrock_depth_m: float | None
    bedrock_reached: bool
    vs_soil: float | None
    site_class: str | None
    measured_ratio: float


class Recommendation(BaseModel):
    position_internal: XY
    position_wgs84: XY
    reason: str
    tests: list[str]


class ImputeResult(BaseModel):
    site_id: str
    data_source: str
    targets: list[dict[str, Any]]
    values: list[ImputedValue]
    boreholes: list[BoreholeSummary]
    governing_site_class: str | None
    recommendations: list[Recommendation]
    provenance: Provenance


def mock_boreholes(site: Site) -> list[Borehole]:
    """대지 주변 5공 합성 시추자료 (일부 N·Vs 결측). 시드 고정."""
    rng = np.random.default_rng(11)
    c = site.centroid_internal
    offs = [(-30, 25), (28, 30), (0, -5), (-25, -32), (35, -28)]
    out = []
    for k, (dx, dy) in enumerate(offs):
        elev = 42.0 - 0.06 * dy + rng.normal(0, 0.3)
        wr = 11.0 + 0.05 * dx + rng.normal(0, 0.8)  # 풍화암 상단
        rk = wr + 6.0 + rng.normal(0, 1.0)  # 연암 상단
        samples = []
        for d in np.arange(1.5, 24.1, 1.5):
            layer = "매립층" if d < 2.2 else "퇴적층" if d < 5.5 else "풍화토" if d < wr else "풍화암" if d < rk else "연암"
            n = {"매립층": 6, "퇴적층": 14, "풍화토": 22 + 3.5 * (d - 5.5), "풍화암": 50, "연암": 50}[layer]
            n = float(np.clip(n + rng.normal(0, 3), 2, 50))
            vs = (vs_imai_tonouchi(n) * (1 + 0.004 * (d)) if layer in SOIL_LAYERS else ROCK_VS[layer]) * rng.normal(1, 0.06)
            samples.append(Sample(depth_m=float(d), layer=layer,
                                  n_value=None if (layer not in SOIL_LAYERS or rng.random() < 0.25) else round(n),
                                  vs_mps=round(vs, 1) if k in (0, 2, 4) else None))
        out.append(Borehole(boring_id=f"MB-{k + 1}", x=c.x + dx, y=c.y + dy, crs=c.crs, ground_elev_m=round(elev, 2),
                            samples=samples))
    return out


class GeoPropsService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx

    async def impute(self, site: Site, req: ImputeRequest) -> ImputeResult:
        bhs, src = (req.boreholes, "사용자 시추자료") if req.boreholes else (mock_boreholes(site), "합성 시추자료 (mock)")
        internal = self.ctx.settings.internal_crs
        rows: list[Row] = []
        pos: dict[str, tuple[float, float]] = {}
        for b in bhs:
            x, y = C.transform_point(b.x, b.y, b.crs, internal)
            pos[b.boring_id] = (x, y)
            for s in b.samples:
                n = None if s.n_value is None else min(float(s.n_value), 50.0)
                rows.append(Row(b.boring_id, x, y, b.ground_elev_m, s.depth_m, s.layer,
                                {"n_value": n, "vs_mps": s.vs_mps, "phi_deg": s.phi_deg}))

        for r in rows:  # 암반층 N 은 학습 대상이 아님 → 관입불능 규칙 적용
            if r.values.get("n_value") is None and r.layer not in SOIL_LAYERS:
                r.est["n_value"] = (50.0, 0.0, "암반층 N=50 (관입불능 가정)")

        def emp_n(r: Row):  # type: ignore[no-untyped-def]
            return None

        def emp_vs(r: Row):  # type: ignore[no-untyped-def]
            for k, v in ROCK_VS.items():
                if k in r.layer:
                    return v, 0.25 * v, f"{k} 대표값(가정)"
            n = r.get("n_value")
            return (vs_imai_tonouchi(n), 0.2 * vs_imai_tonouchi(n), "경험식 Imai–Tonouchi") if n is not None else None

        info_n = impute_target(rows, "n_value", False, emp_n)
        info_vs = impute_target(rows, "vs_mps", True, emp_vs)
        for r in rows:  # φ 는 사질 계열에만 경험식
            if r.values.get("phi_deg") is None and r.layer in SOIL_LAYERS and r.get("n_value") is not None:
                r.est["phi_deg"] = (phi_from_n(r.get("n_value")), 3.0, "경험식 √(12N)+15")

        def src_of(r: Row, k: str) -> str:
            return "측정" if r.values.get(k) is not None else (r.est[k][2] if k in r.est else "-")

        values = [ImputedValue(
            boring_id=r.bid, depth_m=r.depth, elevation_m=round(r.elev - r.depth, 2), layer=r.layer,
            n_value=None if r.get("n_value") is None else round(r.get("n_value"), 1), n_source=src_of(r, "n_value"),
            vs_mps=None if r.get("vs_mps") is None else round(r.get("vs_mps"), 1),
            vs_std=round(r.est["vs_mps"][1], 1) if "vs_mps" in r.est else None, vs_source=src_of(r, "vs_mps"),
            phi_deg=None if r.get("phi_deg") is None else round(r.get("phi_deg"), 1), phi_source=src_of(r, "phi_deg"),
        ) for r in rows]

        coords = self.ctx.service("coords")
        summaries = []
        for b in bhs:
            rs = [r for r in rows if r.bid == b.boring_id]
            prof = [(r.depth, r.get("vs_mps"), r.layer) for r in rs if r.get("vs_mps")]
            vc = vs30_and_class(prof)
            meas = sum(1 for r in rs for k in ("n_value", "vs_mps") if r.values.get(k) is not None) / (2 * len(rs))
            x, y = pos[b.boring_id]
            summaries.append(BoreholeSummary(boring_id=b.boring_id, position_internal=coords.xy_internal(x, y),
                                             position_wgs84=coords.xy_display(x, y), vs30=vc.get("vs30"),
                                             bedrock_depth_m=vc.get("bedrock_depth_m"),
                                             bedrock_reached=vc.get("bedrock_reached", False), vs_soil=vc.get("vs_soil"),
                                             site_class=vc.get("site_class"), measured_ratio=round(meas, 2)))
        order = ["S1", "S2", "S3", "S4", "S5"]
        classes = [s.site_class for s in summaries if s.site_class]
        gov = max(classes, key=order.index) if classes else None
        res = ImputeResult(
            site_id=site.site_id, data_source=src, targets=[info_n, info_vs], values=values, boreholes=summaries,
            governing_site_class=gov, recommendations=self._recommend(site, pos, req.recommend_count),
            provenance=Provenance(
                sources=[src], model_version="geoprops-rf-0.1",
                assumptions=["절대표고(지반고−심도)를 특성으로 사용 (C21 TVD 보정 개념)",
                             "Vs 경험식 Imai–Tonouchi(1982), φ=√(12N)+15 — 국내 지반 보정 필요",
                             "지반분류는 KDS 17 10 00 기준 자동 판정(검토 필요), 보수적으로 가장 불리한 공 적용"],
                confidence="low" if "mock" in src else "medium"),
        )
        self.ctx.store.repo("geoprops").put(site.site_id, res)
        await self.ctx.bus.publish(Event("ai.geoprops", site.site_id, {"site_class": gov,
                                                                        "imputed": sum(i["missing"] for i in res.targets)}))
        return res

    def _recommend(self, site: Site, pos: dict[str, tuple[float, float]], k: int) -> list[Recommendation]:
        """기존 공에서 가장 먼(=추정 불확실성이 큰) 대지 내 지점을 최대-최소 거리로 선정."""
        if k == 0:
            return []
        poly0 = C.geojson_to_shape(site.boundary_internal.model_dump())
        poly = poly0.buffer(-min(5.0, 0.1 * poly0.area ** 0.5)) or poly0
        x0, y0, x1, y1 = poly.bounds
        step = max(2.0, min(x1 - x0, y1 - y0) / 25)
        X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
        inside = shapely.contains_xy(poly, X, Y)
        cand = np.c_[X[inside], Y[inside]]
        pts = [np.array(p) for p in pos.values()]
        out = []
        coords = self.ctx.service("coords")
        for _ in range(k):
            if len(cand) == 0:
                break
            d = np.min([np.hypot(*(cand - p).T) for p in pts], axis=0)
            i = int(d.argmax())
            x, y = cand[i]
            out.append(Recommendation(position_internal=coords.xy_internal(x, y), position_wgs84=coords.xy_display(x, y),
                                      reason=f"최근접 시추공까지 {d[i]:.0f} m — 물성 추정 불확실성 최대 구간",
                                      tests=["SPT", "하향식 탄성파(Downhole) 또는 MASW", "지하수위 관측"]))
            pts.append(np.array([x, y]))
        return out


class GeoPropsModule(FeatureModule):
    name = "geoprops"
    title = "결측 지반물성 추정·지반분류 (C21 이식)"
    version = "0.1.0"
    depends = ("coords", "sites")

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["geoprops"] = GeoPropsService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/sites/{site_id}/geoprops", tags=["geoprops (AI)"])
        svc: GeoPropsService = ctx.services["geoprops"]

        @r.post("/impute", response_model=ImputeResult)
        async def impute(site_id: str, req: ImputeRequest | None = None) -> ImputeResult:
            try:
                return await svc.impute(get_site_or_404(ctx, site_id), req or ImputeRequest())
            except Exception as e:  # noqa: BLE001
                if isinstance(e, HTTPException):
                    raise
                raise HTTPException(400, f"추정 실패: {e}") from e

        @r.get("", response_model=ImputeResult)
        def latest(site_id: str) -> ImputeResult:
            res = ctx.store.repo("geoprops").get(site_id)
            if res is None:
                raise HTTPException(404, "추정 결과가 없습니다.")
            return res

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"impute_ground_properties": ctx.services["geoprops"].impute}


MODULE = GeoPropsModule()
