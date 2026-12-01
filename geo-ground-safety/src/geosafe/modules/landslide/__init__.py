"""산사태·절토사면 취약성 매핑 모듈 (landslide).

전수조사 G12(Modified U-Net 회귀 산사태 취약성) 를 이식. 입력 스택(지질도 암종 + 단층/선구조 거리 +
DEM 파생인자 경사·경사향·곡률·TWI·SPI·TPI + 식생지수)을 **EPSG:5186 절대좌표 격자**로 표준화한다.

모델 계층
1. ``models/landslide_unet.onnx`` 가 있으면 U-Net 추론 (learned)
2. 없으면 퍼지 가중지수(AHP 가정값) baseline
3. 항상 무한사면 안전율(FS) × 강우 포화도 물리층을 함께 계산 → **실시간 강우 경보 수신 시 자동 재평가**

DEM 은 ESRI ASCII Grid(드론 DSM·국토지리정보원 수치표고 변환본) 로 받으며, 없으면 합성(mock) DEM 으로 동작한다.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import shapely
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from geosafe.core.events import Event
from geosafe.core.geoterms import is_fault
from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import XY, GeologyResult, Provenance, Site
from geosafe.ml.imageio import png_bytes
from geosafe.ml.metrics import roc_auc
from geosafe.ml.raster import SUSCEPTIBILITY_STOPS, Grid, colorize, read_esri_ascii
from geosafe.modules.coords import crs as C
from geosafe.modules.sites import get_site_or_404

from .models import LITHO_SUSCEPT, UNetOnnx, WeightedIndex, fs_hazard, infinite_slope_fs
from .terrain import synthetic_dem, terrain_factors

log = logging.getLogger("geosafe.landslide")

CLASSES = [(0.2, "매우 낮음"), (0.4, "낮음"), (0.6, "보통"), (0.8, "높음"), (1.01, "매우 높음")]


class SoilParams(BaseModel):
    cohesion_kpa: float = Field(5.0, ge=0)
    friction_deg: float = Field(32.0, gt=0, lt=60)
    unit_weight: float = Field(19.0, gt=10, lt=25)
    soil_depth_m: float = Field(2.0, gt=0.2, le=10)
    transmissivity_m2_day: float = Field(15.0, gt=0)


class LandslideRequest(BaseModel):
    buffer_m: float = Field(250.0, ge=50, le=2000)
    cell_m: float = Field(5.0, ge=1, le=30)
    dem_ascii: str | None = Field(None, description="ESRI ASCII Grid 문자열 (dem_crs 좌표)")
    dem_crs: str = "EPSG:5186"
    ndvi_ascii: str | None = None
    rain_mm_day: float | None = Field(None, ge=0, description="없으면 실시간 강우(24h 누적+6h 예보) 또는 설계값 150 mm")
    soil: SoilParams = Field(default_factory=SoilParams)
    weights: dict[str, float] | None = None
    inventory: list[XY] = Field(default_factory=list, description="산사태 이력 지점 (AUC 검증용)")


class Hotspot(BaseModel):
    rank: int
    position_internal: XY
    position_wgs84: XY
    susceptibility: float
    factor_of_safety: float
    slope_deg: float
    in_site: bool


class LandslideResult(BaseModel):
    site_id: str
    backend: dict[str, Any]
    dem_source: str
    grid: dict[str, Any]
    rain_mm_day: float
    rain_source: str
    site_mean: float
    site_max: float
    buffer_mean: float
    class_share_site: dict[str, float]
    class_share_buffer: dict[str, float]
    min_fs_site: float
    share_fs_below_1_2_site: float
    factor_means_site: dict[str, float]
    hotspots: list[Hotspot]
    validation_auc: float | None = None
    hazard_index: float = Field(..., description="0–1, 리스크 엔진 절토사면·강우 요인으로 사용")
    provenance: Provenance


def _classify(v: np.ndarray) -> dict[str, float]:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {}
    out, lo = {}, -1.0
    for hi, name in CLASSES:
        out[name] = round(float(((v >= lo) & (v < hi)).mean() * 100), 1)
        lo = hi
    return out


class LandslideService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx
        self.unet = UNetOnnx.load()
        self._last_req: dict[str, LandslideRequest] = {}

    async def _rain(self, site: Site, req: LandslideRequest) -> tuple[float, str]:
        if req.rain_mm_day is not None:
            return req.rain_mm_day, "사용자 입력"
        if self.ctx.has("rain"):
            r = (await self.ctx.service("rain").evaluate(site, publish=False)).rainfall
            live = r.cumulative_24h_mm + r.forecast_6h_mm
            if live > 0:
                return live, f"{r.source} 실시간(24h 누적+6h 예보)"
        return 150.0, "설계 강우 150 mm/일 (가정)"

    async def _geology(self, site: Site) -> GeologyResult | None:
        geo = self.ctx.store.repo("geology").get(site.site_id)
        if geo is None and self.ctx.has("geology"):
            geo = await self.ctx.service("geology").for_site(site)
            self.ctx.store.repo("geology").put(site.site_id, geo)
        return geo

    def _dem(self, site: Site, req: LandslideRequest) -> tuple[Grid, str]:
        internal = self.ctx.settings.internal_crs
        if req.dem_ascii:
            g = read_esri_ascii(req.dem_ascii, req.dem_crs)
            if C.normalize_crs(g.crs) != C.normalize_crs(internal):
                raise HTTPException(400, f"DEM 은 내부좌표계({internal})로 입력하세요 (재투영은 QGIS 등에서 선처리).")
            return g, "사용자 DEM"
        b = C.geojson_to_shape(site.boundary_internal.model_dump()).buffer(req.buffer_m).bounds
        n = int(np.ceil(max(b[2] - b[0], b[3] - b[1]) / req.cell_m))
        x0 = (b[0] + b[2]) / 2 - n * req.cell_m / 2
        y0 = (b[1] + b[3]) / 2 + n * req.cell_m / 2
        return Grid(synthetic_dem(x0, y0, n, req.cell_m), x0, y0, req.cell_m, internal), "합성 DEM (mock)"

    def _lithology(self, X: np.ndarray, Y: np.ndarray, geo: GeologyResult | None) -> tuple[np.ndarray, np.ndarray]:
        lith = np.full(X.shape, 0.5)
        fdist = np.full(X.shape, 1000.0)
        if geo is None:
            return lith, fdist
        for f in geo.features:
            shp = C.geojson_to_shape(f.geometry.model_dump())
            if is_fault(f):
                fdist = np.minimum(fdist, shapely.distance(shp, shapely.points(X, Y)))
            elif f.lithology and shp.geom_type in ("Polygon", "MultiPolygon"):
                v = LITHO_SUSCEPT.get(f.lithology, 0.5)
                w = f.weathering_grade or ""
                if "풍화토" in w or "완전풍화" in w:
                    v = min(1.0, v + 0.15)
                lith = np.where(shapely.contains_xy(shp, X, Y), v, lith)
        return lith, fdist

    async def analyze(self, site: Site, req: LandslideRequest | None = None) -> LandslideResult:
        req = req or self._last_req.get(site.site_id) or LandslideRequest()
        self._last_req[site.site_id] = req
        dem, dem_src = self._dem(site, req)
        X, Y = dem.centers()
        f = terrain_factors(dem.data, dem.cell)
        geo = await self._geology(site)
        f["lithology"], f["fault_dist"] = self._lithology(X, Y, geo)
        if req.ndvi_ascii:
            f["ndvi"] = read_esri_ascii(req.ndvi_ascii, req.dem_crs).data
        rain, rain_src = await self._rain(site, req)
        sp = req.soil
        fs, wet = infinite_slope_fs(f["slope"], f["sca"], rain, sp.cohesion_kpa, sp.friction_deg, sp.unit_weight,
                                    sp.soil_depth_m, sp.transmissivity_m2_day)
        wi = WeightedIndex(weights={**WeightedIndex().weights, **(req.weights or {})})
        idx, memb = wi.predict(f)
        if self.unet is not None:
            base, info = self.unet.predict(f), self.unet.info
        else:
            base, info = idx, wi.info
        sus = np.clip(0.65 * base + 0.35 * fs_hazard(fs), 0, 1)

        poly = C.geojson_to_shape(site.boundary_internal.model_dump())
        in_site = shapely.contains_xy(poly, X, Y)
        in_buf = shapely.contains_xy(poly.buffer(req.buffer_m), X, Y)
        if not in_site.any():  # 대지가 셀보다 작을 때
            r, c = dem.rc(site.centroid_internal.x, site.centroid_internal.y)
            in_site[np.clip(r, 0, dem.shape[0] - 1), np.clip(c, 0, dem.shape[1] - 1)] = True

        hotspots = self._hotspots(sus, fs, f["slope"], X, Y, in_buf, in_site, min_sep=max(30.0, 4 * dem.cell))
        auc = None
        if req.inventory:
            pos = np.zeros(X.shape, bool)
            for p in req.inventory:
                x, y = C.transform_point(p.x, p.y, p.crs, dem.crs)
                r, c = dem.rc(x, y)
                if 0 <= r < dem.shape[0] and 0 <= c < dem.shape[1]:
                    pos[r, c] = True
            auc = roc_auc(sus[in_buf], pos[in_buf])
            auc = None if np.isnan(auc) else round(auc, 3)

        self.ctx.store.repo("landslide_grids").put(site.site_id, {"susceptibility": dem.like(sus), "fs": dem.like(fs),
                                                                  "dem": dem, "wetness": dem.like(wet)})
        smean = float(sus[in_site].mean())
        res = LandslideResult(
            site_id=site.site_id, backend=info.as_dict(), dem_source=dem_src,
            grid={"crs": dem.crs, "x0": dem.x0, "y0": dem.y0, "cell_m": dem.cell, "shape": list(dem.shape),
                  "bounds_wgs84": dem.bounds_wgs84()},
            rain_mm_day=round(rain, 1), rain_source=rain_src,
            site_mean=round(smean, 3), site_max=round(float(sus[in_site].max()), 3),
            buffer_mean=round(float(sus[in_buf].mean()), 3),
            class_share_site=_classify(sus[in_site]), class_share_buffer=_classify(sus[in_buf]),
            min_fs_site=round(float(fs[in_site].min()), 2),
            share_fs_below_1_2_site=round(float((fs[in_site] < 1.2).mean() * 100), 1),
            factor_means_site={k: round(float(v[in_site].mean()), 3) for k, v in memb.items()},
            hotspots=hotspots, validation_auc=auc,
            hazard_index=round(float(np.clip(0.5 * smean + 0.5 * float(np.percentile(sus[in_site], 90)), 0, 1)), 3),
            provenance=Provenance(
                sources=[dem_src] + ([f"{'KIGAM-MOCK' if geo.mock else 'KIGAM'} 지질도·단층"] if geo else []) + [rain_src],
                model_version=info.model_version,
                assumptions=[f"격자 {dem.cell:g} m ({dem.crs})", f"토층 c'={sp.cohesion_kpa:g} kPa, φ'={sp.friction_deg:g}°, "
                             f"γ={sp.unit_weight:g} kN/m³, 두께 {sp.soil_depth_m:g} m, T={sp.transmissivity_m2_day:g} m²/일",
                             "최종 취약성 = 0.65 × (U-Net 또는 가중지수) + 0.35 × FS 위험도"]
                + (["합성 DEM — 드론 DSM 또는 수치표고모델 입력 필요"] if "mock" in dem_src else []),
                confidence="low" if ("mock" in dem_src or info.kind == "baseline") else "medium"),
        )
        self.ctx.store.repo("landslide").put(site.site_id, res)
        await self.ctx.bus.publish(Event("landslide.updated", site.site_id,
                                         {"site_mean": res.site_mean, "min_fs": res.min_fs_site, "rain_mm_day": res.rain_mm_day}))
        return res

    def _hotspots(self, sus, fs, slope, X, Y, in_buf, in_site, min_sep: float, n: int = 6) -> list[Hotspot]:  # type: ignore[no-untyped-def]
        cand = np.argsort(-np.where(in_buf, sus, -1), axis=None)
        picked: list[tuple[float, float]] = []
        out: list[Hotspot] = []
        coords = self.ctx.service("coords")
        for i in cand[:5000]:
            r, c = np.unravel_index(i, sus.shape)
            if not in_buf[r, c] or sus[r, c] < 0.5:
                break
            x, y = float(X[r, c]), float(Y[r, c])
            if any((x - px) ** 2 + (y - py) ** 2 < min_sep ** 2 for px, py in picked):
                continue
            picked.append((x, y))
            out.append(Hotspot(rank=len(out) + 1, position_internal=coords.xy_internal(x, y),
                               position_wgs84=coords.xy_display(x, y), susceptibility=round(float(sus[r, c]), 3),
                               factor_of_safety=round(float(fs[r, c]), 2), slope_deg=round(float(slope[r, c]), 1),
                               in_site=bool(in_site[r, c])))
            if len(out) >= n:
                break
        return out

    def overlay_png(self, site_id: str, layer: str = "susceptibility") -> tuple[bytes, list[list[float]]]:
        grids = self.ctx.store.repo("landslide_grids").get(site_id)
        if not grids:
            raise LookupError(site_id)
        g: Grid = grids[layer]
        vals = g.data if layer != "fs" else fs_hazard(g.data)
        return png_bytes(colorize(vals, SUSCEPTIBILITY_STOPS, alpha=150)), g.bounds_wgs84()

    async def on_rain(self, ev: Event) -> None:
        """실시간 강우 경보 → 해당 대지 취약성·안전율 재평가."""
        if ev.site_id and ev.site_id in self._last_req and self.ctx.has("sites"):
            site = self.ctx.service("sites").get(ev.site_id)
            r = ev.payload.get("rainfall", {})
            live = float(r.get("cumulative_24h_mm", 0)) + float(r.get("forecast_6h_mm", 0))
            req = self._last_req[ev.site_id].model_copy(update={"rain_mm_day": live})
            res = await self.analyze(site, req)
            self._last_req[ev.site_id] = req.model_copy(update={"rain_mm_day": None})
            log.info("rain.alert → landslide 재평가 %s: FSmin %.2f", ev.site_id, res.min_fs_site)


class LandslideModule(FeatureModule):
    name = "landslide"
    title = "산사태·절토사면 취약성 매핑 (G12 U-Net 이식)"
    version = "0.1.0"
    depends = ("coords", "sites")

    def setup(self, ctx: PlatformContext) -> None:
        svc = LandslideService(ctx)
        ctx.services["landslide"] = svc
        ctx.bus.subscribe("rain.alert", svc.on_rain)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/sites/{site_id}/landslide", tags=["landslide (AI)"])
        svc: LandslideService = ctx.services["landslide"]

        @r.post("", response_model=LandslideResult)
        async def analyze(site_id: str, req: LandslideRequest | None = None) -> LandslideResult:
            try:
                return await svc.analyze(get_site_or_404(ctx, site_id), req)
            except (ValueError, KeyError) as e:
                raise HTTPException(400, f"입력 오류: {e}") from e

        @r.get("", response_model=LandslideResult)
        def latest(site_id: str) -> LandslideResult:
            res = ctx.store.repo("landslide").get(site_id)
            if res is None:
                raise HTTPException(404, "취약성 분석 결과가 없습니다. 먼저 POST 로 분석하세요.")
            return res

        @r.get("/overlay.png")
        def overlay(site_id: str, layer: str = "susceptibility") -> Response:
            if layer not in ("susceptibility", "fs"):
                raise HTTPException(400, "layer 는 susceptibility | fs")
            try:
                png, bounds = svc.overlay_png(site_id, layer)
            except LookupError:
                raise HTTPException(404, "취약성 분석 결과가 없습니다.") from None
            return Response(png, media_type="image/png", headers={"X-Bounds-WGS84": str(bounds)})

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"landslide_susceptibility": ctx.services["landslide"].analyze}


MODULE = LandslideModule()
