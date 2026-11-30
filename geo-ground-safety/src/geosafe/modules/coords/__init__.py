"""좌표 처리 모듈 (coords) — 모든 공간 연산의 기반."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shapely.geometry.base import BaseGeometry

from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import XY, GeoJSONGeometry

from . import crs as C


class CoordService:
    """내부(투영) ↔ 표출(WGS84) 좌표 변환 서비스."""

    def __init__(self, internal_crs: str, display_crs: str) -> None:
        self.internal_crs = C.normalize_crs(internal_crs)
        self.display_crs = C.normalize_crs(display_crs)
        if not C.is_projected_metre(self.internal_crs):
            raise C.CoordinateError(f"내부 CRS 는 미터 단위 투영좌표여야 합니다: {internal_crs}")

    # geometry
    def to_internal(self, g: GeoJSONGeometry) -> BaseGeometry:
        shp = C.geojson_to_shape(g.model_dump())
        wgs = C.transform_shape(shp, g.crs, "EPSG:4326")
        C.validate_korea(wgs)
        return C.transform_shape(shp, g.crs, self.internal_crs)

    def to_display(self, geom_internal: BaseGeometry) -> BaseGeometry:
        return C.transform_shape(geom_internal, self.internal_crs, self.display_crs)

    def geom(self, shp: BaseGeometry, crs: str) -> GeoJSONGeometry:
        return GeoJSONGeometry(**C.shape_to_geojson(shp, crs))

    # point
    def xy_internal(self, x: float, y: float) -> XY:
        return XY(x=round(x, 3), y=round(y, 3), crs=self.internal_crs)

    def xy_display(self, x: float, y: float) -> XY:
        lon, lat = C.transform_point(x, y, self.internal_crs, self.display_crs)
        return XY(x=round(lon, 8), y=round(lat, 8), crs=self.display_crs)

    def point_to(self, p: XY, dst: str) -> XY:
        x, y = C.transform_point(p.x, p.y, p.crs, dst)
        return XY(x=x, y=y, crs=C.normalize_crs(dst))


class TransformRequest(BaseModel):
    points: list[list[float]]
    src_crs: str
    dst_crs: str


class CoordsModule(FeatureModule):
    name = "coords"
    title = "좌표 처리 (EPSG 변환·검증)"

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["coords"] = CoordService(ctx.settings.internal_crs, ctx.settings.display_crs)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/coords", tags=["coords"])

        @r.get("/crs")
        def list_crs() -> list[dict[str, Any]]:
            return [vars(v) for v in C.CRS_CATALOG.values()]

        @r.post("/transform")
        def transform(req: TransformRequest) -> dict[str, Any]:
            try:
                out = [list(C.transform_point(p[0], p[1], req.src_crs, req.dst_crs)) for p in req.points]
            except C.CoordinateError as e:
                raise HTTPException(400, str(e)) from e
            return {"crs": C.normalize_crs(req.dst_crs), "points": out}

        @r.get("/suggest-tm")
        def suggest(lon: float) -> dict[str, str]:
            return {"crs": C.suggest_tm_crs(lon)}

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"transform_point": C.transform_point}


MODULE = CoordsModule()
