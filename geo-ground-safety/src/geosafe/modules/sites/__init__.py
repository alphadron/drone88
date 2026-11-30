"""대지 등록 모듈 (sites) — 대지 경계·공사개요를 절대좌표로 등록."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from shapely.geometry import Polygon, MultiPolygon

from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import Site, SiteCreate, utcnow
from geosafe.modules.coords.crs import CoordinateError


class SiteNotFound(LookupError):
    pass


class SiteService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx
        self.coords = ctx.service("coords")
        self.repo = ctx.store.repo("sites")

    def register(self, req: SiteCreate) -> Site:
        geom = self.coords.to_internal(req.boundary)
        if not isinstance(geom, (Polygon, MultiPolygon)):
            raise CoordinateError("대지 경계는 Polygon/MultiPolygon 이어야 합니다.")
        c = geom.centroid
        site = Site(
            site_id=self.ctx.store.next_id("SITE", utcnow().year),
            project_name=req.project_name,
            address=req.address,
            boundary_internal=self.coords.geom(geom, self.coords.internal_crs),
            boundary_wgs84=self.coords.geom(self.coords.to_display(geom), self.coords.display_crs),
            centroid_internal=self.coords.xy_internal(c.x, c.y),
            centroid_wgs84=self.coords.xy_display(c.x, c.y),
            area_m2=round(geom.area, 2),
            construction=req.construction,
        )
        self.repo.put(site.site_id, site)
        self.ctx.store.log("site.register", site_id=site.site_id)
        return site

    def get(self, site_id: str) -> Site:
        s = self.repo.get(site_id)
        if s is None:
            raise SiteNotFound(site_id)
        return s

    def boundary_shape(self, site: Site):
        from geosafe.modules.coords.crs import geojson_to_shape

        return geojson_to_shape(site.boundary_internal.model_dump())


def get_site_or_404(ctx: PlatformContext, site_id: str) -> Site:
    try:
        return ctx.service("sites").get(site_id)
    except SiteNotFound:
        raise HTTPException(404, f"대지 '{site_id}' 를 찾을 수 없습니다.") from None


class SitesModule(FeatureModule):
    name = "sites"
    title = "대지 등록·관리"
    depends = ("coords",)

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["sites"] = SiteService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/sites", tags=["sites"])
        svc: SiteService = ctx.services["sites"]

        @r.post("", response_model=Site, status_code=201)
        def create(req: SiteCreate) -> Site:
            try:
                return svc.register(req)
            except CoordinateError as e:
                raise HTTPException(400, str(e)) from e

        @r.get("", response_model=list[Site])
        def list_sites() -> list[Site]:
            return svc.repo.list()

        @r.get("/{site_id}", response_model=Site)
        def get(site_id: str) -> Site:
            return get_site_or_404(ctx, site_id)

        return r


MODULE = SitesModule()
