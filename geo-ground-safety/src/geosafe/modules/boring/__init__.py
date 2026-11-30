"""보링·토질조사 계획 초안 모듈 (boring)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from shapely.geometry import Point

from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import BoringPlan, BoringPlanRequest, PlannedBoring, Provenance, Site, utcnow
from geosafe.modules.coords import crs as C
from geosafe.modules.sites import get_site_or_404

from .planner import plan_borings


class BoringService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx
        self.coords = ctx.service("coords")

    async def plan(self, site: Site, req: BoringPlanRequest) -> BoringPlan:
        geo = self.ctx.store.repo("geology").get(site.site_id)
        if geo is None and self.ctx.has("geology"):
            geo = await self.ctx.service("geology").for_site(site)
            self.ctx.store.repo("geology").put(site.site_id, geo)
        boundary = C.geojson_to_shape(site.boundary_internal.model_dump())
        existing = [
            (eb, Point(*C.transform_point(eb.x, eb.y, eb.crs, self.coords.internal_crs)))
            for eb in req.existing_borings
        ]
        selected, reused = plan_borings(boundary, site.construction, geo, req, existing)
        borings = [
            PlannedBoring(
                boring_id=f"BH-{i:02d}",
                position_internal=self.coords.xy_internal(c.pt.x, c.pt.y),
                position_wgs84=self.coords.xy_display(c.pt.x, c.pt.y),
                planned_depth_m=depth, priority=c.priority, purpose=list(c.purpose), tests=tests, reason=c.reason,
            )
            for i, (c, depth, tests) in enumerate(selected, 1)
        ]
        plan = BoringPlan(
            plan_id=self.ctx.store.next_id("BORING-PLAN", utcnow().year),
            site_id=site.site_id,
            recommended_boring_count=len(borings),
            borings=borings,
            reused_existing=reused,
            provenance=Provenance(
                sources=["site geometry"] + ([f"{'KIGAM-MOCK' if geo.mock else 'KIGAM'} geology"] if geo else []),
                assumptions=[f"격자간격 {req.grid_spacing_m:g} m", "사면 방향 미입력 시 대지 북측을 사면 상단으로 가정"],
                confidence="low" if (geo is None or geo.mock) else "medium",
            ),
        )
        self.ctx.store.repo("boring_plans").put(site.site_id, plan)
        return plan


class BoringModule(FeatureModule):
    name = "boring"
    title = "보링·SPT·지하수 관측 계획 초안"
    depends = ("coords", "sites")

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["boring"] = BoringService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/sites/{site_id}/borings", tags=["boring"])
        svc: BoringService = ctx.services["boring"]

        @r.post("/plan", response_model=BoringPlan)
        async def plan(site_id: str, req: BoringPlanRequest | None = None) -> BoringPlan:
            return await svc.plan(get_site_or_404(ctx, site_id), req or BoringPlanRequest())

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"plan_borings": ctx.services["boring"].plan}


MODULE = BoringModule()
