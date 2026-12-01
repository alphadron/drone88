"""시각화 모듈 (viz) — 지반 리스크 맵·GeoJSON 레이어 제공."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import Site
from geosafe.modules.sites import get_site_or_404

from .mapbuilder import render_html


class VizService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx

    def site_map_html(self, site: Site, wms_url: str | None = None) -> str:
        st = self.ctx.store
        return render_html(
            site=site,
            geo=st.repo("geology").get(site.site_id),
            risk=st.repo("risk").get(site.site_id),
            plan=st.repo("boring_plans").get(site.site_id),
            rain=None,
            wms_url=wms_url,
            ai=self.ai_layers(site.site_id),
        )

    def ai_layers(self, site_id: str) -> dict:
        """AI 모듈 결과를 저장소에서 수집 (모듈이 꺼져 있으면 해당 레이어는 생략)."""
        st = self.ctx.store
        out: dict = {}
        if (ls := st.repo("landslide").get(site_id)) is not None:
            out["landslide"] = ls
            if self.ctx.has("landslide"):
                try:
                    png, bounds = self.ctx.service("landslide").overlay_png(site_id)
                    out["landslide_png"], out["landslide_bounds"] = png, bounds
                except LookupError:
                    pass
        out["joints"] = st.repo("joint_surveys").get(site_id) or []
        out["kinematics"] = st.repo("slope_kinematics").get(site_id)
        out["rocks"] = [st.repo("rock_results").get(r) for r in (st.repo("rockid_site").get(site_id) or [])]
        out["geoprops"] = st.repo("geoprops").get(site_id)
        return out


class VizModule(FeatureModule):
    name = "viz"
    title = "시각화 (지반 리스크 맵)"
    depends = ("sites",)

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["viz"] = VizService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(tags=["viz"])
        svc: VizService = ctx.services["viz"]

        @r.get("/api/v1/sites/{site_id}/map", response_class=HTMLResponse)
        def site_map(site_id: str, request: Request) -> str:
            site = get_site_or_404(ctx, site_id)
            wms = None
            if ctx.has("geology") and not ctx.service("geology").mock:
                wms = str(request.url_for("wms_proxy"))
            return svc.site_map_html(site, wms)

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"site_map_html": ctx.services["viz"].site_map_html}


MODULE = VizModule()
