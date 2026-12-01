"""보고서 생성 모듈 (report) — 조사·안전관리계획 초안 (Markdown·HTML·GeoJSON)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import Site
from geosafe.modules.sites import get_site_or_404

from .builder import Report, build_report, to_geojson, to_html, to_markdown


class ReportService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx

    def build(self, site: Site) -> Report:
        st = self.ctx.store
        return build_report(site, st.repo("geology").get(site.site_id), st.repo("risk").get(site.site_id),
                            st.repo("boring_plans").get(site.site_id), ai=self.ai_results(site.site_id))

    def ai_results(self, site_id: str) -> dict:
        st = self.ctx.store
        return {"landslide": st.repo("landslide").get(site_id), "kinematics": st.repo("slope_kinematics").get(site_id),
                "joints": st.repo("joint_surveys").get(site_id) or [],
                "rocks": [st.repo("rock_results").get(r) for r in (st.repo("rockid_site").get(site_id) or [])],
                "geoprops": st.repo("geoprops").get(site_id)}


class ReportModule(FeatureModule):
    name = "report"
    title = "조사·안전관리계획 보고서 생성"
    depends = ("sites",)

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["report"] = ReportService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/sites/{site_id}/reports", tags=["report"])
        svc: ReportService = ctx.services["report"]

        @r.post("")
        def create(site_id: str, format: Literal["html", "md", "geojson"] = "html") -> Response:
            site = get_site_or_404(ctx, site_id)
            ctx.store.log("report.create", site_id=site_id, format=format)
            if format == "geojson":
                return JSONResponse(to_geojson(site, ctx.store.repo("boring_plans").get(site_id)))
            rep = svc.build(site)
            return HTMLResponse(to_html(rep)) if format == "html" else PlainTextResponse(to_markdown(rep))

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"build_report": ctx.services["report"].build}


MODULE = ReportModule()
