"""지질 전문가 해석 모듈 (geo_expert) — 지질도 → 지반·지질 분석 보고서.

KIGAM 지질도(kigam 모듈의 ``geology`` 서비스 결과)를 지식베이스와 규칙 엔진으로 해석해
암종·지체구조·단층·풍화단면·지하수·지반정수·굴착 난이도·위험요인·조사 권고를 만들고,
단독 보고서(HTML·Markdown·JSON)와 통합 보고서용 요약 섹션을 제공한다.

* 의존: coords, sites (필수) · kigam (선택: 없으면 저장된 지질결과만 사용)
* 서비스: ``ctx.services["geo_expert"]`` → :class:`GeoExpertService`
* 저장: ``store.repo("geo_interpretation")``
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Body
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

from geosafe.core.events import Event
from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import Site
from geosafe.modules.sites import get_site_or_404

from . import knowledge as K
from .interpret import GeologyInterpreter
from .models import GeoInterpretation, InterpretRequest
from .narrative import enrich
from .render import sections_for_combined, to_html, to_markdown


class GeoExpertService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx
        self.engine = GeologyInterpreter(ctx.service("coords").internal_crs)
        #: Agent 가 주입하는 LLM (없으면 템플릿 서술)
        self.llm: Any | None = None

    async def interpret(self, site: Site, req: InterpretRequest | None = None) -> GeoInterpretation:
        req = req or InterpretRequest()
        geo = self.ctx.store.repo("geology").get(site.site_id)
        if (geo is None or req.refresh_geology or geo.buffer_m < req.buffer_m) and self.ctx.has("geology"):
            geo = await self.ctx.service("geology").for_site(site, req.buffer_m)
            self.ctx.store.repo("geology").put(site.site_id, geo)
        res = enrich(self.engine.interpret(site, geo, req), self.llm)
        self.ctx.store.repo("geo_interpretation").put(site.site_id, res)
        self.ctx.store.log("geo_expert.interpret", site_id=site.site_id, hazards=len(res.hazards), mock=res.mock)
        if any(h.grade == "VERY_HIGH" for h in res.hazards):
            await self.ctx.bus.publish(Event("geology.critical", site.site_id,
                                             {"hazards": [h.title for h in res.hazards if h.grade == "VERY_HIGH"]}))
        return res

    def latest(self, site_id: str) -> GeoInterpretation | None:
        return self.ctx.store.repo("geo_interpretation").get(site_id)

    def combined_sections(self, site_id: str) -> list[dict[str, Any]]:
        r = self.latest(site_id)
        return sections_for_combined(r) if r else []

    def render(self, site: Site, r: GeoInterpretation, fmt: str) -> str:
        return to_html(site, r) if fmt == "html" else to_markdown(site, r)


class GeoExpertModule(FeatureModule):
    name = "geo_expert"
    title = "지질 전문가 해석·지반지질 보고서"
    version = "0.1.0"
    depends = ("coords", "sites")

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["geo_expert"] = GeoExpertService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(tags=["geo_expert"])
        svc: GeoExpertService = ctx.services["geo_expert"]

        @r.post("/api/v1/sites/{site_id}/geology/interpretation", response_model=GeoInterpretation)
        async def interpret(site_id: str, req: InterpretRequest = Body(default_factory=InterpretRequest)) -> GeoInterpretation:  # noqa: B008
            return await svc.interpret(get_site_or_404(ctx, site_id), req)

        @r.post("/api/v1/sites/{site_id}/geology/report")
        async def report(site_id: str, format: Literal["html", "md", "json"] = "html",
                         req: InterpretRequest = Body(default_factory=InterpretRequest)) -> Response:  # noqa: B008  # noqa: B008
            site = get_site_or_404(ctx, site_id)
            res = await svc.interpret(site, req)
            if format == "json":
                return JSONResponse(res.model_dump(mode="json"))
            body = svc.render(site, res, format)
            return HTMLResponse(body) if format == "html" else PlainTextResponse(body)

        @r.get("/api/v1/geo-expert/knowledge")
        def knowledge() -> dict[str, Any]:
            return {
                "kb_version": K.KB_VERSION,
                "lithologies": [{"key": x.key, "name": x.name_ko, "group": x.group, "aliases": list(x.aliases),
                                 "hazards": list(x.hazards)} for x in K.LITHOLOGIES],
                "geo_units": [{"key": u.key, "era": u.era, "unit": u.unit} for u in K.GEO_UNITS],
                "hazards": [{"code": h.code, "title": h.title, "base_consequence": h.base_consequence} for h in K.HAZARDS.values()],
            }

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        svc: GeoExpertService = ctx.services["geo_expert"]
        return {"interpret_geology": svc.interpret, "render_geology_report": svc.render}


MODULE = GeoExpertModule()
