"""지반 리스크 분석 모듈 (risk) — 터파기·절토사면·강우."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from geosafe.core.events import Event
from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import GeologyResult, Provenance, RiskLevel, RiskRequest, RiskResult, Site
from geosafe.modules.sites import get_site_or_404

from .engine import SCORERS, SiteContext, overall


class RiskService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx

    async def _geology(self, site: Site) -> GeologyResult | None:
        cached = self.ctx.store.repo("geology").get(site.site_id)
        if cached is None and self.ctx.has("geology"):
            cached = await self.ctx.service("geology").for_site(site)
            self.ctx.store.repo("geology").put(site.site_id, cached)
        return cached

    def _ai_factors(self, site_id: str, sources: list[str]) -> dict[str, tuple[float, str]]:
        """AI 모듈(joints·landslide) 결과를 저장소에서 읽어 리스크 요인으로 변환 (모듈 직접 의존 없음)."""
        st = self.ctx.store
        out: dict[str, tuple[float, str]] = {}
        kin = st.repo("slope_kinematics").get(site_id)
        if kin is not None:
            modes = ", ".join(kin.critical_modes) or "파괴 가능 모드 없음"
            out["kinematics"] = (kin.hazard_index, f"절리 운동학 해석: {modes}")
            sources.append("AI joints kinematics")
        ls = st.repo("landslide").get(site_id)
        if ls is not None:
            out["landslide"] = (ls.hazard_index, f"사면 취약성 지수 {ls.site_mean:.2f} (대지 평균)")
            fs = ls.min_fs_site
            out["landslide_fs"] = (max(0.0, min(1.0, (1.5 - fs) / 0.5)),
                                   f"강우 {ls.rain_mm_day:g} mm/일 시 무한사면 최소 FS {fs:.2f}")
            sources.append(f"AI landslide ({ls.backend.get('name')})")
        return out

    async def analyze(self, site: Site, req: RiskRequest) -> RiskResult:
        geo = await self._geology(site)
        rain_level = None
        sources = ["site geometry"]
        if self.ctx.has("rain") and "rainfall" in req.analysis_type and req.rainfall_scenario.forecast_mode:
            alert = await self.ctx.service("rain").evaluate(site, publish=False)
            rain_level = alert.alert_level
            sources.append(f"{alert.rainfall.source} rainfall")
        from geosafe.core.schemas import GeologySummary

        sc = SiteContext(
            construction=site.construction,
            geology=geo.summary if geo else GeologySummary(),
            weathering=[f.weathering_grade for f in (geo.features if geo else []) if f.weathering_grade],
            rain_alert=rain_level,
            ai=self._ai_factors(site.site_id, sources),
        )
        comps = [SCORERS[t](req, sc) for t in req.analysis_type]
        score = overall(comps)
        assumptions = [f"지하수위 {req.groundwater.assumed_level_m} m 가정"]
        if geo:
            sources += [f"{'KIGAM-MOCK' if geo.mock else 'KIGAM'} {d}" for d in geo.datasets]
            if geo.mock:
                assumptions.append("합성(mock) 지질자료 사용 — KIGAM API Key 설정 필요")
            if geo.stale:
                assumptions.append("KIGAM 장애로 캐시 지질자료 사용 (데이터 최신성 미확인)")
        else:
            assumptions.append("지질자료 없음 — 지질 요인 0 처리")
        res = RiskResult(
            site_id=site.site_id, overall_risk=RiskLevel.from_score(score), risk_score=score, components=comps,
            provenance=Provenance(sources=sources, assumptions=assumptions,
                                  confidence="low" if (not geo or geo.mock) else "medium"),
        )
        self.ctx.store.repo("risk").put(site.site_id, res)
        await self.ctx.bus.publish(Event("risk.updated", site.site_id,
                                         {"overall_risk": res.overall_risk.value, "risk_score": score}))
        return res


class RiskModule(FeatureModule):
    name = "risk"
    title = "지반 리스크 분석 (터파기·절토사면·강우)"
    depends = ("sites",)

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["risk"] = RiskService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/sites/{site_id}/risk", tags=["risk"])
        svc: RiskService = ctx.services["risk"]

        @r.post("", response_model=RiskResult)
        async def analyze(site_id: str, req: RiskRequest | None = None) -> RiskResult:
            return await svc.analyze(get_site_or_404(ctx, site_id), req or RiskRequest())

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"analyze_risk": ctx.services["risk"].analyze}


MODULE = RiskModule()
