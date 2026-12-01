"""대지 종합분석 Agent — 지질조회 → 리스크 → 보링계획 → 보고서 파이프라인."""

from __future__ import annotations

from geosafe.core.schemas import BoringPlanRequest, RiskRequest, utcnow

from .base import Agent, AgentResult, AgentStep, AgentTask


class SiteAnalysisAgent(Agent):
    name = "site_analysis"
    title = "대지 종합분석 Agent"
    description = "등록된 대지에 대해 KIGAM 지질 조회, 터파기·사면·강우 리스크, 보링계획, 보고서 초안을 순차 생성"
    uses = ("sites", "geology", "landslide", "geoprops", "risk", "boring", "report")

    async def run(self, task: AgentTask) -> AgentResult:
        if not task.site_id:
            return AgentResult(agent=self.name, ok=False, summary="site_id 가 필요합니다.")
        site = self.ctx.service("sites").get(task.site_id)
        steps: list[AgentStep] = []
        out: dict = {}

        if self.ctx.has("geology"):
            geo = await self.ctx.service("geology").for_site(site, task.params.get("buffer_m", 300.0))
            self.ctx.store.repo("geology").put(site.site_id, geo)
            out["geology_summary"] = geo.summary.model_dump()
            steps.append(AgentStep(tool="geology", status="ok", detail=f"{geo.summary.feature_count} features"))
        else:
            steps.append(AgentStep(tool="geology", status="skipped", detail="kigam 모듈 비활성"))

        # AI 사면 취약성·결측 물성 (모듈이 켜져 있으면 리스크 평가 전에 실행해 요인으로 반영)
        if self.ctx.has("landslide"):
            from geosafe.modules.landslide import LandslideRequest

            ls = await self.ctx.service("landslide").analyze(site, LandslideRequest(**task.params.get("landslide", {})))
            out["landslide"] = {"site_mean": ls.site_mean, "min_fs": ls.min_fs_site}
            steps.append(AgentStep(tool="landslide", status="ok", detail=f"취약성 {ls.site_mean:.2f}, FSmin {ls.min_fs_site:.2f}"))
        if self.ctx.has("geoprops"):
            from geosafe.modules.geoprops import ImputeRequest

            gp = await self.ctx.service("geoprops").impute(site, ImputeRequest(boreholes=task.params.get("boreholes", [])))
            out["geoprops"] = {"site_class": gp.governing_site_class}
            steps.append(AgentStep(tool="geoprops", status="ok", detail=f"지반분류 {gp.governing_site_class}"))

        risk = None
        if self.ctx.has("risk"):
            risk = await self.ctx.service("risk").analyze(site, RiskRequest(**task.params.get("risk", {})))
            out["risk"] = {"overall": risk.overall_risk.value, "score": risk.risk_score}
            steps.append(AgentStep(tool="risk", status="ok", detail=f"{risk.overall_risk.value} {risk.risk_score}"))
        else:
            steps.append(AgentStep(tool="risk", status="skipped", detail="risk 모듈 비활성"))

        if self.ctx.has("boring"):
            plan = await self.ctx.service("boring").plan(site, BoringPlanRequest(**task.params.get("boring", {})))
            out["boring_plan"] = {"plan_id": plan.plan_id, "count": plan.recommended_boring_count}
            steps.append(AgentStep(tool="boring", status="ok", detail=f"{plan.recommended_boring_count} borings"))
        else:
            steps.append(AgentStep(tool="boring", status="skipped", detail="boring 모듈 비활성"))

        if self.ctx.has("report"):
            from geosafe.modules.report.builder import to_markdown

            rep = self.ctx.service("report").build(site)
            out["report_markdown"] = to_markdown(rep)
            steps.append(AgentStep(tool="report", status="ok", detail=rep.title))

        summary = self.llm.complete(
            "당신은 지반공학 보조 엔지니어입니다. 결과를 3문장 이내 한국어로 요약하세요.",
            f"{site.project_name}: 종합위험 {out.get('risk', {}).get('overall', '-')} "
            f"({out.get('risk', {}).get('score', '-')}점), 보링 {out.get('boring_plan', {}).get('count', '-')}공 권장. "
            "지반기술자 검토 후 확정 필요.",
        )
        return AgentResult(agent=self.name, ok=True, summary=summary, outputs=out, steps=steps, finished_at=utcnow())
