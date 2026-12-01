"""대지 종합분석 Agent — 지질조회 → 리스크 → 보링계획 → 보고서 파이프라인."""

from __future__ import annotations

from geosafe.core.schemas import BoringPlanRequest, RiskRequest, utcnow

from .base import Agent, AgentResult, AgentStep, AgentTask


class SiteAnalysisAgent(Agent):
    name = "site_analysis"
    title = "대지 종합분석 Agent"
    description = "등록된 대지에 대해 KIGAM 지질 조회, 터파기·사면·강우 리스크, 보링계획, 보고서 초안을 순차 생성"
    uses = ("sites", "geology", "geo_expert", "risk", "boring", "report")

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

        if self.ctx.has("geo_expert"):
            from geosafe.modules.geo_expert.models import InterpretRequest

            gx = self.ctx.service("geo_expert")
            gx.llm = self.llm
            gi = await gx.interpret(site, InterpretRequest(**task.params.get("geo_expert", {})))
            out["geology_interpretation"] = {"dominant": gi.dominant.name_ko if gi.dominant else None,
                                             "top_hazards": [h.title for h in gi.hazards[:3]], "confidence": gi.confidence}
            steps.append(AgentStep(tool="geo_expert", status="ok", detail=f"{len(gi.hazards)} hazards"))
        else:
            steps.append(AgentStep(tool="geo_expert", status="skipped", detail="geo_expert 모듈 비활성"))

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
