"""지반·지질 보고서 Agent — 지질도 조회 → 전문가 해석 → (선택) LLM 서술 → 보고서 렌더링.

베테랑 지질기술자의 '착수 전 지질검토(desk study)'를 자동화한다. 결과는 항상 검토 필요(needs_review) 상태다.
입력 params: buffer_m, discontinuities[{name,kind,dip,dip_direction,source}], groundwater_depth_m, format(html|md)
"""

from __future__ import annotations

from geosafe.core.schemas import utcnow

from .base import Agent, AgentResult, AgentStep, AgentTask


class GeologyReportAgent(Agent):
    name = "geology_report"
    title = "지반·지질 보고서 Agent"
    description = ("KIGAM 지질도를 지식베이스·규칙 엔진으로 해석해 암종·지질구조·풍화·지하수·지반정수·위험요인·조사권고를 "
                   "담은 지반·지질 분석 보고서를 작성")
    uses = ("sites", "geology", "geo_expert")

    async def run(self, task: AgentTask) -> AgentResult:
        if not task.site_id:
            return AgentResult(agent=self.name, ok=False, summary="site_id 가 필요합니다.")
        if not self.ctx.has("geo_expert"):
            return AgentResult(agent=self.name, ok=False, summary="geo_expert 모듈이 비활성입니다.",
                               steps=[AgentStep(tool="geo_expert", status="skipped", detail="GEOSAFE_MODULES 확인")])
        from geosafe.modules.geo_expert.models import InterpretRequest

        site = self.ctx.service("sites").get(task.site_id)
        svc = self.ctx.service("geo_expert")
        svc.llm = self.llm
        p = dict(task.params)
        fmt = p.pop("format", "html")
        steps = [AgentStep(tool="geology", status="ok" if self.ctx.has("geology") else "skipped",
                           detail="KIGAM 지질도 조회" if self.ctx.has("geology") else "저장된 지질결과만 사용")]
        res = await svc.interpret(site, InterpretRequest(**p))
        steps.append(AgentStep(tool="geo_expert", status="ok",
                               detail=f"암종 {len(res.lithology_units)} · 위험요인 {len(res.hazards)} · 조사권고 {len(res.investigations)}"))
        body = svc.render(site, res, "md" if fmt == "md" else "html")
        steps.append(AgentStep(tool="render", status="ok", detail=f"{fmt} {len(body):,} chars · 서술 {res.narrative_by}"))
        top = ", ".join(f"{h.title}({h.grade})" for h in res.hazards[:3]) or "-"
        return AgentResult(agent=self.name, ok=True,
                           summary=f"{site.project_name}: 주 암종 {res.dominant.name_ko if res.dominant else '미상'}, "
                                   f"핵심 위험 {top}. 신뢰도 {res.confidence}{' (mock 자료)' if res.mock else ''}.",
                           outputs={"interpretation": res.model_dump(mode="json"), "report": body, "format": fmt},
                           steps=steps, finished_at=utcnow())
