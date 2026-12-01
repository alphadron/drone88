"""AI Agent 레지스트리 및 API.

새 Agent 추가: ``Agent`` 하위 클래스를 만들고 ``AGENT_CLASSES`` 에 등록한다.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from geosafe.core.registry import PlatformContext

from .base import Agent, AgentResult, AgentTask, make_llm
from .geology_report import GeologyReportAgent
from .ops_agents import MarketWatchAgent, RainWatchAgent, RnDAgendaAgent
from .site_analysis import SiteAnalysisAgent

AGENT_CLASSES: list[type[Agent]] = [SiteAnalysisAgent, GeologyReportAgent, RainWatchAgent, MarketWatchAgent,
                                    RnDAgendaAgent]


class AgentOrchestrator:
    def __init__(self, ctx: PlatformContext) -> None:
        llm = make_llm(ctx)
        self.agents: dict[str, Agent] = {cls.name: cls(ctx, llm) for cls in AGENT_CLASSES}

    def get(self, name: str) -> Agent:
        if name not in self.agents:
            raise KeyError(name)
        return self.agents[name]

    async def run(self, name: str, task: AgentTask) -> AgentResult:
        return await self.get(name).run(task)


def agents_router(ctx: PlatformContext, orch: AgentOrchestrator) -> APIRouter:
    r = APIRouter(prefix="/api/v1/agents", tags=["agents"])

    @r.get("")
    def list_agents() -> list[dict[str, Any]]:
        return [a.describe() for a in orch.agents.values()]

    @r.post("/{name}/run", response_model=AgentResult)
    async def run(name: str, task: AgentTask) -> AgentResult:
        try:
            agent = orch.get(name)
        except KeyError:
            raise HTTPException(404, f"Agent '{name}' 없음") from None
        try:
            return await agent.run(task)
        except LookupError as e:
            raise HTTPException(404, str(e)) from e

    return r


__all__ = ["AgentOrchestrator", "AgentTask", "AgentResult", "agents_router", "AGENT_CLASSES"]
