"""AI Agent 인터페이스.

* ``Agent``        : 하나의 목적을 가진 실행 단위. 기능 모듈 서비스(ctx.services)를 도구로 사용한다.
* ``LLMProvider``  : (선택) 자연어 요약·초안 작성용 LLM. 기본은 ``NullLLM``(규칙 기반 템플릿)으로,
                     LLM 없이도 전 기능이 동작하고 결과가 결정론적이다.
* 모든 Agent 결과는 ``needs_review`` 를 가지며 자동 결과는 전문가 검토 전 '초안' 상태다.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Protocol

from pydantic import BaseModel, Field

from geosafe.core.registry import PlatformContext
from geosafe.core.schemas import utcnow

log = logging.getLogger("geosafe.agents")


class AgentTask(BaseModel):
    goal: str = ""
    site_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    tool: str
    status: str  # ok | skipped | error
    detail: str = ""


class AgentResult(BaseModel):
    agent: str
    ok: bool
    summary: str
    outputs: dict[str, Any] = Field(default_factory=dict)
    steps: list[AgentStep] = Field(default_factory=list)
    needs_review: bool = True
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, prompt: str) -> str: ...


class NullLLM:
    """LLM 미사용 — 프롬프트 원문을 그대로 반환(템플릿 기반 출력)."""

    name = "none"

    def complete(self, system: str, prompt: str) -> str:
        return prompt


class AnthropicLLM:
    """Claude API 공급자 (선택 설치: ``pip install geosafe[llm]``). 모델은 GEOSAFE_LLM_MODEL 로 지정."""

    name = "anthropic"

    def __init__(self, model: str, max_tokens: int = 2048) -> None:
        if not model:
            raise ValueError("GEOSAFE_LLM_MODEL 을 지정하세요.")
        import anthropic  # 지연 import

        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, prompt: str) -> str:
        msg = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                          messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def make_llm(ctx: PlatformContext) -> LLMProvider:
    if ctx.settings.llm_provider == "anthropic":
        try:
            return AnthropicLLM(ctx.settings.llm_model)
        except Exception as e:  # noqa: BLE001
            log.warning("LLM 초기화 실패, NullLLM 사용: %s", e)
    return NullLLM()


class Agent(ABC):
    name: str = ""
    title: str = ""
    description: str = ""
    #: 필요한 서비스 — 없으면 해당 단계는 skipped 처리
    uses: tuple[str, ...] = ()
    #: 정기 실행 주기 (cron 표현, 없으면 수동 실행)
    schedule: str | None = None

    def __init__(self, ctx: PlatformContext, llm: LLMProvider | None = None) -> None:
        self.ctx = ctx
        self.llm = llm or NullLLM()

    @abstractmethod
    async def run(self, task: AgentTask) -> AgentResult: ...

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "title": self.title, "description": self.description, "uses": list(self.uses),
                "available": [u for u in self.uses if self.ctx.has(u)], "schedule": self.schedule}
