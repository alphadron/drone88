"""실시간 이벤트 버스 (in-process pub/sub).

강우 알림, 계측 임계치 초과 등 실시간 이벤트를 모듈 간에 느슨하게 전달한다.
WebSocket(/ws/sites/{site_id}/events) 구독자에게도 그대로 흘려보낸다.
운영 단계에서는 동일한 인터페이스로 Redis Streams / MQTT / Kafka 백엔드로 교체한다.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

Handler = Callable[["Event"], Awaitable[None] | None]


@dataclass
class Event:
    topic: str  # 예: "rain.alert", "sensor.alert", "risk.updated"
    site_id: str | None
    payload: dict[str, Any]
    at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {"topic": self.topic, "site_id": self.site_id, "payload": self.payload, "at": self.at.isoformat()}


class EventBus:
    def __init__(self, history: int = 500) -> None:
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self._queues: set[asyncio.Queue[Event]] = set()
        self.history: deque[Event] = deque(maxlen=history)

    def subscribe(self, topic: str, handler: Handler) -> None:
        """topic 은 정확히 일치하거나 접두어+'*' (예: 'sensor.*', '*')."""
        self._handlers[topic].append(handler)

    def _match(self, topic: str) -> list[Handler]:
        out: list[Handler] = []
        for pattern, hs in self._handlers.items():
            if pattern == topic or pattern == "*" or (pattern.endswith("*") and topic.startswith(pattern[:-1])):
                out.extend(hs)
        return out

    async def publish(self, event: Event) -> None:
        self.history.append(event)
        for h in self._match(event.topic):
            res = h(event)
            if asyncio.iscoroutine(res):
                await res
        for q in list(self._queues):
            q.put_nowait(event)

    def stream(self) -> asyncio.Queue[Event]:
        q: asyncio.Queue[Event] = asyncio.Queue()
        self._queues.add(q)
        return q

    def close_stream(self, q: asyncio.Queue[Event]) -> None:
        self._queues.discard(q)
