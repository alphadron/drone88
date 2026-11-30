"""FastAPI 애플리케이션 조립 — 설정된 모듈만 적재하여 라우터·Agent·실시간 채널을 구성."""

from __future__ import annotations

import asyncio
import contextlib
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from geosafe import __version__
from geosafe.agents import AgentOrchestrator, agents_router
from geosafe.core.config import Settings, get_settings
from geosafe.core.registry import PlatformContext, load_modules


def create_app(settings: Settings | None = None) -> FastAPI:
    ctx = PlatformContext(settings=settings or get_settings())
    modules = load_modules(ctx)

    @asynccontextmanager
    async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
        for m in modules:
            await m.startup(ctx)
        yield
        for m in reversed(modules):
            await m.shutdown(ctx)

    app = FastAPI(
        title="GeoSafe — 지반안전 기본계획 플랫폼",
        version=__version__,
        description="KIGAM 지오빅데이터 오픈플랫폼 연계 지질 분석 · 터파기/절토사면/강우 리스크 · 보링계획 · 보고서",
        lifespan=lifespan,
    )
    app.state.ctx = ctx

    for m in modules:
        if (r := m.router(ctx)) is not None:
            app.include_router(r)

    orch = AgentOrchestrator(ctx)
    app.state.agents = orch
    app.include_router(agents_router(ctx, orch))

    @app.get("/health", tags=["platform"])
    def health() -> dict[str, Any]:
        s = ctx.settings
        return {"status": "ok", "version": __version__, "internal_crs": s.internal_crs, "display_crs": s.display_crs,
                "kigam": "mock" if s.use_mock_kigam else "live", "kma": "mock" if s.use_mock_kma else "live"}

    @app.get("/api/v1/modules", tags=["platform"])
    def list_modules() -> list[dict[str, Any]]:
        return [m.describe() for m in modules]

    @app.get("/api/v1/sites/{site_id}/events", tags=["realtime"])
    def recent_events(site_id: str, limit: int = 50) -> list[dict[str, Any]]:
        return [e.to_dict() for e in ctx.bus.history if e.site_id == site_id][-limit:]

    @app.websocket("/ws/sites/{site_id}/events")
    async def ws_events(ws: WebSocket, site_id: str) -> None:
        """실시간 이벤트 스트림 (rain.alert · sensor.alert · risk.updated)."""
        await ws.accept()
        q = ctx.bus.stream()
        try:
            while True:
                ev = await q.get()
                if ev.site_id in (site_id, None) or site_id == "*":
                    await ws.send_json(ev.to_dict())
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            ctx.bus.close_stream(q)
            with contextlib.suppress(Exception):
                await ws.close()

    return app

