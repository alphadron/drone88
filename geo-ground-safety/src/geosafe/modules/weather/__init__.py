"""강우 연계 실시간 위험 모듈 (weather)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import timedelta
from typing import Any

from fastapi import APIRouter, HTTPException

from geosafe.core.events import Event
from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import AlertLevel, RainAlert, Rainfall, Site, utcnow
from geosafe.modules.sites import get_site_or_404

from .alerts import ACTIONS, RainThresholds, classify, site_rain_risk
from .kma import KmaClient

log = logging.getLogger("geosafe.weather")


class RainService:
    def __init__(self, ctx: PlatformContext) -> None:
        s = ctx.settings
        self.ctx = ctx
        self.mock = s.use_mock_kma
        self.thresholds = RainThresholds()
        self.kma = KmaClient(s.kma_api_key, s.kma_base_url, s.timeout_weather_s)
        self._mock_values: dict[str, Rainfall] = {}
        self._last_level: dict[str, AlertLevel] = {}

    def set_mock(self, site_id: str, r: Rainfall) -> None:
        self._mock_values[site_id] = r.model_copy(update={"mock": True, "source": "MOCK"})

    def _ts(self, site_id: str) -> list[tuple[Any, float]]:
        return self.ctx.store.timeseries[f"rain:{site_id}"]

    async def rainfall(self, site: Site) -> Rainfall:
        if self.mock:
            return self._mock_values.get(
                site.site_id, Rainfall(hourly_mm=0.0, cumulative_24h_mm=0.0, forecast_6h_mm=0.0, source="MOCK", mock=True)
            )
        now = utcnow()
        lat, lon = site.centroid_wgs84.y, site.centroid_wgs84.x
        hourly, f6 = await asyncio.gather(self.kma.hourly_observed_mm(lat, lon, now), self.kma.forecast_6h_mm(lat, lon, now))
        ts = self._ts(site.site_id)
        ts.append((now, hourly))
        cutoff = now - timedelta(hours=24)
        ts[:] = [(t, v) for t, v in ts if t >= cutoff]
        # 폴링 주기 보정: 1시간 단위로 묶어 누적 (중복 합산 방지)
        per_hour: dict[str, float] = {}
        for t, v in ts:
            per_hour[t.strftime("%Y%m%d%H")] = v
        return Rainfall(hourly_mm=hourly, cumulative_24h_mm=round(sum(per_hour.values()), 1), forecast_6h_mm=f6)

    async def evaluate(self, site: Site, publish: bool = True) -> RainAlert:
        r = await self.rainfall(site)
        level = classify(r, self.thresholds)
        alert = RainAlert(
            site_id=site.site_id, alert_level=level, rainfall=r,
            risk=site_rain_risk(level, site.construction), recommended_actions=ACTIONS[level],
        )
        prev = self._last_level.get(site.site_id)
        self._last_level[site.site_id] = level
        if publish and (level != AlertLevel.GREEN or (prev not in (None, AlertLevel.GREEN))) and level != prev:
            await self.ctx.bus.publish(Event("rain.alert", site.site_id, alert.model_dump(mode="json")))
        return alert


class WeatherModule(FeatureModule):
    name = "weather"
    title = "강우 연계 실시간 위험 알림 (기상청)"
    depends = ("sites",)

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["rain"] = RainService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/sites/{site_id}/rain", tags=["weather"])
        svc: RainService = ctx.services["rain"]

        @r.get("/alerts", response_model=RainAlert)
        async def alerts(site_id: str) -> RainAlert:
            try:
                return await svc.evaluate(get_site_or_404(ctx, site_id))
            except HTTPException:
                raise
            except Exception as e:  # noqa: BLE001 - 외부 API 장애
                raise HTTPException(502, f"기상 데이터 조회 실패: {e}") from e

        @r.put("/mock", response_model=RainAlert, summary="(개발·시연) 강우값 주입")
        async def put_mock(site_id: str, rain: Rainfall) -> RainAlert:
            site = get_site_or_404(ctx, site_id)
            if not svc.mock:
                raise HTTPException(409, "KMA 키가 설정되어 있어 mock 주입이 비활성화되었습니다.")
            svc.set_mock(site_id, rain)
            return await svc.evaluate(site)

        return r

    async def startup(self, ctx: PlatformContext) -> None:
        period = ctx.settings.rain_poll_seconds
        if period <= 0 or ctx.settings.use_mock_kma:
            return

        async def loop() -> None:
            svc: RainService = ctx.services["rain"]
            while True:
                for site in ctx.store.repo("sites").list():
                    try:
                        await svc.evaluate(site)
                    except Exception as e:  # noqa: BLE001
                        log.warning("rain poll failed %s: %s", site.site_id, e)
                await asyncio.sleep(period)

        self._task = asyncio.create_task(loop())

    async def shutdown(self, ctx: PlatformContext) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"rain_alert": ctx.services["rain"].evaluate}


MODULE = WeatherModule()
