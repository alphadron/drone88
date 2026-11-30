"""현장 계측(IoT) 연동 모듈 (monitoring).

수집 경로: HTTP(본 API) · MQTT/LoRaWAN 게이트웨이 → 본 API 로 전달.
임계치 규칙: threshold 의 ``warning_<X>`` / ``action_<X>`` 는 value 키가 ``X`` 이거나
``_X`` 로 끝나는 항목에 적용된다. (예: warning_mm → displacement_mm)
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from geosafe.core.events import Event
from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import SensorEvaluation, SensorReading
from geosafe.modules.sites import get_site_or_404

SENSOR_LABEL = {
    "INCLINOMETER": "사면 변위", "PIEZOMETER": "지하수위", "SETTLEMENT": "지표 침하",
    "RAIN_GAUGE": "현장 강우", "STRAIN": "흙막이 변형", "TILT": "인접구조물 기울기",
}

ACTIONS = {
    "WARNING": ["해당 구간 출입통제", "지반기술자 현장 확인 요청", "배수·비닐보양 상태 점검", "측정 주기 단축"],
    "ACTION": ["해당 구간 작업중지 및 인원 대피", "안전관리자·감리 즉시 보고", "응급 보강(압성토·배수) 검토",
               "연속 계측(10분 이하) 전환"],
}


def _applies(metric: str, value_key: str) -> bool:
    return value_key == metric or value_key.endswith("_" + metric)


def evaluate(reading: SensorReading) -> SensorEvaluation:
    level = "NORMAL"
    exceeded: dict[str, float] = {}
    for tk, tv in reading.threshold.items():
        stage, _, metric = tk.partition("_")
        if stage not in ("warning", "action") or not metric:
            continue
        for vk, vv in reading.value.items():
            if _applies(metric, vk) and abs(vv) >= tv:
                exceeded[f"{vk}>={tk}"] = vv
                if stage == "action":
                    level = "ACTION"
                elif level == "NORMAL":
                    level = "WARNING"
    label = SENSOR_LABEL.get(reading.sensor_type, reading.sensor_type)
    if level == "NORMAL":
        return SensorEvaluation(status="NORMAL", alert_level="NORMAL", message=f"{label} 정상 범위", next_measurement_minutes=60)
    stage_ko = "관리(조치)" if level == "ACTION" else "경고"
    return SensorEvaluation(
        status="ALERT", alert_level=level, message=f"{label}가 {stage_ko} 임계치를 초과했습니다.",
        exceeded=exceeded, actions=ACTIONS[level], next_measurement_minutes=10 if level == "ACTION" else 30,
    )


class MonitoringService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx

    async def ingest(self, site_id: str, reading: SensorReading) -> SensorEvaluation:
        ev = evaluate(reading)
        self.ctx.store.timeseries[f"sensor:{site_id}:{reading.sensor_id}"].append(reading)
        if ev.status == "ALERT":
            await self.ctx.bus.publish(Event("sensor.alert", site_id, {
                "sensor_id": reading.sensor_id, "sensor_type": reading.sensor_type,
                "reading": reading.model_dump(mode="json"), "evaluation": ev.model_dump(mode="json"),
            }))
        return ev

    def latest(self, site_id: str) -> list[SensorReading]:
        prefix = f"sensor:{site_id}:"
        return [v[-1] for k, v in self.ctx.store.timeseries.items() if k.startswith(prefix) and v]


class MonitoringModule(FeatureModule):
    name = "monitoring"
    title = "현장 계측 연동·임계치 알림"
    depends = ("sites",)

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["monitoring"] = MonitoringService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/sites/{site_id}/monitoring", tags=["monitoring"])
        svc: MonitoringService = ctx.services["monitoring"]

        @r.post("", response_model=SensorEvaluation)
        async def ingest(site_id: str, reading: SensorReading) -> SensorEvaluation:
            get_site_or_404(ctx, site_id)
            return await svc.ingest(site_id, reading)

        @r.get("/latest", response_model=list[SensorReading])
        def latest(site_id: str) -> list[SensorReading]:
            get_site_or_404(ctx, site_id)
            return svc.latest(site_id)

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"latest_sensors": ctx.services["monitoring"].latest}


MODULE = MonitoringModule()
