"""운영·발전 Agent — 실시간 감시, 월간 유사 플랫폼 모니터링, 주간 R&D 회의 안건.

``MarketWatchAgent`` 와 ``RnDAgendaAgent`` 는 프로젝트 운영 지침
(매월 1일 정기 보고, 주간회의 Agenda) 을 코드로 고정한 뼈대다. 외부 웹 조사는
``fetcher`` (주입형) 로 분리했으며, 기본 구현은 조사 대상 목록과 보고 양식만 생성한다.
"""

from __future__ import annotations

from datetime import date
from typing import Awaitable, Callable

from geosafe.core.schemas import AlertLevel, utcnow

from .base import Agent, AgentResult, AgentStep, AgentTask

#: 세계 유사 플랫폼 감시 목록 (정기 보고 대상)
WATCHLIST: list[dict[str, str]] = [
    {"name": "국토지반정보 포털 (국토교통부)", "region": "KR", "focus": "시추·지반정보 DB, 지반정보 3D"},
    {"name": "지하안전정보시스템 JIS (국토안전관리원)", "region": "KR", "focus": "지하안전평가·지반침하 이력"},
    {"name": "BGS GeoIndex / Geology Viewer", "region": "UK", "focus": "지질도·시추공 열람, OGC 서비스"},
    {"name": "USGS NGMDB / Landslide Hazards", "region": "US", "focus": "지질도 DB, 산사태 위험·강우 임계"},
    {"name": "GSJ 지질도 Navi / 지반정보 (AIST)", "region": "JP", "focus": "심리스 지질도 API, 지반 리스크"},
    {"name": "Geoscience Australia Portal", "region": "AU", "focus": "지질·지구물리 오픈데이터"},
    {"name": "Bentley OpenGround / Seequent Leapfrog", "region": "GLOBAL", "focus": "상용 지반조사 데이터관리·3D 지반모델"},
    {"name": "Keynetix HoleBASE / BGS AGS", "region": "GLOBAL", "focus": "보링 데이터 표준(AGS)·클라우드 관리"},
]


class RainWatchAgent(Agent):
    name = "rain_watch"
    title = "강우 실시간 감시 Agent"
    description = "등록된 전체 대지의 강우 경보를 일괄 평가하고 ORANGE 이상 대지를 보고"
    uses = ("rain",)
    schedule = "*/10 * * * *"

    async def run(self, task: AgentTask) -> AgentResult:
        if not self.ctx.has("rain"):
            return AgentResult(agent=self.name, ok=False, summary="weather 모듈 비활성")
        rows, steps = [], []
        for site in self.ctx.store.repo("sites").list():
            a = await self.ctx.service("rain").evaluate(site)
            rows.append({"site_id": site.site_id, "level": a.alert_level.value, "hourly_mm": a.rainfall.hourly_mm})
            steps.append(AgentStep(tool="rain_alert", status="ok", detail=f"{site.site_id}:{a.alert_level.value}"))
        hot = [r for r in rows if r["level"] in (AlertLevel.ORANGE.value, AlertLevel.RED.value)]
        return AgentResult(agent=self.name, ok=True, summary=f"{len(rows)}개 대지 중 {len(hot)}개 ORANGE 이상",
                           outputs={"sites": rows, "attention": hot}, steps=steps, finished_at=utcnow())


Fetcher = Callable[[dict[str, str]], Awaitable[str]]


class MarketWatchAgent(Agent):
    name = "market_watch"
    title = "세계 유사 플랫폼 모니터링 Agent (월간)"
    description = "국내외 유사 지반·지질 플랫폼 동향을 조사하여 매월 1일 요약 보고서 작성"
    schedule = "0 9 1 * *"  # 매월 1일 09:00 KST

    def __init__(self, ctx, llm=None, fetcher: Fetcher | None = None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(ctx, llm)
        self.fetcher = fetcher

    async def run(self, task: AgentTask) -> AgentResult:
        month = task.params.get("month") or date.today().strftime("%Y-%m")
        lines = [f"# 유사 플랫폼 동향 월간 보고 ({month})", "", "| 플랫폼 | 지역 | 관심 분야 | 이번 달 변화 | 시사점 |",
                 "|---|---|---|---|---|"]
        steps = []
        for w in WATCHLIST:
            note = "조사 필요"
            if self.fetcher:
                try:
                    note = (await self.fetcher(w)).replace("\n", " ")[:300]
                    steps.append(AgentStep(tool="fetch", status="ok", detail=w["name"]))
                except Exception as e:  # noqa: BLE001
                    steps.append(AgentStep(tool="fetch", status="error", detail=f"{w['name']}: {e}"))
            lines.append(f"| {w['name']} | {w['region']} | {w['focus']} | {note} | |")
        lines += ["", "## 우리 플랫폼 반영 제안", "- (조사 결과 기반으로 작성)"]
        return AgentResult(agent=self.name, ok=True, summary=f"{month} 월간 모니터링 보고 양식 생성 ({len(WATCHLIST)}개 대상)",
                           outputs={"report_markdown": "\n".join(lines), "watchlist": WATCHLIST}, steps=steps,
                           finished_at=utcnow())


class RnDAgendaAgent(Agent):
    def _ai_items(self) -> list[str]:
        """AI 모듈 상태 — 학습 가중치 미배치, 반자동 확인 대기, 학습데이터 누적 현황."""
        from geosafe.ml.backends import find_weights, model_dir

        items: list[str] = []
        need = {"joints": ("joints_seg.onnx", "절리선 분할(C31) 학습모델"),
                "landslide": ("landslide_unet.onnx", "산사태 U-Net(G12) 학습모델"),
                "rockid": ("rockid_yolo.onnx", "암석 YOLO(C30) 학습모델")}
        missing = [label for m, (f, label) in need.items() if m in self.ctx.modules and find_weights(f) is None]
        if missing:
            items.append(f"AI 학습 가중치 미배치(GEOSAFE_MODEL_DIR={model_dir().name}/): {', '.join(missing)} — 현재 baseline 동작, 학습데이터·일정 논의")
        if "rockid" in self.ctx.modules:
            st = self.ctx.service("rockid").dataset_status()
            pending = sum(1 for r in self.ctx.store.repo("rock_results").list() if r.needs_confirmation)
            items.append(f"암석 판별 확인 대기 {pending}건 · 확정 라벨 누적 {st['confirmed']}건 (KIGAM 암석 사진 DOI 데이터셋 신청 여부)")
        return items


    name = "rnd_agenda"
    title = "R&D 주간회의 안건 Agent"
    description = "플랫폼 상태(미확정 연동, mock 사용, 비활성 모듈 등)를 점검해 주간회의 Agenda 를 자동 작성"
    schedule = "0 9 * * 1"  # 매주 월요일 09:00 KST

    async def run(self, task: AgentTask) -> AgentResult:
        s = self.ctx.settings
        items: list[str] = []
        if s.use_mock_kigam:
            items.append("KIGAM 오픈API 인증키 발급·환경변수 등록 (현재 mock 지질자료로 동작)")
        try:
            from geosafe.modules.kigam.layers import DATASETS

            unconfirmed = [d.dataset_id for d in DATASETS.values() if not d.confirmed]
        except ImportError:
            unconfirmed = []
        if unconfirmed:
            items.append(f"KIGAM 레이어명·속성필드 확정 필요: {', '.join(unconfirmed)}")
        if s.use_mock_kma:
            items.append("기상청 단기예보 API serviceKey 발급 (실시간 강우 알림 활성화)")
        from geosafe.core.config import DEFAULT_MODULES

        off = [m for m in DEFAULT_MODULES if m not in self.ctx.modules]
        if off:
            items.append(f"비활성 모듈 검토: {', '.join(off)}")
        items += self._ai_items()
        items += [
            "리스크 가중치 보정용 현장 보링·계측 데이터 확보 계획",
            "PostGIS·시계열 DB 전환 일정 (현재 in-memory 저장소)",
            "드론 DSM·정사영상 실데이터 연계 (landslide DEM 입력·joints 정사영상 georef) 시범 현장 선정",
        ]
        md = "\n".join([f"# 주간회의 Agenda ({date.today().isoformat()})", ""] + [f"{i}. {t}" for i, t in enumerate(items, 1)])
        return AgentResult(agent=self.name, ok=True, summary=f"안건 {len(items)}건", outputs={"agenda_markdown": md,
                           "items": items}, steps=[AgentStep(tool="platform_status", status="ok")], finished_at=utcnow())
