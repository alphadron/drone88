"""현장 AI 판독 Agent — 전수조사 즉시 활용 4건(G12·C31·C30·C21) 을 한 번에 실행하고 결과를 리스크에 반영.

입력 (task.params, 모두 선택)
* ``landslide``  : LandslideRequest 필드 (DEM·강우·토층 정수)
* ``joint_images``: [{"image_b64", "label", "georef", "face", ...}] — 드론 사면 촬영 사진
* ``kinematics`` : {"face": {...}, "joints": [...], "friction_deg", "rmr_basic"} — 없고 face+사진이 있으면
                   추출된 방향군을 사용하지 않음(2D 트레이스로는 절리면 방향 확정 불가 → 점군 plane-fit 권고)
* ``rock_images``: [{"image_b64", "position", "context"}]
* ``boreholes``  : geoprops ImputeRequest.boreholes
"""

from __future__ import annotations

from typing import Any

from geosafe.core.schemas import RiskRequest, utcnow

from .base import Agent, AgentResult, AgentStep, AgentTask


class GeotechAIAgent(Agent):
    name = "geotech_ai"
    title = "현장 AI 판독 Agent"
    description = ("사면 취약성(U-Net/가중지수+강우 FS) → 절리 추출·운동학 → 암석 판별 → 결측 물성 추정 → "
                   "리스크 재평가를 순차 실행하고 확인이 필요한 항목을 정리")
    uses = ("sites", "landslide", "joints", "rockid", "geoprops", "risk")

    async def run(self, task: AgentTask) -> AgentResult:
        if not task.site_id:
            return AgentResult(agent=self.name, ok=False, summary="site_id 가 필요합니다.")
        site = self.ctx.service("sites").get(task.site_id)
        p = task.params
        steps: list[AgentStep] = []
        out: dict[str, Any] = {}
        review: list[str] = []

        async def step(tool: str, svc: str, fn) -> None:  # type: ignore[no-untyped-def]
            if not self.ctx.has(svc):
                steps.append(AgentStep(tool=tool, status="skipped", detail=f"{svc} 모듈 비활성"))
                return
            try:
                detail = await fn(self.ctx.service(svc))
                steps.append(AgentStep(tool=tool, status="ok", detail=detail or ""))
            except Exception as e:  # noqa: BLE001
                steps.append(AgentStep(tool=tool, status="error", detail=str(e)))

        async def landslide(svc) -> str:  # type: ignore[no-untyped-def]
            from geosafe.modules.landslide import LandslideRequest

            r = await svc.analyze(site, LandslideRequest(**p.get("landslide", {})))
            out["landslide"] = {"site_mean": r.site_mean, "min_fs": r.min_fs_site, "hotspots": len(r.hotspots),
                                "backend": r.backend["name"]}
            if "mock" in r.dem_source:
                review.append("사면 취약성: 합성 DEM 사용 — 드론 DSM(ESRI ASCII) 업로드 후 재분석")
            if r.min_fs_site < 1.2:
                review.append(f"사면 취약성: 대지 내 최소 FS {r.min_fs_site:.2f} — 강우 시 사면 보호·배수 대책 검토")
            return f"평균 {r.site_mean:.2f}, FSmin {r.min_fs_site:.2f}"

        async def joints(svc) -> str:  # type: ignore[no-untyped-def]
            from geosafe.modules.joints import JointExtractRequest, KinematicsRequest

            n = 0
            for img in p.get("joint_images", []):
                s = await svc.extract(JointExtractRequest(site_id=site.site_id, return_overlay=True, **img))
                n += s.trace_count
                out.setdefault("joint_surveys", []).append({"survey_id": s.survey_id, "traces": s.trace_count,
                                                            "sets": len(s.sets), "rqd": s.rqd_priest_hudson})
            kin = p.get("kinematics")
            if kin:
                k = await svc.kinematics(KinematicsRequest(site_id=site.site_id, **kin))
                out["kinematics"] = {"critical": k.critical_modes, "hazard_index": k.hazard_index}
                if k.critical_modes:
                    review.append(f"절리 운동학: {', '.join(k.critical_modes)} — 한계평형해석·보강 검토")
            elif p.get("joint_images"):
                review.append("절리 방향(경사/경사방향) 미입력 — 드론 점군 plane-fit 또는 클리노미터 측정 후 운동학 해석")
            return f"트레이스 {n}개" + (", 운동학 판정" if kin else "")

        async def rockid(svc) -> str:  # type: ignore[no-untyped-def]
            from geosafe.modules.rockid import RockClassifyRequest

            res = []
            for img in p.get("rock_images", []):
                r = await svc.classify(RockClassifyRequest(site_id=site.site_id, **img))
                res.append({"result_id": r.result_id, "top": r.top["class_ko"], "p": r.top["probability"],
                            "needs_confirmation": r.needs_confirmation})
                if r.needs_confirmation:
                    review.append(f"암석 판별 {r.result_id}: '{r.top['class_ko']}' 후보 — 현장 확인 후 /rockid/feedback 으로 확정")
                if r.geology_check and r.geology_check.get("agrees") is False:
                    review.append(f"암석 판별 {r.result_id}: 지질도({r.geology_check['map_lithology']})와 불일치")
            out["rocks"] = res
            return f"{len(res)}장"

        async def geoprops(svc) -> str:  # type: ignore[no-untyped-def]
            from geosafe.modules.geoprops import ImputeRequest

            r = await svc.impute(site, ImputeRequest(boreholes=p.get("boreholes", [])))
            out["geoprops"] = {"site_class": r.governing_site_class, "recommendations": len(r.recommendations),
                               "cv": {t["target"]: t.get("cv") for t in r.targets}}
            if "mock" in r.data_source:
                review.append("지반물성: 합성 시추자료 사용 — 실제 시추주상도(N값·Vs) 입력 필요")
            return f"지반분류 {r.governing_site_class}, 추가 시추 {len(r.recommendations)}곳"

        async def risk(svc) -> str:  # type: ignore[no-untyped-def]
            r = await svc.analyze(site, RiskRequest(**p.get("risk", {})))
            out["risk"] = {"overall": r.overall_risk.value, "score": r.risk_score}
            return f"{r.overall_risk.value} {r.risk_score}"

        await step("landslide", "landslide", landslide)
        await step("joints", "joints", joints)
        await step("rockid", "rockid", rockid)
        await step("geoprops", "geoprops", geoprops)
        await step("risk", "risk", risk)
        out["review_items"] = review
        summary = self.llm.complete(
            "당신은 지반공학 보조 엔지니어입니다. AI 판독 결과를 3문장 이내 한국어로 요약하고 확인 필요 사항을 강조하세요.",
            f"{site.project_name}: 사면 취약성 {out.get('landslide', {}).get('site_mean', '-')}, "
            f"운동학 {', '.join(out.get('kinematics', {}).get('critical', [])) or '-'}, "
            f"지반분류 {out.get('geoprops', {}).get('site_class', '-')}, 종합위험 {out.get('risk', {}).get('overall', '-')}. "
            f"확인 필요 {len(review)}건.",
        )
        ok = all(s.status != "error" for s in steps)
        return AgentResult(agent=self.name, ok=ok, summary=summary, outputs=out, steps=steps, finished_at=utcnow())
