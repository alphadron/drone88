"""암반 절리 자동 추출·사면 운동학 해석 모듈 (joints).

전수조사 C31(R-DoGAN 절리선 분할, IoU 0.453) 기법을 플랫폼 기능으로 이식한 모듈.

* ``POST /api/v1/joints/extract``     — 암반 사진(드론·현장) → 절리 트레이스·방향군·간격·P21·RQD 추정 + 오버레이
* ``POST /api/v1/joints/kinematics``  — 사면·절리 방향 → 평면/쐐기/전도 판정, SMR, 평사투영 SVG
* ``POST /api/v1/joints/plane-fit``   — 드론 점군에서 고른 절리면 점들(EPSG:5186+표고) → 경사/경사방향
* 대지(site_id)를 주면 결과가 저장되어 리스크·지도·보고서·Agent 가 함께 사용한다.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from geosafe.core.events import Event
from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import XY, Provenance, utcnow
from geosafe.ml.imageio import ImageDecodeError, decode_image, encode_b64, to_gray
from geosafe.modules.coords import crs as C

from . import geometry as G
from . import kinematics as K
from .extract import ExtractParams, extract


# ── 스키마 ────────────────────────────────────────────────────────
class ImageGeoref(BaseModel):
    """영상 절대좌표 정보.

    * ``ortho`` : 정사영상(평면) — 좌상단 (x0, y0), 지상해상도 gsd_m, 영상 위쪽 방위각 rotation_deg
    * ``face``  : 사면 정면 촬영 — gsd_m(사면상 m/px), 사면 방향은 ``face`` 로 별도 입력
    """

    mode: Literal["ortho", "face"] = "face"
    gsd_m: float | None = Field(None, gt=0, description="m/px (드론: 촬영고도·센서로 산출)")
    x0: float | None = None
    y0: float | None = None
    crs: str = "EPSG:5186"
    rotation_deg: float = 0.0
    camera: XY | None = Field(None, description="촬영 위치. 없으면 EXIF GPS 사용")


class Orientation(BaseModel):
    dip: float = Field(..., ge=0, le=90)
    dip_dir: float = Field(..., ge=0, lt=360)
    name: str = ""


class JointExtractRequest(BaseModel):
    image_b64: str
    site_id: str | None = None
    label: str = ""
    georef: ImageGeoref | None = None
    face: Orientation | None = Field(None, description="사면(촬영면) 경사/경사방향")
    sensitivity: float = Field(1.0, gt=0.2, le=3.0)
    min_trace_px: int = Field(25, ge=5)
    return_overlay: bool = True


class JointSetOut(BaseModel):
    set_id: str
    image_angle_deg: float
    count: int
    mean_trace_m: float | None
    spacing_m: float | None
    spacing_px: float | None
    strike_deg: float | None = None  # ortho
    trace_trend_deg: float | None = None  # face
    trace_plunge_deg: float | None = None


class JointSurvey(BaseModel):
    survey_id: str
    site_id: str | None
    label: str
    image_size: list[int]
    backend: dict[str, Any]
    trace_count: int
    sets: list[JointSetOut]
    p21_per_m: float | None = Field(None, description="트레이스 밀도 (m/m²)")
    frequency_per_m: float | None = None
    jv: float | None = None
    rqd_priest_hudson: float | None = None
    rqd_palmstrom: float | None = None
    position_internal: XY | None = None
    position_wgs84: XY | None = None
    traces_geojson: dict[str, Any] | None = None
    traces_px: list[list[float]]
    overlay_png_b64: str | None = None
    notes: list[str] = Field(default_factory=list)
    provenance: Provenance


class KinematicsRequest(BaseModel):
    site_id: str | None = None
    face: Orientation
    joints: list[Orientation] = Field(..., min_length=1)
    friction_deg: float = Field(30.0, ge=5, le=60)
    lateral_limit_deg: float = 20.0
    rmr_basic: float | None = Field(None, ge=0, le=100)
    excavation: Literal["natural", "presplit", "smooth_blast", "mechanical", "deficient_blast"] = "mechanical"


F4 = {"natural": 15.0, "presplit": 10.0, "smooth_blast": 8.0, "mechanical": 0.0, "deficient_blast": -8.0}


class KinematicsResult(BaseModel):
    site_id: str | None
    face: Orientation
    friction_deg: float
    planar: list[dict[str, Any]]
    wedge: list[dict[str, Any]]
    toppling: list[dict[str, Any]]
    smr: list[dict[str, Any]]
    critical_modes: list[str]
    hazard_index: float = Field(..., description="0–1, 리스크 엔진 절토사면 요인으로 사용")
    stereonet_svg: str
    provenance: Provenance


class PlaneFitRequest(BaseModel):
    points: list[list[float]] = Field(..., min_length=3, description="[[x, y, z], ...] (m)")
    crs: str = "EPSG:5186"


SET_COLORS = [(230, 57, 70), (29, 120, 220), (46, 160, 67), (155, 89, 182)]


# ── 서비스 ────────────────────────────────────────────────────────
class JointService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx

    async def extract(self, req: JointExtractRequest) -> JointSurvey:
        rgb, tag = decode_image(req.image_b64, max_side=3000)
        ex = extract(to_gray(rgb), ExtractParams(sensitivity=req.sensitivity, min_trace_px=req.min_trace_px))
        h, w = rgb.shape[:2]
        segs = ex.segments
        sets = G.classify_sets(segs, (h, w))
        gsd = req.georef.gsd_m if req.georef else None
        area_m2 = h * w * gsd * gsd if gsd else None
        out_sets: list[JointSetOut] = []
        jv = 0.0
        for s in sets:
            o = JointSetOut(set_id=s.set_id, image_angle_deg=s.mean_angle_deg, count=s.count,
                            mean_trace_m=round(s.mean_trace_px * gsd, 3) if gsd else None,
                            spacing_px=round(s.spacing_px, 1) if s.spacing_px else None,
                            spacing_m=round(s.spacing_px * gsd, 3) if (gsd and s.spacing_px) else None)
            if req.georef and req.georef.mode == "ortho":
                o.strike_deg = round(G.plan_trace_to_strike(s.mean_angle_deg, req.georef.rotation_deg), 1)
            elif req.face:
                o.trace_trend_deg, o.trace_plunge_deg = (round(v, 1) for v in
                                                         G.face_trace_to_line(s.mean_angle_deg, req.face.dip, req.face.dip_dir))
            if o.spacing_m:
                jv += 1.0 / o.spacing_m
            out_sets.append(o)
        total_len_px = sum(sg.length for sg in segs)
        p21 = freq = rqd_ph = rqd_pm = None
        notes = list(ex.notes)
        if gsd:
            p21 = round(total_len_px * gsd / area_m2, 3)
            freq = round(jv, 2)  # 방향군 빈도 합 ≈ 대표 스캔라인 빈도
            rqd_ph = round(G.rqd_priest_hudson(freq), 1)
            rqd_pm = round(G.rqd_palmstrom(jv), 1)
        else:
            notes.append("지상해상도(gsd_m) 미입력 — 길이·간격·RQD 는 px 단위만 제공")

        pos_i = pos_w = None
        cam = req.georef.camera if req.georef else None
        if cam is not None:
            x, y = C.transform_point(cam.x, cam.y, cam.crs, self.ctx.settings.internal_crs)
        elif tag is not None:
            x, y = C.transform_point(tag.lon, tag.lat, "EPSG:4326", self.ctx.settings.internal_crs)
            notes.append(f"촬영 위치: EXIF GPS ({tag.lat:.6f}, {tag.lon:.6f})")
        elif req.georef and req.georef.mode == "ortho" and req.georef.x0 is not None:
            x, y = self._ortho_xy(req.georef, w / 2, h / 2)
        else:
            x = y = None
        if x is not None:
            pos_i = XY(x=round(x, 3), y=round(y, 3), crs=self.ctx.settings.internal_crs)
            lon, lat = C.transform_point(x, y, self.ctx.settings.internal_crs, "EPSG:4326")
            pos_w = XY(x=round(lon, 8), y=round(lat, 8), crs="EPSG:4326")

        gj = None
        if req.georef and req.georef.mode == "ortho" and req.georef.x0 is not None and gsd:
            gj = {"type": "FeatureCollection", "crs_note": req.georef.crs, "features": [
                {"type": "Feature", "properties": {"set": self._set_of(i, sets), "length_m": round(sg.length * gsd, 3)},
                 "geometry": {"type": "LineString", "coordinates": [list(self._ortho_xy(req.georef, sg.x1, sg.y1)),
                                                                    list(self._ortho_xy(req.georef, sg.x2, sg.y2))]}}
                for i, sg in enumerate(segs)]}

        survey = JointSurvey(
            survey_id=self.ctx.store.next_id("JOINT", utcnow().year), site_id=req.site_id, label=req.label,
            image_size=[w, h], backend=ex.backend.as_dict(), trace_count=len(segs), sets=out_sets,
            p21_per_m=p21, frequency_per_m=freq, jv=round(jv, 2) if gsd else None,
            rqd_priest_hudson=rqd_ph, rqd_palmstrom=rqd_pm, position_internal=pos_i, position_wgs84=pos_w,
            traces_geojson=gj, traces_px=[[round(v, 1) for v in (s.x1, s.y1, s.x2, s.y2)] for s in segs],
            overlay_png_b64=self.overlay(rgb, segs, sets) if req.return_overlay else None, notes=notes,
            provenance=Provenance(
                sources=["드론·현장 암반 사진"], model_version=ex.backend.model_version,
                assumptions=["2D 영상 트레이스 기반 — 실제 3D 방향은 점군 평면적합(plane-fit) 또는 현장 측정으로 확인",
                             "RQD 는 절리빈도 경험식(Priest–Hudson, Palmström) 추정치이며 시추코어 실측으로 대체"],
                confidence="low" if ex.backend.kind == "baseline" else "medium"),
        )
        if req.site_id:
            self._sites_check(req.site_id)
            lst = self.ctx.store.repo("joint_surveys").get(req.site_id) or []
            self.ctx.store.repo("joint_surveys").put(req.site_id, lst + [survey])
            await self.ctx.bus.publish(Event("ai.joints", req.site_id, {"survey_id": survey.survey_id,
                                                                         "traces": len(segs), "sets": len(out_sets)}))
        return survey

    @staticmethod
    def _set_of(i: int, sets: list[G.JointSet]) -> str:
        return next((s.set_id for s in sets if i in s.members), "-")

    @staticmethod
    def _ortho_xy(g: ImageGeoref, u: float, v: float) -> tuple[float, float]:
        r = np.radians(g.rotation_deg)
        right, up = np.array([np.cos(r), -np.sin(r)]), np.array([np.sin(r), np.cos(r)])
        p = np.array([g.x0, g.y0]) + g.gsd_m * (u * right - v * up)
        return round(float(p[0]), 3), round(float(p[1]), 3)

    def _sites_check(self, site_id: str) -> None:
        if self.ctx.has("sites"):
            self.ctx.service("sites").get(site_id)

    @staticmethod
    def overlay(rgb: np.ndarray, segs: list, sets: list[G.JointSet], max_side: int = 1200) -> str:
        im = Image.fromarray(rgb)
        sc = min(1.0, max_side / max(im.size))
        if sc < 1:
            im = im.resize((int(im.width * sc), int(im.height * sc)))
        dr = ImageDraw.Draw(im)
        for k, s in enumerate(sets):
            col = SET_COLORS[k % len(SET_COLORS)]
            for i in s.members:
                g = segs[i]
                dr.line([(g.x1 * sc, g.y1 * sc), (g.x2 * sc, g.y2 * sc)], fill=col, width=3)
        return encode_b64(np.asarray(im), "PNG")

    async def kinematics(self, req: KinematicsRequest) -> KinematicsResult:
        face = K.Plane(req.face.dip, req.face.dip_dir, req.face.name or "사면")
        js = [K.Plane(j.dip, j.dip_dir, j.name or f"J{i + 1}") for i, j in enumerate(req.joints)]
        r = K.analyze(face, js, req.friction_deg, req.lateral_limit_deg, req.rmr_basic, F4[req.excavation])
        # 위험지수: 가능 파괴모드 수 + SMR (있으면) 반영
        modes = {m.split("(")[0] for m in r.critical}
        idx = min(1.0, 0.45 * ("평면파괴" in modes) + 0.35 * ("쐐기파괴" in modes) + 0.25 * ("전도파괴" in modes))
        if r.smr:
            idx = max(idx, float(np.clip((60 - min(s["SMR"] for s in r.smr)) / 50, 0, 1)))
        res = KinematicsResult(
            site_id=req.site_id, face=req.face, friction_deg=req.friction_deg, planar=r.planar, wedge=r.wedge,
            toppling=r.toppling, smr=r.smr, critical_modes=r.critical, hazard_index=round(idx, 3),
            stereonet_svg=K.stereonet_svg(face, js, req.friction_deg, wedges=r.wedge),
            provenance=Provenance(sources=["절리 방향 입력(현장·점군)"], model_version="kinematics-0.1",
                                  assumptions=[f"마찰각 {req.friction_deg:g}°", f"측방한계 ±{req.lateral_limit_deg:g}°",
                                               "건조·무결 블록 가정 1차 운동학 판정"]),
        )
        if req.site_id:
            self._sites_check(req.site_id)
            self.ctx.store.repo("slope_kinematics").put(req.site_id, res)
            await self.ctx.bus.publish(Event("ai.kinematics", req.site_id, {"critical": r.critical,
                                                                             "hazard_index": res.hazard_index}))
        return res


class JointsModule(FeatureModule):
    name = "joints"
    title = "암반 절리 자동 추출·사면 운동학 해석 (C31 이식)"
    version = "0.1.0"
    depends = ("coords",)

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["joints"] = JointService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/joints", tags=["joints (AI)"])
        svc: JointService = ctx.services["joints"]

        @r.post("/extract", response_model=JointSurvey)
        async def extract_(req: JointExtractRequest) -> JointSurvey:
            try:
                return await svc.extract(req)
            except ImageDecodeError as e:
                raise HTTPException(400, str(e)) from e
            except LookupError as e:
                raise HTTPException(404, f"대지 없음: {e}") from e

        @r.post("/kinematics", response_model=KinematicsResult)
        async def kin(req: KinematicsRequest) -> KinematicsResult:
            try:
                return await svc.kinematics(req)
            except LookupError as e:
                raise HTTPException(404, f"대지 없음: {e}") from e

        @r.post("/plane-fit")
        def plane_fit(req: PlaneFitRequest) -> dict[str, Any]:
            pts = np.asarray(req.points, float)
            if pts.ndim != 2 or pts.shape[1] != 3:
                raise HTTPException(400, "points 는 [[x, y, z], ...] 형식이어야 합니다.")
            if not C.is_projected_metre(C.normalize_crs(req.crs)):
                raise HTTPException(400, "평면 적합은 미터 단위 투영좌표(예: EPSG:5186)로 입력하세요.")
            p, rms = K.fit_plane(pts)
            return {"dip": p.dip, "dip_dir": p.dip_dir, "rms_m": round(rms, 4), "n_points": len(pts), "crs": req.crs}

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        s = ctx.services["joints"]
        return {"extract_joints": s.extract, "slope_kinematics": s.kinematics}


MODULE = JointsModule()
