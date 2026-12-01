"""현장 사진 암석 판별 모듈 (rockid) — 전수조사 C30(YOLOv5, 6종 mAP 0.81) 이식.

* ``POST /api/v1/rockid/classify`` — 노두·코어·굴착면 사진 → 암종 후보(상위 3), 절대좌표, 지질도 대조
* ``POST /api/v1/rockid/feedback`` — 사용자가 확정한 암종 → 반자동 모델 즉시 학습 + YOLO 학습셋 저장
* ``GET  /api/v1/rockid/dataset``  — 누적 학습 데이터 현황 (YOLO 재학습·KIGAM 데이터셋 결합용)

학습 가중치가 없으면 반자동(baseline) 으로 동작하며, 확인 전 결과는 ``needs_confirmation=True`` 이다.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from shapely.geometry import Point

from geosafe.core.events import Event
from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import XY, Provenance, utcnow
from geosafe.ml.backends import BackendInfo
from geosafe.ml.imageio import ImageDecodeError, decode_image
from geosafe.modules.coords import crs as C

from .classifier import (CLASSES, KO, SEMI_AUTO, Detection, PrototypeKNN, RoboflowHosted, UltralyticsYolo, YoloOnnx,
                         rule_scores, softmax)
from .features import FEATURE_NAMES, features


class RockClassifyRequest(BaseModel):
    image_b64: str
    site_id: str | None = None
    position: XY | None = Field(None, description="촬영 지점. 없으면 EXIF GPS")
    context: str = Field("outcrop", description="outcrop | core | excavation")
    confidence: float = Field(0.25, gt=0, lt=1)


class RockResult(BaseModel):
    result_id: str
    site_id: str | None
    backend: dict[str, Any]
    top: dict[str, Any]
    candidates: list[dict[str, Any]]
    detections: list[dict[str, Any]]
    needs_confirmation: bool
    features: dict[str, float]
    position_internal: XY | None = None
    position_wgs84: XY | None = None
    geology_check: dict[str, Any] | None = None
    confirmed_label: str | None = None
    confirmed_label_ko: str | None = None
    provenance: Provenance


class RockFeedback(BaseModel):
    result_id: str
    label: str = Field(..., description=f"{', '.join(CLASSES)} 또는 한글명")


class RockIdService:
    def __init__(self, ctx: PlatformContext) -> None:
        self.ctx = ctx
        self.knn = PrototypeKNN()
        self.learned = YoloOnnx.load() or UltralyticsYolo.load() or RoboflowHosted.load()
        self.data_dir = pathlib.Path(os.environ.get("GEOSAFE_DATA_DIR", "data")) / "rockid"
        self._images: dict[str, bytes] = {}

    def backend_info(self) -> dict[str, Any]:
        return (self.learned.info if self.learned else SEMI_AUTO).as_dict()

    def _position(self, req: RockClassifyRequest, tag) -> tuple[XY | None, XY | None]:  # type: ignore[no-untyped-def]
        internal = self.ctx.settings.internal_crs
        if req.position is not None:
            x, y = C.transform_point(req.position.x, req.position.y, req.position.crs, internal)
        elif tag is not None:
            x, y = C.transform_point(tag.lon, tag.lat, "EPSG:4326", internal)
        else:
            return None, None
        lon, lat = C.transform_point(x, y, internal, "EPSG:4326")
        return XY(x=round(x, 3), y=round(y, 3), crs=internal), XY(x=round(lon, 8), y=round(lat, 8), crs="EPSG:4326")

    def _geology_check(self, site_id: str | None, pos: XY | None, cls: str) -> dict[str, Any] | None:
        if not site_id or pos is None:
            return None
        geo = self.ctx.store.repo("geology").get(site_id)
        if geo is None:
            return {"status": "지질자료 미조회"}
        pt = Point(pos.x, pos.y)
        for f in geo.features:
            if f.lithology and C.geojson_to_shape(f.geometry.model_dump()).contains(pt):
                agrees = KO.get(cls) == f.lithology
                return {"map_lithology": f.lithology, "predicted": KO.get(cls, cls), "agrees": agrees,
                        "source": f.source_system,
                        "note": "일치" if agrees else "지질도와 불일치 — 노두 재확인 또는 지질도 축척(1:5만) 한계 검토"}
        return {"status": "지점이 지질 폴리곤 밖"}

    async def classify(self, req: RockClassifyRequest) -> RockResult:
        rgb, tag = decode_image(req.image_b64, max_side=1600)
        h, w = rgb.shape[:2]
        f = features(rgb)
        dets: list[Detection] = []
        info = SEMI_AUTO
        if self.learned is not None:
            try:
                dets = self.learned.detect(rgb, req.confidence)
                info = self.learned.info
            except Exception as e:  # noqa: BLE001
                dets, info = [], BackendInfo(SEMI_AUTO.name, "baseline", SEMI_AUTO.model_version,
                                                     f"학습모델 오류로 반자동 전환: {e}")
        if dets:
            area = {c: 0.0 for c in CLASSES}
            for d in dets:
                area[d.cls] = area.get(d.cls, 0.0) + d.confidence * (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])
            tot = sum(area.values()) or 1.0
            proba = {c: v / tot for c, v in area.items()}
        else:
            proba = softmax(rule_scores(f))
            if self.knn.ready:
                kp = self.knn.proba(f)
                wk = min(0.85, len(self.knn.y) / 40)
                proba = {c: (1 - wk) * proba[c] + wk * kp.get(c, 0.0) for c in CLASSES}
                info = BackendInfo(SEMI_AUTO.name, "baseline", SEMI_AUTO.model_version,
                                           f"확인 라벨 {len(self.knn.y)}건 kNN 가중 {wk:.2f}")
            dets = [Detection(max(proba, key=proba.get), max(proba.values()), [0, 0, w, h])]
        ranked = sorted(proba.items(), key=lambda kv: -kv[1])[:3]
        cands = [{"class": c, "class_ko": KO.get(c, c), "probability": round(p, 3)} for c, p in ranked]
        top = cands[0]
        needs = info.kind == "baseline" or top["probability"] < 0.6
        pos_i, pos_w = self._position(req, tag)
        rid = self.ctx.store.next_id("ROCK", utcnow().year)
        res = RockResult(
            result_id=rid, site_id=req.site_id, backend=info.as_dict(), top=top, candidates=cands,
            detections=[d.as_dict() for d in dets], needs_confirmation=needs,
            features={k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, f)},
            position_internal=pos_i, position_wgs84=pos_w,
            geology_check=self._geology_check(req.site_id, pos_i, top["class"]),
            provenance=Provenance(sources=[f"현장 사진 ({req.context})"], model_version=info.model_version,
                                  assumptions=["C30 기준 6종(역암·사암·이암·현무암·화강암·편마암) 분류 체계",
                                               "화강암↔편마암, 사암↔이암 혼동 가능(C30 보고) — 다중 시점 촬영 권장"],
                                  confidence="low" if needs else "medium"),
        )
        self.ctx.store.repo("rock_results").put(rid, res)
        self.ctx.store.repo("rock_features").put(rid, f)
        self._images[rid] = req.image_b64.encode() if len(req.image_b64) < 8_000_000 else b""
        if req.site_id:
            lst = self.ctx.store.repo("rockid_site").get(req.site_id) or []
            self.ctx.store.repo("rockid_site").put(req.site_id, lst + [rid])
            await self.ctx.bus.publish(Event("ai.rockid", req.site_id, {"result_id": rid, "top": top["class_ko"],
                                                                         "needs_confirmation": needs}))
        return res

    def feedback(self, fb: RockFeedback) -> dict[str, Any]:
        label = {v: k for k, v in KO.items()}.get(fb.label, fb.label)
        if label not in CLASSES:
            raise ValueError(f"알 수 없는 암종: {fb.label}")
        res: RockResult | None = self.ctx.store.repo("rock_results").get(fb.result_id)
        if res is None:
            raise LookupError(fb.result_id)
        self.knn.add(self.ctx.store.repo("rock_features").get(fb.result_id), label)
        res.confirmed_label, res.confirmed_label_ko = label, KO[label]
        res.needs_confirmation = False
        saved = self._save_yolo(fb.result_id, label)
        return {"result_id": fb.result_id, "label": label, "label_ko": KO[label], "knn_samples": len(self.knn.y),
                "knn_active": self.knn.ready, "saved_to": saved}

    def _save_yolo(self, rid: str, label: str) -> str | None:
        """확정 라벨을 YOLO 형식(영상 전체 bbox) 으로 저장 → KIGAM 데이터셋과 합쳐 재학습."""
        raw = self._images.get(rid)
        if not raw:
            return None
        import base64

        try:
            (self.data_dir / "images").mkdir(parents=True, exist_ok=True)
            (self.data_dir / "labels").mkdir(parents=True, exist_ok=True)
            s = raw.decode()
            s = s.split(",", 1)[1] if s.startswith("data:") else s
            (self.data_dir / "images" / f"{rid}.jpg").write_bytes(base64.b64decode(s))
            (self.data_dir / "labels" / f"{rid}.txt").write_text(f"{CLASSES.index(label)} 0.5 0.5 1.0 1.0\n")
            (self.data_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n")
        except OSError:
            return None
        return str(self.data_dir)

    def dataset_status(self) -> dict[str, Any]:
        counts = {c: self.knn.y.count(c) for c in CLASSES}
        return {"confirmed": len(self.knn.y), "per_class": counts, "knn_active": self.knn.ready,
                "data_dir": str(self.data_dir), "backend": self.backend_info(),
                "next_step": "클래스별 100장 이상 확보 시 YOLO 재학습(tools/train_rockid_yolo.md) → models/rockid_yolo.onnx 배치"}


class RockIdModule(FeatureModule):
    name = "rockid"
    title = "현장 사진 암석 판별 (C30 YOLO 이식, 반자동)"
    version = "0.1.0"
    depends = ("coords",)

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["rockid"] = RockIdService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(prefix="/api/v1/rockid", tags=["rockid (AI)"])
        svc: RockIdService = ctx.services["rockid"]

        @r.post("/classify", response_model=RockResult)
        async def classify(req: RockClassifyRequest) -> RockResult:
            try:
                return await svc.classify(req)
            except ImageDecodeError as e:
                raise HTTPException(400, str(e)) from e

        @r.post("/feedback")
        def feedback(fb: RockFeedback) -> dict[str, Any]:
            try:
                return svc.feedback(fb)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            except LookupError:
                raise HTTPException(404, "판별 결과를 찾을 수 없습니다.") from None

        @r.get("/dataset")
        def dataset() -> dict[str, Any]:
            return svc.dataset_status()

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        s = ctx.services["rockid"]
        return {"classify_rock": s.classify, "confirm_rock": s.feedback}


MODULE = RockIdModule()
