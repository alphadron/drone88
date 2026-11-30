"""KIGAM 지오빅데이터 오픈플랫폼 연동 모듈 (kigam)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response

from geosafe.core.registry import FeatureModule, PlatformContext
from geosafe.core.schemas import GeologyResult
from geosafe.modules.sites import get_site_or_404

from .client import KigamError
from .layers import DATASETS
from .service import GeologyService


class KigamModule(FeatureModule):
    name = "kigam"
    title = "KIGAM 지오빅데이터 연동 (지질도 WMS·WFS)"
    depends = ("coords", "sites")

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["geology"] = GeologyService(ctx)

    def router(self, ctx: PlatformContext) -> APIRouter:
        r = APIRouter(tags=["geology"])
        svc: GeologyService = ctx.services["geology"]

        @r.get("/api/v1/geology/datasets")
        def datasets() -> list[dict[str, Any]]:
            return [
                {"dataset_id": d.dataset_id, "title": d.title, "geometry": d.geometry, "scale": d.scale,
                 "confirmed": d.confirmed, "notes": d.notes}
                for d in DATASETS.values()
            ]

        @r.get("/api/v1/sites/{site_id}/geology", response_model=GeologyResult)
        async def site_geology(
            site_id: str,
            buffer_m: float = Query(300.0, ge=0, le=5000),
            datasets: str = Query("geology_50k,geologic_structure"),
        ) -> GeologyResult:
            site = get_site_or_404(ctx, site_id)
            ids = tuple(d.strip() for d in datasets.split(",") if d.strip())
            try:
                res = await svc.for_site(site, buffer_m, ids)
            except KeyError as e:
                raise HTTPException(400, str(e)) from e
            except KigamError as e:
                raise HTTPException(502, str(e)) from e
            ctx.store.repo("geology").put(site_id, res)
            return res

        @r.get("/api/v1/geology/wms")
        async def wms_proxy(request: Request) -> Response:
            """OpenLayers/Leaflet TileWMS 가 호출하는 서버측 프록시 (API Key 비노출)."""
            if svc.mock:
                raise HTTPException(503, "KIGAM API Key 미설정 — WMS 타일을 제공할 수 없습니다.")
            try:
                body, ctype = await svc.client.wms_proxy(dict(request.query_params))
            except Exception as e:  # noqa: BLE001
                raise HTTPException(502, f"KIGAM WMS 오류: {e}") from e
            return Response(body, media_type=ctype, headers={"Cache-Control": "public, max-age=3600"})

        return r

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Any]:
        return {"geology_for_site": ctx.services["geology"].for_site}


MODULE = KigamModule()
