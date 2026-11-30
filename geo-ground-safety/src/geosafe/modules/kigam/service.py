"""대지 단위 지질정보 조회·요약 서비스."""

from __future__ import annotations

from collections import defaultdict

from shapely.geometry.base import BaseGeometry

from geosafe.core.geoterms import is_fault
from geosafe.core.registry import PlatformContext
from geosafe.core.schemas import GeologyFeature, GeologyResult, GeologySummary, Site
from geosafe.modules.coords import crs as C

from .client import KigamClient
from .mock import MOCK_CRS, mock_feature_collection
from .normalize import normalize_feature_collection

#: WFS 요청 좌표계 (공개 샘플 기준). 매뉴얼 확정 시 변경
WFS_REQUEST_CRS = "EPSG:3857"


class GeologyService:
    def __init__(self, ctx: PlatformContext) -> None:
        s = ctx.settings
        self.ctx = ctx
        self.internal_crs = ctx.service("coords").internal_crs
        self.mock = s.use_mock_kigam
        self.client = KigamClient(
            s.kigam_api_key, s.kigam_base_url, s.timeout_geology_s, s.max_retries, s.cache_ttl_geology_s
        )

    async def for_site(
        self, site: Site, buffer_m: float = 300.0,
        datasets: tuple[str, ...] = ("geology_50k", "geologic_structure"),
    ) -> GeologyResult:
        boundary = C.geojson_to_shape(site.boundary_internal.model_dump())
        area = boundary.buffer(buffer_m)
        features: list[GeologyFeature] = []
        stale = False
        for ds in datasets:
            if self.mock:
                c = site.centroid_internal
                cx, cy = C.transform_point(c.x, c.y, self.internal_crs, MOCK_CRS)
                fc, src = mock_feature_collection(ds, cx, cy), MOCK_CRS
            else:
                bbox = C.transform_shape(area, self.internal_crs, WFS_REQUEST_CRS).bounds
                res = await self.client.get_features(ds, bbox, WFS_REQUEST_CRS)
                fc, src, stale = res.data, WFS_REQUEST_CRS, stale or res.stale
            feats = normalize_feature_collection(fc, ds, src, self.internal_crs, site.site_id)
            # 버퍼 영역으로 클리핑
            for f in feats:
                g = C.geojson_to_shape(f.geometry.model_dump())
                if g.intersects(area):
                    clipped = g.intersection(area)
                    f.geometry = f.geometry.model_copy(update=C.shape_to_geojson(clipped, self.internal_crs))
                    features.append(f)
        return GeologyResult(
            site_id=site.site_id,
            buffer_m=buffer_m,
            datasets=list(datasets),
            features=features,
            summary=summarize(boundary, features),
            stale=stale,
            mock=self.mock,
        )


def summarize(boundary: BaseGeometry, features: list[GeologyFeature]) -> GeologySummary:
    litho_area: dict[str, float] = defaultdict(float)
    nearest_fault: float | None = None
    for f in features:
        g = C.geojson_to_shape(f.geometry.model_dump())
        if f.lithology and g.geom_type in ("Polygon", "MultiPolygon"):
            inter = g.intersection(boundary).area
            if inter > 0:
                litho_area[f.lithology] += inter
        if is_fault(f):
            d = boundary.distance(g)
            nearest_fault = d if nearest_fault is None else min(nearest_fault, d)
    ordered = sorted(litho_area, key=litho_area.get, reverse=True)
    return GeologySummary(
        dominant_lithology=ordered[0] if ordered else None,
        lithologies=ordered,
        fault_within_buffer=nearest_fault is not None,
        nearest_fault_distance_m=round(nearest_fault, 1) if nearest_fault is not None else None,
        geologic_boundary_crossing=len(ordered) > 1,
        feature_count=len(features),
    )
