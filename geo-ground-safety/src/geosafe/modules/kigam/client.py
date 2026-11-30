"""KIGAM 오픈API HTTP 클라이언트 (WMS·WFS).

신뢰성 설계 (API 연동 상세 설계 §8)
* 타임아웃 5 s, 지수 백오프 재시도 최대 3 회
* TTL 캐시(기본 6 h). 장애 시 만료 캐시를 ``stale=True`` 로 반환 → 화면에 "데이터 최신성 미확인" 표시
* API Key 는 서버에서만 사용 (URL 로그에 마스킹)
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx

from .layers import get_dataset

log = logging.getLogger("geosafe.kigam")


class KigamError(RuntimeError):
    pass


@dataclass
class FetchResult:
    data: dict[str, Any]
    stale: bool = False
    from_cache: bool = False


class TTLCache:
    def __init__(self, ttl_s: int) -> None:
        self.ttl = ttl_s
        self._d: dict[str, tuple[float, Any]] = {}

    def get(self, k: str, allow_stale: bool = False) -> Any | None:
        v = self._d.get(k)
        if v is None:
            return None
        if allow_stale or time.monotonic() - v[0] < self.ttl:
            return v[1]
        return None

    def set(self, k: str, val: Any) -> None:
        self._d[k] = (time.monotonic(), val)


def mask_key(url: str, key: str) -> str:
    return url.replace(key, "***") if key else url


class KigamClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://data.kigam.re.kr/openapi",
        timeout_s: float = 5.0,
        max_retries: int = 3,
        cache_ttl_s: int = 6 * 3600,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.cache = TTLCache(cache_ttl_s)
        self._transport = transport

    # ── WMS ──────────────────────────────────────────────────────
    def wms_getmap_params(
        self, dataset_id: str, bbox: tuple[float, float, float, float], crs: str = "EPSG:3857",
        width: int = 1024, height: int = 1024,
    ) -> dict[str, str]:
        ds = get_dataset(dataset_id)
        return {
            "key": self.api_key,
            "SERVICE": "WMS",
            "VERSION": "1.3.0",
            "REQUEST": "GetMap",
            "LAYERS": ds.layer_name,
            "CRS": crs,
            "BBOX": ",".join(f"{v:.3f}" for v in bbox),
            "WIDTH": str(width),
            "HEIGHT": str(height),
            "FORMAT": "image/png",
            "TRANSPARENT": "true",
        }

    def wms_url(self, **kw: Any) -> str:
        return f"{self.base_url}/wms?{urlencode(self.wms_getmap_params(**kw))}"

    async def wms_proxy(self, params: dict[str, str]) -> tuple[bytes, str]:
        """브라우저 타일 요청을 서버 키로 대리 호출 (키 비노출)."""
        q = {k: v for k, v in params.items() if k.lower() != "key"}
        q["key"] = self.api_key
        resp = await self._get(f"{self.base_url}/wms", q)
        return resp.content, resp.headers.get("content-type", "image/png")

    # ── WFS ──────────────────────────────────────────────────────
    async def get_features(
        self, dataset_id: str, bbox: tuple[float, float, float, float], crs: str = "EPSG:3857"
    ) -> FetchResult:
        ds = get_dataset(dataset_id)
        if not ds.wfs:
            raise KigamError(f"{dataset_id} 는 WFS 를 제공하지 않습니다.")
        params = {
            "key": self.api_key,
            "service": "WFS",
            "version": "1.1.0",
            "request": "GetFeature",
            "typeName": ds.layer_name,
            "outputFormat": "application/json",
            "srsName": crs,
            "bbox": ",".join(f"{v:.3f}" for v in bbox) + f",{crs}",
        }
        ck = f"wfs|{dataset_id}|{params['bbox']}"
        if (hit := self.cache.get(ck)) is not None:
            return FetchResult(hit, from_cache=True)
        try:
            resp = await self._get(f"{self.base_url}/wfs", params)
            data = resp.json()
            if data.get("type") != "FeatureCollection":
                raise KigamError(f"예상치 못한 WFS 응답: {str(data)[:200]}")
        except (httpx.HTTPError, KigamError, ValueError) as e:
            stale = self.cache.get(ck, allow_stale=True)
            if stale is not None:
                log.warning("KIGAM 장애 → stale 캐시 제공: %s", e)
                return FetchResult(stale, stale=True, from_cache=True)
            raise KigamError(f"KIGAM WFS 호출 실패: {e}") from e
        self.cache.set(ck, data)
        return FetchResult(data)

    # ── 공통 ─────────────────────────────────────────────────────
    async def _get(self, url: str, params: dict[str, str]) -> httpx.Response:
        last: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self._transport) as c:
            for attempt in range(self.max_retries):
                try:
                    r = await c.get(url, params=params)
                    if r.status_code >= 500 or r.status_code == 429:
                        raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                    r.raise_for_status()
                    return r
                except httpx.HTTPError as e:
                    last = e
                    log.info("KIGAM retry %d/%d %s", attempt + 1, self.max_retries, mask_key(str(e), self.api_key))
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(0.2 * (2**attempt))  # 지수 백오프
        assert last is not None
        raise last
