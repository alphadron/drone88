import asyncio

import httpx

from geosafe.modules.kigam.client import KigamClient

FC = {"type": "FeatureCollection", "features": []}


def _client(handler):
    return KigamClient("SECRET", "https://example.test/openapi", timeout_s=1, max_retries=3,
                       cache_ttl_s=0, transport=httpx.MockTransport(handler))


def test_wfs_request_params_and_retry():
    calls = []

    def h(req: httpx.Request):
        calls.append(req)
        return httpx.Response(503) if len(calls) < 2 else httpx.Response(200, json=FC)

    res = asyncio.run(_client(h).get_features("geology_50k", (1, 2, 3, 4)))
    assert res.data == FC and not res.stale and len(calls) == 2
    q = calls[-1].url.params
    assert q["typeName"] == "geology_50k" and q["request"] == "GetFeature" and q["key"] == "SECRET"
    assert q["bbox"].endswith(",EPSG:3857")


def test_outage_returns_stale_cache():
    state = {"up": True}

    def h(req):
        return httpx.Response(200, json=FC) if state["up"] else httpx.Response(500)

    c = _client(h)
    asyncio.run(c.get_features("geology_50k", (1, 2, 3, 4)))
    state["up"] = False  # TTL 0 → 캐시 만료 상태에서 장애
    res = asyncio.run(c.get_features("geology_50k", (1, 2, 3, 4)))
    assert res.stale and res.from_cache


def test_wms_url_contains_layer():
    url = _client(lambda r: httpx.Response(200)).wms_url(dataset_id="geology_50k", bbox=(0, 0, 1, 1))
    assert "LAYERS=geology_50k" in url and "REQUEST=GetMap" in url
