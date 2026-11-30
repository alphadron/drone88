from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from geosafe.api.app import create_app
from geosafe.core.config import Settings
from geosafe.modules.coords.crs import transform_point


def square_5186(lon: float = 126.952, lat: float = 37.478, w: float = 70.0, h: float = 69.0) -> dict:
    x0, y0 = transform_point(lon, lat, "EPSG:4326", "EPSG:5186")
    ring = [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h], [x0, y0]]
    return {"type": "Polygon", "coordinates": [ring], "crs": "EPSG:5186"}


SITE_PAYLOAD = {
    "project_name": "테스트 현장",
    "boundary": square_5186(),
    "construction": {"excavation_depth_m": 12.0, "basement_floors": 3,
                     "cut_slope": {"height_m": 8.0, "slope_ratio": "1:0.8"},
                     "adjacent_structures": True, "underground_utilities": True},
}


@pytest.fixture()
def client() -> TestClient:
    with TestClient(create_app(Settings(rain_poll_seconds=0))) as c:
        yield c


@pytest.fixture()
def site_id(client: TestClient) -> str:
    r = client.post("/api/v1/sites", json=SITE_PAYLOAD)
    assert r.status_code == 201, r.text
    return r.json()["site_id"]
