"""KIGAM API Key 가 없을 때 사용하는 합성 지질자료 공급자.

대지 중심(EPSG:5186)을 기준으로 결정론적으로 생성:
* 대지를 가로지르는 지질경계(화강암 | 편마암)
* 대지 중심에서 약 185 m 떨어진 NE-SW 방향 단층
UI·분석 파이프라인 개발과 시연용이며, 결과에는 ``mock=True`` 가 표시된다.
"""

from __future__ import annotations

from typing import Any

MOCK_CRS = "EPSG:5186"


def mock_feature_collection(dataset_id: str, cx: float, cy: float, half: float = 600.0) -> dict[str, Any]:
    if dataset_id in ("geology_50k", "geology_25k"):
        # 경계선: 중심에서 동쪽으로 15 m 지점을 지나는 남북선 (대지를 가로지름)
        bx = cx + 15.0
        west = [[cx - half, cy - half], [bx, cy - half], [bx, cy + half], [cx - half, cy + half], [cx - half, cy - half]]
        east = [[bx, cy - half], [cx + half, cy - half], [cx + half, cy + half], [bx, cy + half], [bx, cy - half]]
        return {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [west]},
                 "properties": {"source": "KIGAM-MOCK", "lithology": "화강암", "geologic_age": "쥐라기",
                                "weathering_grade": "풍화암", "confidence": "low"}},
                {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [east]},
                 "properties": {"source": "KIGAM-MOCK", "lithology": "편마암", "geologic_age": "선캄브리아기",
                                "weathering_grade": "풍화토", "groundwater_hint": "함수층 가능", "confidence": "low"}},
            ],
        }
    if dataset_id == "geologic_structure":
        # 중심에서 동남쪽 수직거리 185 m 의 NE-SW 단층선
        import math

        d = 185.0
        nx, ny = math.cos(math.radians(-45)), math.sin(math.radians(-45))  # 단층 법선(SE)
        px, py = cx + nx * d, cy + ny * d
        tx, ty = -ny, nx  # 단층 방향(NE)
        line = [[px - tx * half, py - ty * half], [px + tx * half, py + ty * half]]
        return {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": {"type": "LineString", "coordinates": line},
                 "properties": {"source": "KIGAM-MOCK", "structure_type": "단층", "fault_flag": True, "confidence": "low"}}
            ],
        }
    return {"type": "FeatureCollection", "features": []}
