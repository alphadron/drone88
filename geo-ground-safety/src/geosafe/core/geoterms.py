"""지질 용어 사전 — 여러 모듈이 공유하는 분류 키워드 (모듈 간 직접 import 결합 방지용)."""

from __future__ import annotations

from .schemas import GeologyFeature

FAULT_KEYWORDS = ("단층", "fault", "파쇄대")
WEAK_LITHOLOGY = ("풍화토", "사질토", "점토", "충적", "매립", "이암", "셰일", "실트")
WEATHERED = ("풍화암", "풍화토", "완전풍화")

#: 지도 표출용 암종 색상 (KIGAM 지질도 범례 색감 참고, 근사치)
LITHOLOGY_COLORS = {
    "화강암": "#f4a6a6", "편마암": "#c9a0dc", "편암": "#b5c7e8", "사암": "#f7e08c", "셰일": "#a8c686",
    "이암": "#b7d39b", "석회암": "#8fd0e8", "안산암": "#e8a77a", "현무암": "#9a8c7a", "충적층": "#fff6c8",
}


def is_fault(f: GeologyFeature) -> bool:
    s = (f.structure_type or "").lower()
    return any(k in s for k in FAULT_KEYWORDS)
