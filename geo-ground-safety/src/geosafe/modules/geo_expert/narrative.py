"""(선택) LLM 서술 보강.

규칙 엔진이 만든 '사실 묶음(fact pack)'만 근거로 베테랑 지질기술자 문체의 종합 소견을 쓰게 한다.
LLM 이 없거나 실패하면 엔진의 템플릿 요약을 그대로 쓴다. 수치를 새로 만들지 못하게
프롬프트로 금지하고, 결과에 수치가 사실 묶음에 없는 경우 템플릿으로 되돌린다(환각 방지).
"""

from __future__ import annotations

import json
import re
from typing import Any

from .models import GeoInterpretation

SYSTEM = (
    "당신은 한국에서 30년 이상 지반조사·지질분석을 수행한 수석 지질기술자(기술사)입니다. "
    "주어진 사실 묶음(JSON)만 근거로, 발주자와 설계자가 바로 이해할 수 있는 종합 지질 소견을 한국어로 6~9문장 작성하세요. "
    "규칙: (1) JSON 에 없는 수치·지명·지층명을 만들지 말 것 (2) 추정값은 '추정'이라고 밝힐 것 "
    "(3) 위험요인은 원인→영향→대응 순서로 서술 (4) 마지막 문장은 반드시 조사 권고로 끝낼 것 "
    "(5) 합성(mock) 자료이면 첫 문장에 그 사실을 밝힐 것."
)


def fact_pack(r: GeoInterpretation) -> dict[str, Any]:
    return {
        "project": r.project_name, "mock": r.mock, "map_scale": r.map_scale,
        "lithology": [{"name": u.name_ko, "age": u.age_raw, "unit": u.geo_unit, "site_ratio": u.site_area_ratio}
                      for u in r.lithology_units],
        "regional_units": r.regional.units, "seismic_review_zone": r.regional.seismic_review_zone,
        "fault_m": r.structure.nearest_fault_m, "fault_class": r.structure.fault_zone_class,
        "boundary_crossing": r.structure.boundary_crossing,
        "kinematics_feasible": [f"{k.sets} {k.mode}" for k in r.structure.kinematics if k.feasible],
        "profile": [{"layer": p.name, "top_m": p.top_m, "bottom_m": p.bottom_m} for p in r.profile],
        "groundwater_m": r.groundwater.depth_range_m if r.groundwater else None,
        "excavation": r.excavatability.model_dump() if r.excavatability else None,
        "hazards": [{"title": h.title, "grade": h.grade, "evidence": h.evidence} for h in r.hazards[:6]],
        "must_investigations": [i.method for i in r.investigations if i.priority == "필수"],
    }


_NUM = re.compile(r"\d+(?:\.\d+)?")


def _grounded(text: str, pack: dict[str, Any]) -> bool:
    allowed = set(_NUM.findall(json.dumps(pack, ensure_ascii=False)))
    allowed |= {str(i) for i in range(11)}  # 서수·문장 번호 허용
    return all(n in allowed for n in _NUM.findall(text))


def enrich(r: GeoInterpretation, llm: Any | None) -> GeoInterpretation:
    if llm is None or getattr(llm, "name", "none") == "none":
        return r
    pack = fact_pack(r)
    try:
        text = llm.complete(SYSTEM, json.dumps(pack, ensure_ascii=False, indent=1)).strip()
    except Exception:  # noqa: BLE001 - LLM 장애 시 템플릿 유지
        return r
    if text and _grounded(text, pack):
        r.executive_summary = text
        r.narrative_by = f"llm:{getattr(llm, 'name', '?')}"
    else:
        r.narrative_by = "template (LLM 결과가 사실 묶음 밖 수치를 포함해 폐기)"
    return r
