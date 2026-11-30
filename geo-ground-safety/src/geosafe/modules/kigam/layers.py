"""KIGAM 지오빅데이터 오픈플랫폼 데이터셋 카탈로그.

⚠️ ``layer_name`` 과 속성 필드명은 오픈API 이용 신청 승인 후 공식 매뉴얼로 확정해야 한다.
현재 값은 공개 OpenLayers 샘플(geology_50k) 기준의 가정값이며, 이 파일만 수정하면
나머지 코드는 그대로 동작하도록 분리했다.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Dataset:
    dataset_id: str
    title: str
    layer_name: str
    geometry: str  # polygon | line | point
    wms: bool = True
    wfs: bool = True
    scale: str | None = None
    confirmed: bool = False  # 매뉴얼로 확정되었는지
    notes: str = ""
    property_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)


#: 원천 속성명 → 내부 정규화 필드 (대소문자 무시). 승인 후 실제 필드명 추가.
DEFAULT_ALIASES: dict[str, tuple[str, ...]] = {
    "lithology": ("lithology", "litho", "rock_type", "rocktype", "암종", "litho_nm", "rock_nm"),
    "geologic_age": ("geologic_age", "age", "era", "지질시대", "age_nm"),
    "structure_type": ("structure_type", "struct", "fault_type", "구조", "type_nm"),
    "weathering_grade": ("weathering_grade", "weathering", "풍화도"),
    "groundwater_hint": ("groundwater_hint", "gw", "지하수"),
}

DATASETS: dict[str, Dataset] = {
    d.dataset_id: d
    for d in (
        Dataset("geology_50k", "1:5만 국토기본지질도 (암종·지층)", "geology_50k", "polygon", scale="1:50,000",
                notes="공개 OpenLayers 샘플에서 확인된 레이어명"),
        Dataset("geology_25k", "1:2.5만 지질도", "geology_25k", "polygon", scale="1:25,000"),
        Dataset("geologic_structure", "지질구조 (단층·습곡·절리)", "geologic_structure", "line"),
        Dataset("geoenvironment", "지질환경 주제도 (지하수·지구물리)", "geoenvironment", "polygon"),
    )
}


def get_dataset(dataset_id: str) -> Dataset:
    try:
        return DATASETS[dataset_id]
    except KeyError:
        raise KeyError(f"알 수 없는 KIGAM 데이터셋: {dataset_id} (가능: {list(DATASETS)})") from None
