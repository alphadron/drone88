"""KIGAM 원천 응답 → 내부 ``GeologyFeature`` 정규화."""

from __future__ import annotations

from typing import Any

from geosafe.core.schemas import GeologyFeature, GeoJSONGeometry
from geosafe.modules.coords import crs as C

from .layers import DEFAULT_ALIASES, get_dataset


def _pick(props: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    lower = {k.lower(): v for k, v in props.items()}
    for a in aliases:
        if (v := lower.get(a.lower())) not in (None, ""):
            return v
    return None


def normalize_feature_collection(
    fc: dict[str, Any], dataset_id: str, src_crs: str, dst_crs: str, site_id: str | None = None,
    source_system: str = "KIGAM",
) -> list[GeologyFeature]:
    ds = get_dataset(dataset_id)
    aliases = {**DEFAULT_ALIASES, **ds.property_aliases}
    out: list[GeologyFeature] = []
    for f in fc.get("features", []):
        geom = f.get("geometry")
        if not geom:
            continue
        shp = C.transform_shape(C.geojson_to_shape(geom), src_crs, dst_crs)
        props = f.get("properties") or {}
        structure = _pick(props, aliases["structure_type"])
        if structure is None and props.get("fault_flag"):
            structure = "단층"
        out.append(
            GeologyFeature(
                site_id=site_id,
                source_system=str(props.get("source", source_system)),
                dataset_id=dataset_id,
                geometry=GeoJSONGeometry(**C.shape_to_geojson(shp, dst_crs)),
                lithology=_pick(props, aliases["lithology"]),
                geologic_age=_pick(props, aliases["geologic_age"]),
                structure_type=structure,
                weathering_grade=_pick(props, aliases["weathering_grade"]),
                groundwater_hint=_pick(props, aliases["groundwater_hint"]),
                confidence=props.get("confidence", "medium") if props.get("confidence") in ("high", "medium", "low") else "medium",
                raw=props,
            )
        )
    return out
