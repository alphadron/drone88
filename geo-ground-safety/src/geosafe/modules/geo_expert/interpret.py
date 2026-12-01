"""지질도 → 지반·지질 해석 엔진 (규칙 기반 전문가 시스템).

처리 순서는 베테랑 지질기술자의 검토 순서를 따른다.

1. 암종 판독      : 지질도 폴리곤 → 지식베이스 암종 매칭, 대지·버퍼 내 면적비
2. 지역지질       : 지질시대 → 국내 지체구조·층서 단위, 동남권 지진 검토 여부
3. 지질구조       : 단층 거리 등급, 지질경계 통과, 불연속면 운동학 해석(Markland)
4. 예상 지층      : 암종별 풍화단면 + 단층·경계 보정 → 예상 주상도
5. 지하수         : 실측값 또는 암종 기반 추정, 굴착 저면과 비교
6. 지반정수·굴착  : 지층별 문헌 범위, 토사·리핑암·발파암 비율
7. 위험요인       : 가능성×영향도 5×5 매트릭스, 근거 문장
8. 조사 권고      : 공통 + 암종·구조·공사조건별 트리거
9. 핵심 소견·요약 : 결정론적 템플릿 (LLM 이 있으면 narrative.py 가 문장을 다듬음)

모든 수치는 '추정'이며 보링·시험 결과로 대체되어야 한다는 점을 결과에 명시한다.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from geosafe.core.geoterms import is_fault
from geosafe.core.schemas import GeologyResult, Provenance, Site
from geosafe.modules.coords import crs as C

from . import knowledge as K
from .kinematics import markland, slope_ratio_to_angle
from .models import (
    DiscontinuitySet,
    Excavatability,
    GeoInterpretation,
    GroundwaterAssessment,
    HazardItem,
    InterpretRequest,
    InvestigationItem,
    KinematicResult,
    LithoUnit,
    ParamRow,
    ProfileLayer,
    RegionalSetting,
    StructureAssessment,
)

LAYER_COLORS = {"표토·매립": "#d9c7a7", "충적층": "#f3e6a6", "풍화토": "#e8c48a", "풍화암": "#c9a26b",
                "연암": "#9c8a78", "경암": "#6f6a66", "매립층": "#cfc2b0"}

DATASET_SCALE = {"geology_50k": "1:50,000", "geology_25k": "1:25,000", "geology_250k": "1:250,000",
                 "geology_1m": "1:1,000,000"}


def _mid(r: tuple[float, float]) -> float:
    return (r[0] + r[1]) / 2.0


def _fmt_range(r: tuple[float, float], unit: str = "", nd: int = 0) -> str:
    if r == (0, 0):
        return "-"
    f = f"{{:.{nd}f}}"
    return f"{f.format(r[0])}~{f.format(r[1])}{unit}"


def _grade(score: int) -> str:
    """5×5 매트릭스 등급: 1~4 낮음, 5~9 보통, 10~19 높음, 20~25 매우 높음."""
    return "VERY_HIGH" if score >= 20 else "HIGH" if score >= 10 else "MEDIUM" if score >= 5 else "LOW"


def _attitudes_from_raw(raw: dict[str, Any]) -> tuple[float, float] | None:
    """지질도 주향·경사 기호 속성 → (경사, 경사방향). 주향은 우수법칙(경사방향 = 주향 + 90°)으로 변환."""
    low = {k.lower(): v for k, v in raw.items()}
    try:
        dip = float(low.get("dip"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    for k in ("dip_direction", "dipdir", "dip_dir", "경사방향"):
        if low.get(k) not in (None, ""):
            return dip, float(low[k]) % 360.0
    for k in ("strike", "주향"):
        if low.get(k) not in (None, ""):
            return dip, (float(low[k]) + 90.0) % 360.0
    return None


class GeologyInterpreter:
    def __init__(self, internal_crs: str = "EPSG:5186") -> None:
        self.internal_crs = internal_crs

    # ── 진입점 ─────────────────────────────────────────────────────
    def interpret(self, site: Site, geo: GeologyResult | None, req: InterpretRequest | None = None) -> GeoInterpretation:
        req = req or InterpretRequest()
        c = site.construction
        res = GeoInterpretation(site_id=site.site_id, project_name=site.project_name, kb_version=K.KB_VERSION,
                                mock=bool(geo and geo.mock), stale=bool(geo and geo.stale))
        res.map_scale = next((DATASET_SCALE[d] for d in (geo.datasets if geo else []) if d in DATASET_SCALE), None)

        units, raw_attitudes = self._lithology_units(site, geo)
        res.lithology_units = units
        res.dominant = units[0] if units else None
        dom_kb = K.match_lithology(res.dominant.name_raw) if res.dominant else K.UNKNOWN

        res.regional = self._regional(site, units)
        res.structure = self._structure(site, geo, req, raw_attitudes, dom_kb)
        res.profile, res.profile_basis = self._profile(units, dom_kb, res.structure)
        res.groundwater = self._groundwater(req, dom_kb, c.excavation_depth_m)
        res.parameters = self._parameters(dom_kb, res.profile)
        res.excavatability = self._excavatability(res.profile, max(c.excavation_depth_m,
                                                                   c.cut_slope.height_m if c.cut_slope else 0.0), dom_kb)
        res.hazards = self._hazards(site, units, res)
        res.investigations = self._investigations(site, units, dom_kb, res)
        res.data_gaps = self._data_gaps(geo, res, req)
        res.confidence = "low" if (res.mock or dom_kb is K.UNKNOWN or not units) else "medium"
        res.key_findings = self._key_findings(site, res, dom_kb)
        res.executive_summary = self._summary(site, res, dom_kb)
        res.provenance = Provenance(
            sources=(["KIGAM 지오빅데이터 오픈플랫폼 지질도(" + ", ".join(geo.datasets) + ")"] if geo else [])
            + [f"지질 전문가 지식베이스 {K.KB_VERSION}"]
            + (["불연속면 입력: " + ", ".join(sorted({d.source for d in res.structure.discontinuities}))]
               if res.structure.discontinuities else []),
            model_version=f"geo-expert-rules-0.1/{K.KB_VERSION}",
            assumptions=["풍화단면 두께·지반정수는 암종별 문헌·실무 일반 범위에서 추정",
                         "지질도 경계 위치 오차(축척 의존)를 고려해 경계 인접 판단은 보수적으로 적용",
                         "지하수위 미측정 시 암종·지형 일반값으로 추정"],
            confidence=res.confidence,
        )
        return res

    # ── 1. 암종 ───────────────────────────────────────────────────
    def _lithology_units(self, site: Site, geo: GeologyResult | None) -> tuple[list[LithoUnit], list[tuple[str, float, float]]]:
        if not geo:
            return [], []
        boundary = C.geojson_to_shape(site.boundary_internal.model_dump())
        buffer = boundary.buffer(geo.buffer_m)
        site_area: dict[str, float] = defaultdict(float)
        buf_area: dict[str, float] = defaultdict(float)
        meta: dict[str, tuple[str | None, str | None]] = {}
        nearest: dict[str, float] = {}
        attitudes: list[tuple[str, float, float]] = []
        for f in geo.features:
            g = C.geojson_to_shape(f.geometry.model_dump())
            att = _attitudes_from_raw(f.raw)
            if att:
                attitudes.append((f"지질도 {f.structure_type or '구조'} {len(attitudes) + 1}", *att))
            if not f.lithology or g.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            site_area[f.lithology] += g.intersection(boundary).area
            buf_area[f.lithology] += g.intersection(buffer).area
            nearest[f.lithology] = min(nearest.get(f.lithology, math.inf), g.distance(boundary))
            meta.setdefault(f.lithology, (f.geologic_age, f.weathering_grade))
        tot_s, tot_b = sum(site_area.values()) or 1.0, sum(buf_area.values()) or 1.0
        names = sorted(meta, key=lambda n: (-site_area[n], nearest[n], -buf_area[n]))
        units = []
        for n in names:
            kb = K.match_lithology(n)
            gu = K.match_geo_unit(meta[n][0])
            units.append(LithoUnit(
                name_raw=n, kb_key=kb.key, name_ko=kb.name_ko if kb is not K.UNKNOWN else n, group=kb.group,
                age_raw=meta[n][0], geo_unit=gu.unit if gu else None,
                site_area_ratio=round(site_area[n] / tot_s, 3) if site_area[n] > 0 else 0.0,
                buffer_area_ratio=round(buf_area[n] / tot_b, 3), weathering_hint=meta[n][1]))
        return units, attitudes

    # ── 2. 지역지질 ───────────────────────────────────────────────
    def _regional(self, site: Site, units: list[LithoUnit]) -> RegionalSetting:
        rs = RegionalSetting()
        seen: set[str] = set()
        for u in units:
            gu = K.match_geo_unit(u.age_raw)
            if gu and gu.key not in seen:
                seen.add(gu.key)
                rs.units.append(f"{gu.era} · {gu.unit}")
                rs.notes.append(f"{u.name_ko}({u.age_raw}): {gu.note}")
            kb = K.match_lithology(u.name_raw)
            if kb is not K.UNKNOWN:
                rs.notes.append(f"{kb.name_ko} 국내 분포: {kb.korea_occurrence}")
        lon, lat = site.centroid_wgs84.x, site.centroid_wgs84.y
        rs.seismic_review_zone = K.in_southeast_seismic_zone(lon, lat)
        if rs.seismic_review_zone:
            rs.notes.append("부지가 동남권(양산·울산 단층대 일대) 지진 검토 범위에 있어 활성단층 조사 결과 확인이 필요하다.")
        rs.notes = list(dict.fromkeys(rs.notes))
        return rs

    # ── 3. 지질구조 ───────────────────────────────────────────────
    def _structure(self, site: Site, geo: GeologyResult | None, req: InterpretRequest,
                   raw_att: list[tuple[str, float, float]], dom: K.Lithology) -> StructureAssessment:
        st = StructureAssessment()
        if geo:
            st.nearest_fault_m = geo.summary.nearest_fault_distance_m
            st.boundary_crossing = geo.summary.geologic_boundary_crossing
            if not any(is_fault(f) for f in geo.features):
                st.fault_zone_class = f"반경 {geo.buffer_m:g} m 내 지질도상 단층 없음"
        d = st.nearest_fault_m
        if d is not None:
            if d <= 50:
                st.fault_zone_class = "직접 영향권(≤50 m): 파쇄대가 대지를 지날 가능성"
            elif d <= 200:
                st.fault_zone_class = "손상대 영향권(50~200 m): 절리 밀집·심층풍화 가능"
            elif d <= 500:
                st.fault_zone_class = "간접 영향권(200~500 m): 부수 단층·절리 증가 가능"
            else:
                st.fault_zone_class = "영향권 밖(>500 m)"
        if st.boundary_crossing:
            st.notes.append("지질경계가 대지를 통과한다. 경계 양측의 풍화 심도·지지층 심도가 다를 수 있다.")
        if self._accuracy(geo) and d is not None:
            st.notes.append(f"지질도 축척상 위치 오차(약 ±{self._accuracy(geo):g} m)를 고려하면 단층 위치는 현장에서 확인해야 한다.")

        st.discontinuities = list(req.discontinuities) + [
            DiscontinuitySet(name=n, kind="joint", dip=dip, dip_direction=dd, source="KIGAM 지질도 구조 기호")
            for n, dip, dd in raw_att]
        cs = site.construction.cut_slope
        if cs:
            st.slope_angle_deg = round(slope_ratio_to_angle(cs.slope_ratio), 1)
            st.slope_dip_direction = cs.aspect_deg
            st.friction_angle_deg = dom.joint_phi_deg
            if cs.aspect_deg is None:
                st.notes.append("절토사면 경사방향(aspect_deg)이 없어 운동학 해석을 생략했다.")
            elif not st.discontinuities:
                st.notes.append("불연속면 방향 자료가 없어 운동학 해석을 생략했다. 드론 사진측량·AI 절리추출 또는 노두조사로 보완이 필요하다.")
            else:
                sets = [(x.name, x.dip, x.dip_direction) for x in st.discontinuities]
                st.kinematics = [KinematicResult(**vars(k)) for k in
                                 markland(st.slope_angle_deg, cs.aspect_deg, sets, dom.joint_phi_deg)]
        return st

    @staticmethod
    def _accuracy(geo: GeologyResult | None) -> float | None:
        if not geo:
            return None
        for ds in geo.datasets:
            if ds in DATASET_SCALE:
                return K.MAP_POSITION_ACCURACY_M.get(DATASET_SCALE[ds])
        return None

    # ── 4. 예상 지층 ──────────────────────────────────────────────
    def _profile(self, units: list[LithoUnit], dom: K.Lithology, st: StructureAssessment) -> tuple[list[ProfileLayer], str]:
        factor, why = 1.0, []
        d = st.nearest_fault_m
        if d is not None and d <= 50:
            factor, why = 1.5, ["단층 직접 영향권 ×1.5"]
        elif d is not None and d <= 200:
            factor, why = 1.25, ["단층 손상대 ×1.25"]
        elif d is not None and d <= 500:
            factor, why = 1.1, ["단층 간접 영향권 ×1.1"]
        if st.boundary_crossing:
            factor *= 1.1
            why.append("지질경계 통과 ×1.1")

        layers: list[ProfileLayer] = []
        z = 0.0

        def add(name: str, rng: tuple[float, float], desc: str, scale: float = 1.0) -> None:
            nonlocal z
            if rng == (0, 0):
                return
            t = _mid(rng) * scale
            if t <= 0:
                return
            lo, hi = rng[0] * scale, rng[1] * scale
            layers.append(ProfileLayer(name=name, top_m=round(z, 1), bottom_m=round(z + t, 1),
                                       thickness_range=f"{lo:.1f}~{hi:.1f} m", description=desc,
                                       color=LAYER_COLORS.get(name, "#ccc")))
            z += t

        add("표토·매립", (0.5, 1.5), "표토·도로 포장 하부 성토 또는 매립토 (도심지 일반값)")
        bedrock = dom
        if dom.is_soil:
            add("충적층" if dom.key == "alluvium" else "매립층", dom.residual_soil_m,
                f"{dom.residual_soil_uscs}, {dom.weathering_note}")
            rock_units = [u for u in units if not K.match_lithology(u.name_raw).is_soil]
            bedrock = K.match_lithology(rock_units[0].name_raw) if rock_units else K.UNKNOWN
        add("풍화토", bedrock.residual_soil_m, f"{bedrock.name_ko} 풍화토 ({bedrock.residual_soil_uscs})", factor)
        add("풍화암", bedrock.weathered_rock_m, f"{bedrock.name_ko} 풍화암, 원암 조직 보존·코어 회수 불량", factor)
        add("연암", bedrock.soft_rock_m, f"{bedrock.name_ko} 연암, 절리 발달·RQD 낮음", 1.0)
        layers.append(ProfileLayer(name="경암", top_m=round(z, 1), bottom_m=None, thickness_range="-",
                                   description=f"{bedrock.name_ko} 보통암~경암", color=LAYER_COLORS["경암"]))
        basis = (f"{bedrock.name_ko} 풍화단면 일반값(중앙값) 기준"
                 + (f", 보정: {', '.join(why)}" if why else "")
                 + ". 각 층 두께 범위는 표에 함께 제시하며 시추로 확정해야 한다.")
        return layers, basis

    # ── 5. 지하수 ─────────────────────────────────────────────────
    def _groundwater(self, req: InterpretRequest, dom: K.Lithology, exc: float) -> GroundwaterAssessment:
        if req.groundwater_depth_m is not None:
            rng, measured = (req.groundwater_depth_m, req.groundwater_depth_m), True
        elif dom.is_soil:
            rng, measured = (1.0, 3.0), False
        elif dom.key == "basalt":
            rng, measured = (5.0, 30.0), False
        else:
            rng, measured = (2.0, 8.0), False
        gw = GroundwaterAssessment(depth_range_m=rng, measured=measured, aquifer=dom.groundwater_note,
                                   permeability=dom.permeability, excavation_below_gwl=exc > rng[0])
        if not measured:
            gw.notes.append("실측값이 없어 암종·지형 일반값으로 추정했다. 계곡·저지대는 얕고 능선부는 깊다.")
        if gw.excavation_below_gwl:
            gw.notes.append(f"굴착심도 {exc:g} m가 예상 지하수위({_fmt_range(rng, ' m', 1)})보다 깊어 차수·배수 대책과 인접 지반 침하 관리가 필요하다.")
        if dom.permeability.startswith("매우 높음") or dom.permeability == "높음":
            gw.notes.append("투수성이 큰 지층이라 굴착 중 유입량이 클 수 있어 양수시험으로 설계 유입량을 산정해야 한다.")
        return gw

    # ── 6. 지반정수·굴착 ───────────────────────────────────────────
    def _parameters(self, dom: K.Lithology, profile: list[ProfileLayer]) -> list[ParamRow]:
        names = {p.name for p in profile}
        rows = []
        if "충적층" in names or "매립층" in names:
            rows.append(ParamRow(layer="충적·매립", classification=dom.residual_soil_uscs, spt_n=_fmt_range(dom.residual_soil_spt),
                                 unit_weight=_fmt_range(dom.unit_weight_kn_m3, "", 1) if dom.is_soil else "17~19",
                                 phi_deg=_fmt_range(dom.residual_soil_phi_deg), cohesion_kpa=_fmt_range(dom.residual_soil_c_kpa),
                                 ucs_mpa="-", rmr="-"))
            rock = next((K.match_lithology(p.description.split(" ")[0]) for p in profile if p.name == "풍화토"), K.UNKNOWN)
        else:
            rock = dom
        rows += [
            ParamRow(layer="풍화토", classification=rock.residual_soil_uscs, spt_n=_fmt_range(rock.residual_soil_spt),
                     unit_weight="18~20", phi_deg=_fmt_range(rock.residual_soil_phi_deg),
                     cohesion_kpa=_fmt_range(rock.residual_soil_c_kpa), ucs_mpa="-", rmr="-"),
            ParamRow(layer="풍화암", classification="풍화암", spt_n="50/10 이상", unit_weight="20~22", phi_deg="30~35",
                     cohesion_kpa="20~50", ucs_mpa="<5", rmr="<20"),
            ParamRow(layer="연암", classification="연암", spt_n="-", unit_weight="23~25", phi_deg="33~38",
                     cohesion_kpa="100~300", ucs_mpa=f"{max(5, rock.ucs_fresh_mpa[0] * 0.2):.0f}~{rock.ucs_fresh_mpa[0]:.0f}",
                     rmr=f"{max(20, rock.rmr_typical[0] - 20):.0f}~{rock.rmr_typical[0]:.0f}"),
            ParamRow(layer="경암", classification=rock.name_ko, spt_n="-", unit_weight=_fmt_range(rock.unit_weight_kn_m3, "", 1),
                     phi_deg="38~45", cohesion_kpa="≥300", ucs_mpa=_fmt_range(rock.ucs_fresh_mpa), rmr=_fmt_range(rock.rmr_typical)),
        ]
        return rows

    def _excavatability(self, profile: list[ProfileLayer], depth: float, dom: K.Lithology) -> Excavatability | None:
        if depth <= 0:
            return None
        soil = rip = blast = 0.0
        for p in profile:
            top, bot = p.top_m, p.bottom_m if p.bottom_m is not None else math.inf
            ov = max(0.0, min(bot, depth) - top)
            if p.name in ("표토·매립", "충적층", "매립층", "풍화토"):
                soil += ov
            elif p.name == "풍화암":
                rip += ov
            else:
                blast += ov
        tot = soil + rip + blast or 1.0
        return Excavatability(target_depth_m=depth, soil_pct=round(100 * soil / tot), rippable_pct=round(100 * rip / tot),
                              blasting_pct=round(100 * blast / tot), note=dom.excavation_note)

    # ── 7. 위험요인 ───────────────────────────────────────────────
    def _hazards(self, site: Site, units: list[LithoUnit], r: GeoInterpretation) -> list[HazardItem]:
        c = site.construction
        has_slope = c.cut_slope is not None
        deep = c.excavation_depth_m >= 10
        bag: dict[str, dict[str, Any]] = {}

        def put(code: str, lik: int, ev: str) -> None:
            h = K.HAZARDS[code]
            if not has_slope and set(h.applies_to) <= {"slope"}:
                lik -= 1
            if c.excavation_depth_m <= 0 and "excavation" in h.applies_to and "foundation" not in h.applies_to and not has_slope:
                lik -= 1
            lik = max(1, min(5, lik))
            cur = bag.setdefault(code, {"lik": 0, "ev": []})
            cur["lik"] = max(cur["lik"], lik)
            if ev not in cur["ev"]:
                cur["ev"].append(ev)

        for i, u in enumerate(units):
            kb = K.match_lithology(u.name_raw)
            in_site = u.site_area_ratio > 0
            base = 3 if i == 0 else 2 if in_site else 1
            for code in kb.hazards:
                put(code, base, f"{u.name_ko} {'대지 내 ' + format(u.site_area_ratio, '.0%') if in_site else '주변(버퍼) 분포'}")
            gu = K.match_geo_unit(u.age_raw)
            for code in (gu.hazards if gu else ()):
                # 암종과 층서 단위가 같은 위험을 함께 지시하면 독립 근거 2개로 보고 가능성 +1
                put(code, base + (1 if code in kb.hazards else 0), f"{gu.unit} 분포")

        st = r.structure
        d = st.nearest_fault_m
        if d is not None and d <= 500:
            put("FAULT_ZONE", 4 if d <= 50 else 3 if d <= 200 else 2, f"최근접 단층 {d:g} m ({st.fault_zone_class.split(':')[0]})")
            if d <= 200 and r.dominant and not K.match_lithology(r.dominant.name_raw).is_soil:
                put("DEEP_WEATHERING", 4, "단층 손상대에 의한 풍화 심화")
                put("GROUNDWATER_INFLOW", 3, "단층 파쇄대 집중 용수")
        if st.boundary_crossing:
            put("CONTACT_ZONE", 3, "지질경계가 대지 통과")
        if r.groundwater and r.groundwater.excavation_below_gwl:
            put("GROUNDWATER_INFLOW", 4 if deep else 3, f"굴착 {c.excavation_depth_m:g} m > 예상 지하수위 {r.groundwater.depth_range_m[0]:g} m")
        if r.regional.seismic_review_zone:
            put("SEISMIC_ACTIVE_FAULT", 3, "동남권 지진 검토 범위")
        if has_slope and "SURFACE_EROSION" in bag:
            put("SURFACE_EROSION", 4, f"절토사면 H {c.cut_slope.height_m:g} m 노출")  # type: ignore[union-attr]
        if r.excavatability and r.excavatability.soil_pct >= 50 and "CORESTONE" in bag and deep:
            put("CORESTONE", 4, "굴착 대부분이 풍화토 구간(핵석 조우 가능성)")
        for k in st.kinematics:
            if k.feasible:
                code = {"PLANAR": "KIN_PLANAR", "WEDGE": "KIN_WEDGE", "TOPPLING": "KIN_TOPPLE"}[k.mode]
                # 기하학적 성립만 확인된 상태(전단강도 미확인) → 가능성 3
                put(code, 3, f"{k.sets}: {k.detail}")

        items = []
        for code, v in bag.items():
            h = K.HAZARDS[code]
            cons = h.base_consequence
            if c.adjacent_structures and deep and ("excavation" in h.applies_to):
                cons += 1
            cons = max(1, min(5, cons))
            score = v["lik"] * cons
            items.append(HazardItem(code=code, title=h.title, likelihood=v["lik"], consequence=cons, score=score,
                                    grade=_grade(score), mechanism=h.mechanism, evidence=v["ev"], mitigation=h.mitigation))
        return sorted(items, key=lambda x: (-x.score, -x.consequence, x.code))

    # ── 8. 조사 권고 ──────────────────────────────────────────────
    def _investigations(self, site: Site, units: list[LithoUnit], dom: K.Lithology, r: GeoInterpretation) -> list[InvestigationItem]:
        c = site.construction
        out: list[InvestigationItem] = []
        seen: set[str] = set()

        def add(cat: str, method: str, detail: str, trigger: str, pr: str) -> None:
            if method in seen:
                return
            seen.add(method)
            out.append(InvestigationItem(category=cat, method=method, detail=detail, trigger=trigger, priority=pr))  # type: ignore[arg-type]

        if r.mock:
            add("자료", "KIGAM 1:5만 지질도 실데이터 재분석", "오픈API 인증키 발급 후 동일 조건으로 재실행", "현재 합성(mock) 지질자료", "필수")
        add("자료", "주변 기존 시추자료 수집", "국토지반정보 포털 시추공(반경 500 m) 주상도 수집·대비", "지질도는 지표 정보만 제공", "필수")
        for m, dtl in K.BASE_INVESTIGATIONS:
            pr = "필수" if m in ("시추조사", "지하수위 관측", "실내시험") else ("권장" if c.excavation_depth_m >= 10 or m == "현장투수시험" else "선택")
            add("기본", m, dtl, "국가건설기준 지반조사 기본 구성", pr)
        for i, u in enumerate(units[:3]):
            kb = K.match_lithology(u.name_raw)
            pr = "필수" if i == 0 or u.site_area_ratio >= 0.3 else "권장"
            for m in kb.investigations:
                add("암종", m, f"{kb.name_ko} 특성 대응", f"{u.name_ko} {'대지 내 분포' if u.site_area_ratio > 0 else '주변 분포'}", pr)
        st = r.structure
        if st.nearest_fault_m is not None and st.nearest_fault_m <= 200:
            add("구조", "단층 횡단 물리탐사", "전기비저항(2D)·탄성파 굴절법 측선을 단층 추정 방향에 직교 배치",
                f"최근접 단층 {st.nearest_fault_m:g} m", "필수")
            add("구조", "경사 시추·공내영상촬영(BHTV)", "단층 추정대를 관통하는 경사 시추로 파쇄대 폭·방향 확인",
                "단층 손상대 영향권", "필수")
        elif st.nearest_fault_m is not None and st.nearest_fault_m <= 500:
            add("구조", "단층 연장부 지표지질조사", "노두에서 단층 연장·부수절리 확인", f"최근접 단층 {st.nearest_fault_m:g} m", "권장")
        if st.boundary_crossing:
            add("구조", "지질경계 양측 대표 시추", "경계 양측에 각 1공 이상 배치해 지지층 심도 차이 확인", "지질경계 대지 통과", "필수")
        if c.cut_slope:
            add("사면", "불연속면 조사", "드론 사진측량 3D 모델 + AI 절리 추출(주향·경사·간격·연장성), 노두 스캔라인 조사로 검증",
                f"절토사면 H {c.cut_slope.height_m:g} m", "필수")
            add("사면", "불연속면 전단강도 시험", "절리면 직접전단·틸트 시험으로 운동학·한계평형 해석 정수 확보", "절토사면 안정해석", "권장")
        if r.groundwater and r.groundwater.excavation_below_gwl:
            add("지하수", "양수시험", "관측정 2공 이상과 함께 실시해 투수량계수·영향반경 산정", "굴착 저면 < 지하수위", "필수")
        if r.regional.seismic_review_zone or c.excavation_depth_m >= 10:
            add("지진", "MASW(표면파) Vs30 측정", "내진설계 지반분류용 전단파속도 주상", "동남권 또는 대형 굴착", "권장")
        order = {"필수": 0, "권장": 1, "선택": 2}
        return sorted(out, key=lambda x: order[x.priority])

    # ── 9. 자료 한계·소견·요약 ─────────────────────────────────────
    def _data_gaps(self, geo: GeologyResult | None, r: GeoInterpretation, req: InterpretRequest) -> list[str]:
        g = []
        if not geo:
            g.append("지질자료가 조회되지 않아 일반값으로만 판단했다.")
        if r.mock:
            g.append("합성(mock) 지질자료를 사용했다. 실제 지질과 다르므로 실데이터 재분석 전에는 대외 제출을 금한다.")
        if r.stale:
            g.append("KIGAM API 장애로 캐시 자료를 사용했다. 데이터 최신성을 확인하지 못했다.")
        if acc := self._accuracy(geo):
            g.append(f"지질도 축척 {r.map_scale}의 경계 위치 오차는 약 ±{acc:g} m이다. 경계·단층 인접 판단은 현장 확인이 필요하다.")
        if any(u.kb_key == "unknown" for u in r.lithology_units):
            g.append("지식베이스에 매칭되지 않은 암종이 있어 일반값을 적용했다(지식베이스 별칭 보강 대상).")
        if any(u.age_raw is None for u in r.lithology_units):
            g.append("지질시대 속성이 없는 단위가 있어 지체구조 해석이 제한적이다.")
        if r.structure.slope_angle_deg is not None and not r.structure.kinematics:
            g.append("불연속면 방향 자료가 없어 사면 운동학 해석을 하지 못했다.")
        if req.groundwater_depth_m is None:
            g.append("지하수위 실측값이 없다.")
        g.append("시추·시험 자료가 없는 '착수 전 지질검토(desk study)' 단계의 결과다.")
        return g

    def _key_findings(self, site: Site, r: GeoInterpretation, dom: K.Lithology) -> list[str]:
        kf = []
        if r.dominant:
            age = f"({r.dominant.age_raw})" if r.dominant.age_raw else ""
            kf.append(f"기반 지질은 {r.dominant.name_ko}{age}이며 대지 면적의 {r.dominant.site_area_ratio:.0%}를 차지한다.")
        rock_top = next((p.top_m for p in r.profile if p.name == "연암"), None)
        if rock_top is not None:
            kf.append(f"연암 출현 심도는 지표 하 약 {rock_top:.0f} m로 추정한다(문헌 풍화단면 중앙값과 구조 보정 적용, 시추로 확정 필요).")
        if r.structure.nearest_fault_m is not None:
            kf.append(f"최근접 단층은 {r.structure.nearest_fault_m:g} m 거리로 {r.structure.fault_zone_class}이다.")
        if r.structure.boundary_crossing:
            kf.append("지질경계가 대지를 통과해 지지층 심도가 위치별로 다를 수 있다.")
        feas = [k for k in r.structure.kinematics if k.feasible]
        if feas:
            ko = {"PLANAR": "평면", "WEDGE": "쐐기", "TOPPLING": "전도"}
            kf.append("절토사면 운동학 해석에서 " + ", ".join(f"{k.sets} {ko[k.mode]}" for k in feas)
                      + " 파괴가 기하학적으로 성립한다(전단강도 확인 전).")
        if r.excavatability:
            e = r.excavatability
            kf.append(f"굴착 {e.target_depth_m:g} m 구간 예상 구성은 토사 {e.soil_pct:.0f}%, 리핑암 {e.rippable_pct:.0f}%, 발파암 {e.blasting_pct:.0f}%이다.")
        top = [h for h in r.hazards if h.grade in ("HIGH", "VERY_HIGH")][:3]
        if top:
            kf.append("중점 관리 위험요인은 " + ", ".join(h.title for h in top) + "이다.")
        return kf

    def _summary(self, site: Site, r: GeoInterpretation, dom: K.Lithology) -> str:
        c = site.construction
        parts = []
        if r.dominant:
            if r.regional.units:
                era, unit = r.regional.units[0].split(" · ", 1)
                parts.append(f"본 대지는 {unit}({era}) 분포역에 속하며 기반암은 {r.dominant.name_ko}이다.")
            else:
                parts.append(f"본 대지의 기반암은 {r.dominant.name_ko}이다.")
        else:
            parts.append("본 대지의 지질 정보가 확인되지 않았다.")
        parts.append(dom.weathering_note)
        if r.structure.nearest_fault_m is not None and r.structure.nearest_fault_m <= 200:
            parts.append(f"대지에서 {r.structure.nearest_fault_m:g} m 떨어진 단층의 손상대 영향으로 절리가 밀집하고 풍화가 깊을 가능성이 높다.")
        if r.structure.boundary_crossing:
            parts.append("대지를 지나는 지질경계부는 차별풍화로 지지층 심도가 급변할 수 있다.")
        if c.excavation_depth_m > 0 and r.excavatability:
            parts.append(f"계획 굴착심도 {c.excavation_depth_m:g} m는 주로 "
                         + ("토사·풍화대" if r.excavatability.soil_pct + r.excavatability.rippable_pct >= 60 else "암반")
                         + " 구간에 해당한다.")
        top = [h.title for h in r.hazards[:3]]
        if top:
            parts.append(f"설계·시공 단계의 핵심 지질 리스크는 {', '.join(top)}이다.")
        cat_order = {"구조": 0, "사면": 1, "지하수": 2, "암종": 3}
        must = [i.method for i in sorted((i for i in r.investigations if i.priority == "필수" and i.category in cat_order),
                                         key=lambda i: cat_order[i.category])][:4]
        if must:
            parts.append(f"이에 따라 기본 시추조사 외에 {', '.join(must)} 등을 반드시 포함할 것을 권고한다.")
        if r.mock:
            parts.append("현재 결과는 합성 지질자료 기반이므로 실데이터로 재분석해야 한다.")
        return " ".join(parts)
