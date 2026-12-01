"""지반조사·안전관리계획 초안 보고서 생성기.

보고서는 구조화된 ``Section`` 목록으로 먼저 만들고, Markdown / HTML / GeoJSON 으로 렌더링한다.
(추후 DOCX·PDF 렌더러를 같은 Section 구조에 추가)
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from typing import Any

from geosafe.core.schemas import BoringPlan, GeologyResult, RainAlert, RiskResult, Site, utcnow

RISK_KO = {"LOW": "낮음", "MEDIUM": "보통", "HIGH": "높음", "VERY_HIGH": "매우 높음"}
COMPONENT_KO = {"EXCAVATION_COLLAPSE": "터파기 붕괴", "CUT_SLOPE_FAILURE": "절토사면 붕괴",
                "RAINFALL_TRIGGERED_FAILURE": "강우 유발 붕괴"}


@dataclass
class Table:
    headers: list[str]
    rows: list[list[Any]]


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)


@dataclass
class Report:
    title: str
    subtitle: str
    sections: list[Section]
    generated_at: str


def build_report(site: Site, geo: GeologyResult | None, risk: RiskResult | None, plan: BoringPlan | None,
                 rain: RainAlert | None = None, extra_sections: list[dict[str, Any]] | None = None) -> Report:
    """``extra_sections``: 다른 모듈(예: geo_expert)이 dict 로 넘기는 보강 섹션. 지질 현황(2장) 뒤에 삽입한다."""
    c = site.construction
    secs: list[Section] = []

    s1 = Section("1. 사업 개요")
    rows = [["사업명", site.project_name], ["주소", site.address or "-"], ["대지 ID", site.site_id],
            ["대지면적", f"{site.area_m2:,.1f} m²"],
            ["중심좌표 (WGS84)", f"{site.centroid_wgs84.y:.6f}°N, {site.centroid_wgs84.x:.6f}°E"],
            [f"중심좌표 ({site.centroid_internal.crs})", f"X {site.centroid_internal.x:,.2f} m, Y {site.centroid_internal.y:,.2f} m"],
            ["굴착심도", f"{c.excavation_depth_m:g} m (지하 {c.basement_floors}층)"],
            ["절토사면", f"H {c.cut_slope.height_m:g} m, {c.cut_slope.slope_ratio}" if c.cut_slope else "없음"],
            ["인접 구조물 / 지하매설물", f"{'있음' if c.adjacent_structures else '없음'} / {'있음' if c.underground_utilities else '없음'}"]]
    s1.tables.append(Table(["항목", "내용"], rows))
    secs.append(s1)

    s2 = Section("2. 지질 현황 (KIGAM 지오빅데이터)")
    if geo:
        sm = geo.summary
        s2.paragraphs.append(
            f"대지 경계 기준 반경 {geo.buffer_m:g} m 범위의 지질자료({', '.join(geo.datasets)})를 분석하였다."
        )
        s2.tables.append(Table(["항목", "결과"], [
            ["주 암종", sm.dominant_lithology or "-"], ["분포 암종", ", ".join(sm.lithologies) or "-"],
            ["지질경계 통과", "예" if sm.geologic_boundary_crossing else "아니오"],
            ["버퍼 내 단층", "있음" if sm.fault_within_buffer else "없음"],
            ["최근접 단층 거리", f"{sm.nearest_fault_distance_m:g} m" if sm.nearest_fault_distance_m is not None else "-"],
        ]))
        if geo.mock:
            s2.bullets.append("⚠ 합성(mock) 지질자료 기반 — KIGAM 오픈API 인증키 발급 후 재분석 필요")
        if geo.stale:
            s2.bullets.append("⚠ KIGAM API 장애로 캐시 자료 사용 — 데이터 최신성 미확인")
    else:
        s2.paragraphs.append("지질자료가 조회되지 않았다.")
    secs.append(s2)
    for x in extra_sections or []:
        secs.append(Section(x["title"], list(x.get("paragraphs", [])), list(x.get("bullets", [])),
                            [Table(t["headers"], t["rows"]) for t in x.get("tables", [])]))

    s3 = Section("3. 지반 리스크 분석")
    if risk:
        s3.paragraphs.append(f"종합 위험도: **{risk.risk_score:.0f}점 ({RISK_KO[risk.overall_risk.value]})**")
        s3.tables.append(Table(["위험 유형", "점수", "등급", "주요 요인"], [
            [COMPONENT_KO.get(x.risk_type, x.risk_type), f"{x.score:.0f}", RISK_KO[x.risk_level.value], "; ".join(x.drivers)]
            for x in risk.components]))
        for x in risk.components:
            if x.recommended_actions:
                s3.bullets += [f"[{COMPONENT_KO.get(x.risk_type, x.risk_type)}] {a}" for a in x.recommended_actions]
    secs.append(s3)

    s4 = Section("4. 보링·토질조사 계획 (초안)")
    if plan:
        s4.paragraphs.append(f"계획 ID {plan.plan_id} — 권장 공수 {plan.recommended_boring_count}공"
                             + (f", 기존 보링 재사용 {', '.join(plan.reused_existing)}" if plan.reused_existing else ""))
        s4.tables.append(Table(
            ["공번", "우선순위", f"X ({plan.borings[0].position_internal.crs if plan.borings else ''})", "Y", "위도", "경도",
             "심도(m)", "시험항목", "선정 사유"],
            [[b.boring_id, b.priority, f"{b.position_internal.x:,.2f}", f"{b.position_internal.y:,.2f}",
              f"{b.position_wgs84.y:.6f}", f"{b.position_wgs84.x:.6f}", f"{b.planned_depth_m:g}", ", ".join(b.tests), b.reason]
             for b in plan.borings]))
    secs.append(s4)

    s5 = Section("5. 강우·계측 연계 대응계획")
    if rain:
        s5.paragraphs.append(f"현재 강우 경보 {rain.alert_level.value} (시간 {rain.rainfall.hourly_mm:g} mm, "
                             f"24h 누적 {rain.rainfall.cumulative_24h_mm:g} mm, 6h 예보 {rain.rainfall.forecast_6h_mm:g} mm)")
    s5.tables.append(Table(["경보", "기준(시간/24h/6h예보, mm)", "현장 조치"], [
        ["YELLOW", "10 / 60 / 30", "배수로·집수정 점검, 비닐보양 확인"],
        ["ORANGE", "30 / 120 / 60", "사면·굴착면 출입통제, 계측 주기 단축, 위험 징후 시 작업중지"],
        ["RED", "50 / 200 / 100", "작업 전면 중지·대피, 강우 후 안전점검 완료 전 재작업 금지"],
    ]))
    s5.bullets += ["계측 항목: 지중경사계(사면·흙막이), 지하수위계, 지표침하계, 인접구조물 경사계",
                   "임계치 초과 시 담당자 알림 → 출입통제 → 지반기술자 확인 → 조치 이력 기록"]
    secs.append(s5)

    s6 = Section("6. 데이터 출처·가정·검토")
    prov = (risk.provenance if risk else plan.provenance if plan else None)
    if prov:
        s6.bullets += [f"출처: {', '.join(prov.sources)}"] + [f"가정: {a}" for a in prov.assumptions]
        s6.bullets.append(f"신뢰도: {prov.confidence} · 분석모델: {prov.model_version}")
        s6.paragraphs.append(prov.disclaimer)
    s6.tables.append(Table(["구분", "성명", "서명", "일자"], [["작성", "", "", ""], ["검토 (지반기술자)", "", "", ""],
                                                           ["승인 (안전관리자)", "", "", ""]]))
    secs.append(s6)

    return Report(title=f"{site.project_name} 지반조사·안전관리계획 (초안)",
                  subtitle="KIGAM 지오빅데이터 오픈플랫폼 연계 지반안전 기본계획", sections=secs,
                  generated_at=utcnow().isoformat(timespec="seconds"))


# ── 렌더러 ────────────────────────────────────────────────────────
def to_markdown(r: Report) -> str:
    out = [f"# {r.title}", f"_{r.subtitle} · 생성 {r.generated_at}_", ""]
    for s in r.sections:
        out += [f"## {s.title}", ""]
        out += [p + "\n" for p in s.paragraphs]
        for t in s.tables:
            out.append("| " + " | ".join(t.headers) + " |")
            out.append("|" + "---|" * len(t.headers))
            out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in t.rows]
            out.append("")
        out += [f"- {b}" for b in s.bullets]
        out.append("")
    return "\n".join(out)


def to_html(r: Report) -> str:
    e = html.escape

    def inline(s: str) -> str:
        s = e(s)
        while "**" in s:
            s = s.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
        return s

    body = []
    for s in r.sections:
        body.append(f"<section><h2>{e(s.title)}</h2>")
        body += [f"<p>{inline(p)}</p>" for p in s.paragraphs]
        for t in s.tables:
            body.append("<table><thead><tr>" + "".join(f"<th>{e(h)}</th>" for h in t.headers) + "</tr></thead><tbody>")
            body += ["<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in row) + "</tr>" for row in t.rows]
            body.append("</tbody></table>")
        if s.bullets:
            body.append("<ul>" + "".join(f"<li>{inline(b)}</li>" for b in s.bullets) + "</ul>")
        body.append("</section>")
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(r.title)}</title>
<style>
:root{{--ink:#1f2937;--muted:#6b7280;--line:#e5e7eb;--accent:#0f4c81;--bg:#fff}}
body{{margin:0;background:#f3f4f6;color:var(--ink);font:14px/1.6 'Pretendard','Noto Sans KR',system-ui,sans-serif}}
main{{max-width:960px;margin:24px auto;background:var(--bg);padding:40px 48px;box-shadow:0 1px 8px rgba(0,0,0,.08)}}
header{{border-bottom:3px solid var(--accent);padding-bottom:12px;margin-bottom:24px}}
h1{{margin:0;font-size:24px;color:var(--accent)}} header p{{margin:4px 0 0;color:var(--muted)}}
h2{{font-size:17px;border-left:4px solid var(--accent);padding-left:10px;margin:28px 0 10px}}
table{{width:100%;border-collapse:collapse;margin:8px 0 12px;font-size:13px}}
th,td{{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#f8fafc;font-weight:600}} ul{{padding-left:20px}} li{{margin:2px 0}}
@media print{{body{{background:#fff}} main{{box-shadow:none;margin:0;padding:0}}}}
@media (max-width:640px){{main{{padding:20px 16px}} table{{display:block;overflow-x:auto}}}}
</style></head><body><main><header><h1>{e(r.title)}</h1><p>{e(r.subtitle)} · 생성 {e(r.generated_at)}</p></header>
{''.join(body)}</main></body></html>"""


def to_geojson(site: Site, plan: BoringPlan | None) -> dict[str, Any]:
    feats: list[dict[str, Any]] = [{"type": "Feature", "properties": {"kind": "site", "site_id": site.site_id},
                                    "geometry": {k: v for k, v in site.boundary_wgs84.model_dump().items() if k != "crs"}}]
    for b in (plan.borings if plan else []):
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [b.position_wgs84.x, b.position_wgs84.y]},
                      "properties": {"kind": "boring", **b.model_dump(exclude={"position_wgs84", "position_internal"}),
                                     "x_tm": b.position_internal.x, "y_tm": b.position_internal.y,
                                     "tm_crs": b.position_internal.crs}})
    return {"type": "FeatureCollection", "features": feats}


def dumps_geojson(site: Site, plan: BoringPlan | None) -> str:
    return json.dumps(to_geojson(site, plan), ensure_ascii=False, indent=2)
