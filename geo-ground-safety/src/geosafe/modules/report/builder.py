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
    figures: list[tuple[str, str]] = field(default_factory=list)  # (캡션, HTML 조각: <img>/<svg>)


@dataclass
class Report:
    title: str
    subtitle: str
    sections: list[Section]
    generated_at: str


def build_report(site: Site, geo: GeologyResult | None, risk: RiskResult | None, plan: BoringPlan | None,
                 rain: RainAlert | None = None, ai: dict | None = None) -> Report:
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

    if ai and any(ai.get(k) for k in ("landslide", "kinematics", "joints", "rocks", "geoprops")):
        secs += ai_sections(ai)

    s6 = Section(f"{7 if (ai and len(secs) > 5) else 6}. 데이터 출처·가정·검토")
    prov = (risk.provenance if risk else plan.provenance if plan else None)
    if prov:
        s6.bullets += [f"출처: {', '.join(prov.sources)}"] + [f"가정: {a}" for a in prov.assumptions]
        s6.bullets.append(f"신뢰도: {prov.confidence} · 분석모델: {prov.model_version}")
        s6.paragraphs.append(prov.disclaimer)
    for k, label in (("landslide", "사면 취약성"), ("kinematics", "절리 운동학"), ("geoprops", "지반물성 추정")):
        obj = (ai or {}).get(k)
        if obj is not None:
            s6.bullets.append(f"[AI {label}] 모델 {obj.provenance.model_version} · 신뢰도 {obj.provenance.confidence} · "
                              + "; ".join(obj.provenance.assumptions[:3]))
    s6.tables.append(Table(["구분", "성명", "서명", "일자"], [["작성", "", "", ""], ["검토 (지반기술자)", "", "", ""],
                                                           ["승인 (안전관리자)", "", "", ""]]))
    secs.append(s6)

    return Report(title=f"{site.project_name} 지반조사·안전관리계획 (초안)",
                  subtitle="KIGAM 지오빅데이터 오픈플랫폼 연계 지반안전 기본계획", sections=secs,
                  generated_at=utcnow().isoformat(timespec="seconds"))


def _fmt(v: Any, nd: int = 2, unit: str = "") -> str:
    return "-" if v is None else f"{v:.{nd}f}{unit}" if isinstance(v, float) else f"{v}{unit}"


def ai_sections(ai: dict) -> list[Section]:
    """AI 현장판독 결과 (전수조사 즉시 활용 4건: G12·C31·C30·C21) → 보고서 절."""
    n = 6
    s = Section(f"{n}. AI 현장판독·지반물성 추정 (1차 프로토타입)")
    s.paragraphs.append("KIGAM 지오빅데이터 AI 활용사례 전수조사에서 즉시 활용 가능으로 선정한 4개 기법을 적용한 결과이다. "
                        "학습 가중치 확보 전에는 baseline(규칙·물리모델·반자동) 으로 산출되며, 모든 값은 지반기술자 검토 대상이다.")
    out = [s]
    ls = ai.get("landslide")
    if ls is not None:
        t = Section(f"{n}.1 사면·산사태 취약성 (G12 Modified U-Net 이식)")
        t.paragraphs.append(f"모델 **{ls.backend.get('name')}** · DEM {ls.dem_source} · 격자 {ls.grid['cell_m']:g} m "
                            f"({ls.grid['crs']}) · 강우 {ls.rain_mm_day:g} mm/일 ({ls.rain_source})")
        t.tables.append(Table(["항목", "대지", "주변 버퍼"], [
            ["평균 취약성 (0–1)", f"{ls.site_mean:.2f}", f"{ls.buffer_mean:.2f}"],
            ["최대 취약성", f"{ls.site_max:.2f}", "-"],
            ["등급 분포 (매우낮음/낮음/보통/높음/매우높음 %)",
             " / ".join(f"{v:g}" for v in ls.class_share_site.values()), " / ".join(f"{v:g}" for v in ls.class_share_buffer.values())],
            ["무한사면 최소 안전율 FS", f"{ls.min_fs_site:.2f}", "-"],
            ["FS < 1.2 면적 비율", f"{ls.share_fs_below_1_2_site:g} %", "-"],
            ["산사태 이력 대비 AUC", _fmt(ls.validation_auc, 3), "-"],
        ]))
        if ls.hotspots:
            t.tables.append(Table(["순위", "X (TM)", "Y (TM)", "위도", "경도", "취약성", "FS", "경사(°)", "대지 내"], [
                [h.rank, f"{h.position_internal.x:,.1f}", f"{h.position_internal.y:,.1f}", f"{h.position_wgs84.y:.6f}",
                 f"{h.position_wgs84.x:.6f}", f"{h.susceptibility:.2f}", f"{h.factor_of_safety:.2f}", f"{h.slope_deg:g}",
                 "예" if h.in_site else "아니오"] for h in ls.hotspots]))
            t.bullets.append("취약 지점은 드론 정밀촬영·현장 답사 우선 대상이며, 대지 내 지점은 보링 계획 우선순위에 반영한다.")
        out.append(t)
    js, kin = ai.get("joints") or [], ai.get("kinematics")
    if js or kin:
        t = Section(f"{n}.2 암반 절리 자동 추출·사면 운동학 (C31 R-DoGAN 이식)")
        for j in js[-3:]:
            t.paragraphs.append(f"**{j.label or j.survey_id}** — 모델 {j.backend.get('name')}, 트레이스 {j.trace_count}개, "
                                f"방향군 {len(j.sets)}개, P21 {_fmt(j.p21_per_m)} m/m², RQD 추정 "
                                f"{_fmt(j.rqd_priest_hudson, 0)} (Priest–Hudson) / {_fmt(j.rqd_palmstrom, 0)} (Palmström)")
            t.tables.append(Table(["방향군", "개수", "영상각(°)", "평균 길이(m)", "평균 간격(m)", "주향/선 방향"], [
                [x.set_id, x.count, f"{x.image_angle_deg:g}", _fmt(x.mean_trace_m), _fmt(x.spacing_m),
                 (f"주향 {x.strike_deg:g}°" if x.strike_deg is not None else
                  f"{x.trace_trend_deg:03.0f}/{x.trace_plunge_deg:02.0f}" if x.trace_trend_deg is not None else "-")]
                for x in j.sets]))
            if j.overlay_png_b64:
                t.figures.append((f"{j.label or j.survey_id} 절리 트레이스 (색상=방향군)",
                                  f'<img alt="절리 추출" src="data:image/png;base64,{j.overlay_png_b64}">'))
        if kin is not None:
            t.paragraphs.append(f"사면 {kin.face.dip:g}/{kin.face.dip_dir:03.0f}, 마찰각 {kin.friction_deg:g}° 조건 운동학 판정: "
                                f"**{', '.join(kin.critical_modes) or '파괴 가능 모드 없음'}** (위험지수 {kin.hazard_index:.2f})")
            rows = [["평면", x["joint"], "가능" if x["possible"] else "-", x["reason"]] for x in kin.planar]
            rows += [["쐐기", x["pair"], "가능" if x["possible"] else "-", x["reason"]] for x in kin.wedge]
            rows += [["전도", x["joint"], "가능" if x["possible"] else "-", x["reason"]] for x in kin.toppling]
            t.tables.append(Table(["파괴형태", "대상", "판정", "근거"], rows))
            if kin.smr:
                t.tables.append(Table(["절리", "지배 형태", "SMR", "등급", "안정성"],
                                      [[x["joint"], x["mode"], x["SMR"], f"{x['class']} ({x['description']})", x["stability"]]
                                       for x in kin.smr]))
            t.figures.append(("평사투영 (하반구 등면적)", kin.stereonet_svg))
        out.append(t)
    rocks = [r for r in ai.get("rocks") or [] if r is not None]
    if rocks:
        t = Section(f"{n}.3 현장 사진 암석 판별 (C30 YOLO 이식)")
        t.tables.append(Table(["ID", "판별(상위 1)", "확률", "후보 2·3", "확정", "지질도 대조", "위치 (TM)"], [
            [r.result_id, r.top["class_ko"], f"{r.top['probability']:.2f}",
             ", ".join(f"{c['class_ko']} {c['probability']:.2f}" for c in r.candidates[1:]),
             r.confirmed_label_ko or ("확인 필요" if r.needs_confirmation else "-"),
             (r.geology_check or {}).get("note", (r.geology_check or {}).get("status", "-")),
             f"{r.position_internal.x:,.1f}, {r.position_internal.y:,.1f}" if r.position_internal else "-"] for r in rocks]))
        t.bullets.append(f"모델: {rocks[-1].backend.get('name')} — 확정 라벨은 YOLO 재학습 데이터로 자동 축적된다.")
        out.append(t)
    gp = ai.get("geoprops")
    if gp is not None:
        t = Section(f"{n}.4 결측 지반물성 추정·지반분류 (C21 이식)")
        t.paragraphs.append(f"자료: {gp.data_source} · 지배 지반분류 **{gp.governing_site_class or '-'}** (KDS 17 10 00)")
        t.tables.append(Table(["대상", "측정", "추정", "방법", "공 단위 교차검증"], [
            [{"n_value": "SPT N", "vs_mps": "Vs (m/s)"}.get(x["target"], x["target"]), x["measured"], x["missing"],
             x.get("method") or "-",
             (f"R² {x['cv']['r2']}, RMSE {x['cv']['rmse']} ({x['cv']['boreholes']}공)" if x.get("cv") else x.get("note", "-"))]
            for x in gp.targets]))
        t.tables.append(Table(["공번", "X (TM)", "Y (TM)", "Vs30 (m/s)", "기반암 깊이(m)", "토층 Vs", "지반분류", "측정비율"], [
            [b.boring_id, f"{b.position_internal.x:,.1f}", f"{b.position_internal.y:,.1f}", _fmt(b.vs30, 0),
             _fmt(b.bedrock_depth_m, 1), _fmt(b.vs_soil, 0), b.site_class or "-", f"{b.measured_ratio:.0%}"]
            for b in gp.boreholes]))
        t.bullets += [f"추가 시추 권장: X {r.position_internal.x:,.1f}, Y {r.position_internal.y:,.1f} — {r.reason} "
                      f"({', '.join(r.tests)})" for r in gp.recommendations]
        out.append(t)
    return out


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
        out += [f"> 그림: {cap} (HTML 보고서 참조)" for cap, _ in s.figures]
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
        if s.figures:
            body.append('<div class="figs">' + "".join(f"<figure>{frag}<figcaption>{e(cap)}</figcaption></figure>"
                                                     for cap, frag in s.figures) + "</div>")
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
.figs{{display:flex;flex-wrap:wrap;gap:16px;margin:8px 0 16px}} figure{{margin:0;flex:1 1 300px;max-width:100%}}
figure img,figure svg{{max-width:100%;height:auto;border:1px solid var(--line);border-radius:4px}}
figcaption{{font-size:12px;color:var(--muted);margin-top:4px}}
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
