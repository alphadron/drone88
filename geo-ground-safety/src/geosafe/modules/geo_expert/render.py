"""지질분석 보고서 렌더러 (HTML 단독 보고서 · Markdown · 통합 보고서용 Section).

HTML 은 A4 인쇄를 기준으로 한 보고서 서식이며 외부 자원 없이 단일 파일로 동작한다.
예상 주상도와 5×5 위험 매트릭스, 굴착 구성 막대는 인라인 SVG/HTML 로 그린다.
"""

from __future__ import annotations

import html
from typing import Any

from geosafe.core.schemas import Site

from . import knowledge as K
from .models import GeoInterpretation

E = html.escape
GRADE_KO = {"LOW": "낮음", "MEDIUM": "보통", "HIGH": "높음", "VERY_HIGH": "매우 높음"}
GRADE_COLOR = {"LOW": "#2e7d32", "MEDIUM": "#b7791f", "HIGH": "#c2410c", "VERY_HIGH": "#b91c1c"}
MODE_KO = {"PLANAR": "평면", "WEDGE": "쐐기", "TOPPLING": "전도"}


def _fmt_depth(v: float | None) -> str:
    return "↓" if v is None else f"{v:.1f}"


# ── 통합 보고서(report 모듈)에 끼워 넣을 요약 Section ─────────────────────
def sections_for_combined(r: GeoInterpretation) -> list[Any]:
    """report.builder.Section 형태(dict→Section 변환은 호출 측)로 반환해 모듈 간 직접 결합을 피한다."""
    secs: list[dict[str, Any]] = []
    secs.append({"title": "2-1. 지질 종합 소견 (지질 전문가 엔진)", "paragraphs": [r.executive_summary],
                 "bullets": r.key_findings, "tables": []})
    secs.append({"title": "2-2. 예상 지층 구성 (추정)", "paragraphs": [r.profile_basis], "bullets": [],
                 "tables": [{"headers": ["지층", "상단(m)", "하단(m)", "두께 범위", "설명"],
                             "rows": [[p.name, f"{p.top_m:.1f}", _fmt_depth(p.bottom_m), p.thickness_range, p.description]
                                      for p in r.profile]}]})
    secs.append({"title": "2-3. 지질 위험요인 (가능성×영향도)", "paragraphs": [], "bullets": [],
                 "tables": [{"headers": ["위험요인", "등급", "점수(L×C)", "근거", "대응"],
                             "rows": [[h.title, GRADE_KO[h.grade], f"{h.score} ({h.likelihood}×{h.consequence})",
                                       "; ".join(h.evidence), h.mitigation] for h in r.hazards]}]})
    return secs


# ── Markdown ───────────────────────────────────────────────────────
def to_markdown(site: Site, r: GeoInterpretation) -> str:
    o = [f"# {site.project_name} 지반·지질 분석 보고서 (초안)",
         f"_KIGAM 지질도 기반 착수 전 지질검토 · 지식베이스 {r.kb_version} · 생성 {r.generated_at:%Y-%m-%d %H:%M} UTC_", ""]
    if r.mock:
        o += ["> ⚠ 합성(mock) 지질자료 기반 시연 결과입니다. 실데이터 재분석 전에는 대외 제출을 금합니다.", ""]
    o += ["## 요약", "", r.executive_summary, ""] + [f"- {k}" for k in r.key_findings] + [""]

    def table(h: list[str], rows: list[list[Any]]) -> None:
        o.append("| " + " | ".join(h) + " |")
        o.append("|" + "---|" * len(h))
        o.extend("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows)
        o.append("")

    o += ["## 1. 부지 지질", ""]
    table(["암종(지질도)", "KB 분류", "지질시대", "층서 단위", "대지 내 비율", "버퍼 내 비율"],
          [[u.name_raw, u.name_ko, u.age_raw or "-", u.geo_unit or "-", f"{u.site_area_ratio:.0%}", f"{u.buffer_area_ratio:.0%}"]
           for u in r.lithology_units])
    o += [f"- {n}" for n in r.regional.notes] + [""]
    o += ["## 2. 지질구조", "", f"- 단층: {r.structure.fault_zone_class}"] + [f"- {n}" for n in r.structure.notes] + [""]
    if r.structure.kinematics:
        table(["파괴형태", "불연속면", "판정", "근거"],
              [[MODE_KO[k.mode], k.sets, "가능" if k.feasible else "불가", k.detail] for k in r.structure.kinematics])
    o += ["## 3. 예상 지층 구성", "", r.profile_basis, ""]
    table(["지층", "상단(m)", "하단(m)", "두께 범위", "설명"],
          [[p.name, f"{p.top_m:.1f}", _fmt_depth(p.bottom_m), p.thickness_range, p.description] for p in r.profile])
    if r.groundwater:
        g = r.groundwater
        o += ["## 4. 지하수", "", f"- 예상 지하수위: 지표 하 {g.depth_range_m[0]:g}~{g.depth_range_m[1]:g} m ({'실측' if g.measured else '추정'})",
              f"- 대수층: {g.aquifer}", f"- 투수성: {g.permeability}"] + [f"- {n}" for n in g.notes] + [""]
    o += ["## 5. 지반공학 특성 (문헌 일반 범위)", ""]
    table(["지층", "분류", "N값", "γt(kN/m³)", "φ(°)", "c(kPa)", "qu(MPa)", "RMR"],
          [[p.layer, p.classification, p.spt_n, p.unit_weight, p.phi_deg, p.cohesion_kpa, p.ucs_mpa, p.rmr] for p in r.parameters])
    if r.excavatability:
        e = r.excavatability
        o += [f"- 굴착 {e.target_depth_m:g} m 구성: 토사 {e.soil_pct:.0f}% · 리핑암 {e.rippable_pct:.0f}% · 발파암 {e.blasting_pct:.0f}%",
              f"- {e.note}", ""]
    o += ["## 6. 지질 위험요인", ""]
    table(["위험요인", "등급", "L×C", "근거", "대응"],
          [[h.title, GRADE_KO[h.grade], f"{h.likelihood}×{h.consequence}={h.score}", "; ".join(h.evidence), h.mitigation] for h in r.hazards])
    o += ["## 7. 조사 권고", ""]
    table(["우선", "구분", "조사 항목", "내용", "근거"],
          [[i.priority, i.category, i.method, i.detail, i.trigger] for i in r.investigations])
    o += ["## 8. 자료 한계와 신뢰도", "", f"- 신뢰도: {r.confidence}"] + [f"- {g}" for g in r.data_gaps]
    o += ["", f"> {r.provenance.disclaimer}"]
    return "\n".join(o)


# ── HTML ───────────────────────────────────────────────────────────
def _column_svg(r: GeoInterpretation, exc: float, gw: tuple[float, float] | None) -> str:
    if not r.profile:
        return ""
    finite = [p.bottom_m for p in r.profile if p.bottom_m is not None]
    zmax = max([*finite, exc, gw[1] if gw else 0]) * 1.25 + 2
    H, top, colx, colw = 420, 24, 70, 90
    sc = (H - top - 10) / zmax

    def y(z: float) -> float:
        return top + z * sc

    s = [f'<svg viewBox="0 0 360 {H}" class="col" role="img" aria-label="예상 주상도">']
    for p in r.profile:
        b = p.bottom_m if p.bottom_m is not None else zmax
        s.append(f'<rect x="{colx}" y="{y(p.top_m):.1f}" width="{colw}" height="{(b - p.top_m) * sc:.1f}" fill="{p.color}" stroke="#4b5563" stroke-width=".6"/>')
        mid = y((p.top_m + b) / 2)
        s.append(f'<text x="{colx + colw + 10}" y="{mid + 4:.1f}" class="lb">{E(p.name)}</text>')
        s.append(f'<text x="{colx - 8}" y="{y(p.top_m) + 4:.1f}" class="dz" text-anchor="end">{p.top_m:.1f}</text>')
    s.append(f'<text x="{colx}" y="14" class="ax">GL(m)</text>')
    if exc > 0:
        s.append(f'<line x1="{colx - 20}" x2="{colx + colw + 140}" y1="{y(exc):.1f}" y2="{y(exc):.1f}" class="exc"/>'
                 f'<text x="{colx + colw + 140}" y="{y(exc) - 4:.1f}" text-anchor="end" class="exct">굴착저면 {exc:g} m</text>')
    if gw:
        g0 = gw[0]
        s.append(f'<path d="M{colx - 30} {y(g0) - 8:.1f} l6 8 l6 -8 z" class="gw"/><line x1="{colx - 30}" x2="{colx}" y1="{y(g0):.1f}" y2="{y(g0):.1f}" class="gwl"/>'
                 f'<text x="{colx - 32}" y="{y(g0) + 16:.1f}" class="gwt">▽{g0:g}</text>')
    s.append("</svg>")
    return "".join(s)


def _matrix(r: GeoInterpretation) -> str:
    cells = {}
    for i, h in enumerate(r.hazards, 1):
        cells.setdefault((h.likelihood, h.consequence), []).append(str(i))
    rows = []
    for L in range(5, 0, -1):
        tds = []
        for Cn in range(1, 6):
            sc = L * Cn
            g = "VERY_HIGH" if sc >= 20 else "HIGH" if sc >= 10 else "MEDIUM" if sc >= 5 else "LOW"
            ids = cells.get((L, Cn), [])
            tds.append(f'<td class="m-{g}">{"".join(f"<b>{x}</b>" for x in ids)}</td>')
        rows.append(f"<tr><th>{L}</th>{''.join(tds)}</tr>")
    head = "<tr><th></th>" + "".join(f"<th>{c}</th>" for c in range(1, 6)) + "</tr>"
    return (f'<table class="matrix"><caption>가능성(L, 세로) × 영향도(C, 가로)</caption>{"".join(rows)}{head}</table>')


def _table(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    th = "".join(f"<th>{E(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def to_html(site: Site, r: GeoInterpretation) -> str:
    c = site.construction
    dom = r.dominant
    top = r.hazards[0] if r.hazards else None
    gw = r.groundwater
    kpi = [
        ("주 암종", E(dom.name_ko) if dom else "-", E(dom.age_raw or "") if dom else ""),
        ("층서 단위", E(r.regional.units[0].split(" · ")[-1]) if r.regional.units else "-", E(r.regional.units[0].split(" · ")[0]) if r.regional.units else ""),
        ("최근접 단층", f"{r.structure.nearest_fault_m:g} m" if r.structure.nearest_fault_m is not None else "없음",
         E(r.structure.fault_zone_class.split("(")[0])),
        ("연암 출현(추정)", next((f"GL−{p.top_m:.0f} m" for p in r.profile if p.name == "연암"), "-"), "시추로 확정"),
        ("최고 위험요인", E(top.title) if top else "-", f'<span style="color:{GRADE_COLOR[top.grade]}">{GRADE_KO[top.grade]} · {top.score}점</span>' if top else ""),
    ]
    kpi_html = "".join(f'<div class="kpi"><span>{a}</span><strong>{b}</strong><em>{d}</em></div>' for a, b, d in kpi)
    warn = ('<div class="warn">⚠ 합성(mock) 지질자료 기반 시연 결과입니다. KIGAM 오픈API 실데이터로 재분석하기 전에는 대외 제출을 금합니다.</div>'
            if r.mock else "")

    s_site = _table(["항목", "내용"], [
        ["사업명", E(site.project_name)], ["위치", E(site.address or "-")],
        ["중심좌표 (WGS84)", f"{site.centroid_wgs84.y:.6f}°N, {site.centroid_wgs84.x:.6f}°E"],
        [f"중심좌표 ({E(site.centroid_internal.crs)})", f"X {site.centroid_internal.x:,.2f} m · Y {site.centroid_internal.y:,.2f} m"],
        ["대지면적", f"{site.area_m2:,.1f} m²"],
        ["계획 굴착", f"{c.excavation_depth_m:g} m (지하 {c.basement_floors}층)"],
        ["절토사면", f"H {c.cut_slope.height_m:g} m, {E(c.cut_slope.slope_ratio)}"
                     + (f" ({r.structure.slope_angle_deg:.0f}°, 경사방향 {c.cut_slope.aspect_deg:03.0f}°)" if r.structure.slope_angle_deg is not None and c.cut_slope.aspect_deg is not None else "")
         if c.cut_slope else "없음"],
        ["사용 자료", E(", ".join(r.provenance.sources))], ["지질도 축척", E(r.map_scale or "-")],
    ], "kv")

    s_geo = _table(["암종(지질도 원문)", "분류", "지질시대", "층서 단위", "대지 내", "버퍼 내"],
                   [[E(u.name_raw), E(f"{u.name_ko} · {u.group}"), E(u.age_raw or "-"), E(u.geo_unit or "-"),
                     f"{u.site_area_ratio:.0%}", f"{u.buffer_area_ratio:.0%}"] for u in r.lithology_units])
    s_geo += "<ul>" + "".join(f"<li>{E(n)}</li>" for n in r.regional.notes) + "</ul>"
    for u in r.lithology_units[:2]:
        kb = K.match_lithology(u.name_raw)
        if kb is K.UNKNOWN:
            continue
        s_geo += (f'<div class="card"><h4>{E(kb.name_ko)} 공학지질 특성</h4><dl>'
                  f"<dt>풍화</dt><dd>{E(kb.weathering_note)}</dd><dt>불연속면</dt><dd>{E(kb.discontinuity_note)}</dd>"
                  f"<dt>굴착</dt><dd>{E(kb.excavation_note)}</dd></dl></div>")

    st = r.structure
    s_str = (f"<p><strong>단층</strong> · {E(st.fault_zone_class)}</p><p><strong>지질경계</strong> · "
             f"{'대지를 통과함' if st.boundary_crossing else '대지 내 통과 없음'}</p>")
    s_str += "<ul>" + "".join(f"<li>{E(n)}</li>" for n in st.notes) + "</ul>" if st.notes else ""
    if st.discontinuities:
        s_str += "<h4>불연속면 자료</h4>" + _table(["이름", "종류", "경사/경사방향", "출처"],
                                                [[E(d.name), E(d.kind), f"{d.dip:.0f}° / {d.dip_direction:03.0f}°", E(d.source)]
                                                 for d in st.discontinuities])
    if st.kinematics:
        s_str += (f"<h4>사면 운동학 해석 (Markland) · 사면 {st.slope_angle_deg:.0f}°/{st.slope_dip_direction:03.0f}°, φ={st.friction_angle_deg:.0f}°</h4>"
                  + _table(["파괴형태", "대상", "판정", "근거"],
                           [[MODE_KO[k.mode], E(k.sets), '<b class="bad">가능</b>' if k.feasible else '<span class="ok">불가</span>', E(k.detail)]
                            for k in st.kinematics]))

    s_prof = (f'<div class="prof"><div>{_column_svg(r, c.excavation_depth_m, gw.depth_range_m if gw else None)}</div><div>'
              + _table(["지층", "상단", "하단", "두께 범위", "설명"],
                       [[f'<i class="sw" style="background:{p.color}"></i>{E(p.name)}', f"{p.top_m:.1f}", _fmt_depth(p.bottom_m),
                         E(p.thickness_range), E(p.description)] for p in r.profile])
              + f'<p class="note">{E(r.profile_basis)}</p></div></div>')

    s_gw = ""
    if gw:
        s_gw = _table(["항목", "내용"], [
            ["예상 지하수위", f"지표 하 {gw.depth_range_m[0]:g}~{gw.depth_range_m[1]:g} m ({'실측' if gw.measured else '추정'})"],
            ["대수층 특성", E(gw.aquifer)], ["투수성", E(gw.permeability)],
            ["굴착저면과 관계", "지하수위 아래 (차수·배수 필요)" if gw.excavation_below_gwl else "지하수위 위"]], "kv")
        s_gw += "<ul>" + "".join(f"<li>{E(n)}</li>" for n in gw.notes) + "</ul>"

    s_par = _table(["지층", "분류", "N값", "γt (kN/m³)", "φ (°)", "c (kPa)", "qu (MPa)", "RMR"],
                   [[E(p.layer), E(p.classification), E(p.spt_n), E(p.unit_weight), E(p.phi_deg), E(p.cohesion_kpa), E(p.ucs_mpa), E(p.rmr)]
                    for p in r.parameters])
    s_par += '<p class="note">문헌·실무 일반 범위이며 설계정수가 아닙니다. 시추·실내시험 결과로 대체하십시오.</p>'
    if r.excavatability:
        e = r.excavatability
        s_par += (f'<h4>굴착 구성 (GL−{e.target_depth_m:g} m까지, 추정)</h4><div class="bar">'
                  f'<span style="width:{e.soil_pct}%;background:#e8c48a">토사 {e.soil_pct:.0f}%</span>'
                  f'<span style="width:{e.rippable_pct}%;background:#c9a26b">리핑암 {e.rippable_pct:.0f}%</span>'
                  f'<span style="width:{e.blasting_pct}%;background:#6f6a66;color:#fff">발파암 {e.blasting_pct:.0f}%</span></div>'
                  f'<p class="note">{E(e.note)}</p>')

    s_haz = f'<div class="hz"><div>{_matrix(r)}</div><div>' + _table(
        ["#", "위험요인", "등급", "L×C", "근거"],
        [[str(i), E(h.title), f'<b style="color:{GRADE_COLOR[h.grade]}">{GRADE_KO[h.grade]}</b>', f"{h.likelihood}×{h.consequence}={h.score}",
          E("; ".join(h.evidence))] for i, h in enumerate(r.hazards, 1)]) + "</div></div>"
    s_haz += "<h4>위험요인별 발생 기구와 대응</h4>" + _table(
        ["위험요인", "발생 기구", "대응"], [[E(h.title), E(h.mechanism), E(h.mitigation)] for h in r.hazards])

    s_inv = _table(["우선", "구분", "조사 항목", "내용", "근거"],
                   [[f'<span class="pr pr-{i.priority}">{i.priority}</span>', E(i.category), f"<b>{E(i.method)}</b>", E(i.detail), E(i.trigger)]
                    for i in r.investigations])

    s_gap = ("<ul>" + "".join(f"<li>{E(g)}</li>" for g in r.data_gaps) + "</ul>"
             + f"<p>종합 신뢰도: <b>{r.confidence}</b> · 서술: {E(r.narrative_by)} · 모델: {E(r.provenance.model_version)}</p>"
             + "<h4>참고 기준·문헌</h4><ul>" + "".join(f"<li>{E(x.title)} — {E(x.note)}</li>" for x in K.REFERENCES) + "</ul>"
             + f'<p class="disc">{E(r.provenance.disclaimer)}</p>'
             + _table(["구분", "성명", "서명", "일자"], [["작성", "", "", ""], ["검토 (지질·지반 기술사)", "", "", ""], ["승인", "", "", ""]]))

    sections = [("1", "조사 개요", s_site), ("2", "부지 및 지역 지질", s_geo), ("3", "지질구조", s_str),
                ("4", "풍화 특성과 예상 지층 구성", s_prof), ("5", "지하수", s_gw), ("6", "지반공학 특성과 굴착 난이도", s_par),
                ("7", "지질 위험요인 평가", s_haz), ("8", "지반조사 권고", s_inv), ("9", "자료 한계·신뢰도·검토", s_gap)]
    toc = "".join(f'<a href="#s{n}">{n}. {t}</a>' for n, t, _ in sections)
    body = "".join(f'<section id="s{n}"><h2><span>{n}</span>{t}</h2>{h}</section>' for n, t, h in sections)
    kf = "".join(f"<li>{E(k)}</li>" for k in r.key_findings)

    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(site.project_name)} 지반·지질 분석 보고서</title><style>{CSS}</style></head><body><main>
<header><p class="eyebrow">GEOSAFE · 지반·지질 분석 보고서 (착수 전 지질검토)</p><h1>{E(site.project_name)}</h1>
<p class="meta">KIGAM 지오빅데이터 지질도 기반 · 지식베이스 {E(r.kb_version)} · 생성 {r.generated_at:%Y-%m-%d %H:%M} UTC · 신뢰도 {r.confidence}</p></header>
{warn}<div class="kpis">{kpi_html}</div>
<section class="summary"><h2><span>◆</span>종합 지질 소견</h2><p>{E(r.executive_summary)}</p><ul>{kf}</ul></section>
<nav>{toc}</nav>{body}
<footer>출처: 한국지질자원연구원 지오빅데이터 오픈플랫폼 · 본 보고서는 자동 분석 초안이며 지반기술자 검토·승인 전에는 설계 근거로 사용할 수 없습니다.</footer>
</main></body></html>"""


CSS = """
:root{--ink:#1f2937;--muted:#6b7280;--line:#e5e7eb;--accent:#0f4c81;--soft:#f1f5f9}
*{box-sizing:border-box}body{margin:0;background:#eef1f5;color:var(--ink);font:14px/1.65 'Pretendard','Noto Sans KR','Malgun Gothic',system-ui,sans-serif}
main{max-width:1000px;margin:24px auto;background:#fff;padding:44px 52px;box-shadow:0 1px 10px rgba(15,23,42,.08)}
header{border-bottom:3px solid var(--accent);padding-bottom:14px}.eyebrow{margin:0;color:var(--accent);font-weight:700;letter-spacing:.04em;font-size:12px}
h1{margin:6px 0 4px;font-size:26px}.meta{margin:0;color:var(--muted);font-size:12.5px}
.warn{margin:16px 0 0;padding:10px 14px;background:#fff7ed;border-left:4px solid #c2410c;color:#7c2d12;font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:18px 0}
.kpi{border:1px solid var(--line);border-top:3px solid var(--accent);padding:10px 12px;border-radius:4px}
.kpi span{display:block;color:var(--muted);font-size:11.5px}.kpi strong{display:block;font-size:16px;margin:2px 0}.kpi em{font-style:normal;font-size:11.5px;color:var(--muted)}
.summary{background:var(--soft);padding:16px 20px;border-radius:6px}.summary h2{margin-top:0}
nav{display:flex;flex-wrap:wrap;gap:6px 14px;margin:18px 0 4px;font-size:12.5px}nav a{color:var(--accent);text-decoration:none}
h2{font-size:18px;margin:30px 0 10px;display:flex;align-items:center;gap:10px}
h2 span{display:inline-grid;place-items:center;min-width:28px;height:28px;background:var(--accent);color:#fff;border-radius:4px;font-size:13px}
h4{margin:16px 0 6px;font-size:14px;color:var(--accent)}
.tw{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:8px 0 10px;font-size:12.8px}
th,td{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{background:#f8fafc;font-weight:600}
table.kv td:first-child{width:28%;background:#fafbfc;font-weight:600}
.card{border:1px solid var(--line);border-radius:6px;padding:10px 14px;margin:10px 0}.card h4{margin-top:0}
dl{display:grid;grid-template-columns:72px 1fr;gap:4px 10px;margin:0}dt{font-weight:600;color:var(--muted)}dd{margin:0}
.prof,.hz{display:grid;grid-template-columns:300px 1fr;gap:18px;align-items:start}
svg.col{width:100%;height:auto}.lb{font-size:12px;fill:#1f2937}.dz,.ax{font-size:10.5px;fill:#6b7280}
.exc{stroke:#b91c1c;stroke-width:1.6;stroke-dasharray:6 4}.exct{font-size:11px;fill:#b91c1c;font-weight:600}
.gw{fill:#2563eb}.gwl{stroke:#2563eb;stroke-width:1.2}.gwt{font-size:11px;fill:#2563eb}
.sw{display:inline-block;width:10px;height:10px;margin-right:6px;border:1px solid #9ca3af;vertical-align:-1px}
.note{color:var(--muted);font-size:12.3px}.bar{display:flex;height:26px;border-radius:4px;overflow:hidden;font-size:12px;border:1px solid var(--line)}
.bar span{display:flex;align-items:center;justify-content:center;white-space:nowrap;overflow:hidden}
table.matrix{width:auto;margin:0}.matrix td,.matrix th{width:44px;height:38px;text-align:center;vertical-align:middle;padding:2px}
.matrix caption{caption-side:bottom;font-size:11.5px;color:var(--muted);padding-top:4px}.matrix b{display:inline-block;margin:1px;padding:0 5px;background:#fff;border-radius:9px;font-size:11px}
.m-LOW{background:#dcfce7}.m-MEDIUM{background:#fef3c7}.m-HIGH{background:#fed7aa}.m-VERY_HIGH{background:#fecaca}
.pr,td b{white-space:nowrap}.bad{color:#b91c1c}.ok{color:#6b7280}.pr{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11.5px;font-weight:600}
.pr-필수{background:#fee2e2;color:#991b1b}.pr-권장{background:#fef3c7;color:#92400e}.pr-선택{background:#e5e7eb;color:#374151}
.disc{font-size:12.3px;color:#7c2d12;background:#fff7ed;padding:8px 12px;border-radius:4px}
footer{margin-top:30px;padding-top:12px;border-top:1px solid var(--line);color:var(--muted);font-size:11.5px}
@media (max-width:760px){main{padding:22px 16px;margin:0}.kpis{grid-template-columns:repeat(2,1fr)}.prof,.hz{grid-template-columns:1fr}}
@media print{body{background:#fff}main{box-shadow:none;margin:0;max-width:none;padding:0 6mm}nav{display:none}section{break-inside:avoid-page}
.kpis{grid-template-columns:repeat(5,1fr)}@page{size:A4;margin:14mm}}
"""
