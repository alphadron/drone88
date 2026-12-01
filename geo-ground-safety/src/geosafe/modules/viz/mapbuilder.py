"""지반 리스크 맵 생성 (Leaflet/folium, EPSG:4326 표출).

레이어
* 배경지도(OSM) + (선택) KIGAM 지질도 WMS — 백엔드 프록시 경유
* 지질 폴리곤(암종별 색상), 단층(적색 점선)
* 대지 경계(위험등급 색상), 보링 계획(우선순위별 마커)
* 상단 우측 요약 패널: 종합 위험도·구성요소 점수·강우 경보·데이터 출처
"""

from __future__ import annotations

import html
from typing import Any

import folium
from branca.element import MacroElement, Template

from geosafe.core.geoterms import LITHOLOGY_COLORS, is_fault
from geosafe.core.schemas import BoringPlan, GeologyResult, RainAlert, RiskLevel, RiskResult, Site
from geosafe.modules.coords import crs as C

RISK_COLORS = {RiskLevel.LOW: "#2e7d32", RiskLevel.MEDIUM: "#f9a825", RiskLevel.HIGH: "#ef6c00",
               RiskLevel.VERY_HIGH: "#c62828"}
RISK_KO = {RiskLevel.LOW: "낮음", RiskLevel.MEDIUM: "보통", RiskLevel.HIGH: "높음", RiskLevel.VERY_HIGH: "매우 높음"}
PRIORITY_COLORS = {"HIGH": "red", "MEDIUM": "orange", "LOW": "blue"}
ALERT_COLORS = {"GREEN": "#2e7d32", "YELLOW": "#f9a825", "ORANGE": "#ef6c00", "RED": "#c62828"}
COMPONENT_KO = {"EXCAVATION_COLLAPSE": "터파기 붕괴", "CUT_SLOPE_FAILURE": "절토사면 붕괴",
                "RAINFALL_TRIGGERED_FAILURE": "강우 유발 붕괴"}


def _to_wgs(geom: dict[str, Any]) -> dict[str, Any]:
    shp = C.transform_shape(C.geojson_to_shape(geom), geom.get("crs", "EPSG:4326"), "EPSG:4326")
    out = C.shape_to_geojson(shp, "EPSG:4326")
    out.pop("crs")
    return out


def _panel(site: Site, risk: RiskResult | None, rain: RainAlert | None, geo: GeologyResult | None,
           ai: dict | None = None) -> str:
    e = html.escape
    rows = []
    if risk:
        col = RISK_COLORS[risk.overall_risk]
        rows.append(f'<div class="gs-big" style="background:{col}">종합 위험도 {risk.risk_score:.0f} · {RISK_KO[risk.overall_risk]}</div>')
        for c in risk.components:
            w = max(2, int(c.score))
            rows.append(
                f'<div class="gs-row"><span>{e(COMPONENT_KO.get(c.risk_type, c.risk_type))}</span>'
                f'<div class="gs-bar"><i style="width:{w}%;background:{RISK_COLORS[c.risk_level]}"></i></div>'
                f'<b>{c.score:.0f}</b></div>'
            )
    if rain:
        rows.append(
            f'<div class="gs-row"><span>강우 경보</span><b style="color:{ALERT_COLORS[rain.alert_level.value]}">'
            f'{rain.alert_level.value}</b><small>{rain.rainfall.hourly_mm:g} mm/h · 24h {rain.rainfall.cumulative_24h_mm:g} mm</small></div>'
        )
    if geo:
        s = geo.summary
        rows.append(f'<div class="gs-meta">주 암종: {e(s.dominant_lithology or "-")} · 지질경계 통과: '
                    f'{"예" if s.geologic_boundary_crossing else "아니오"} · 최근접 단층: '
                    f'{f"{s.nearest_fault_distance_m:.0f} m" if s.nearest_fault_distance_m is not None else "-"}</div>')
        if geo.mock:
            rows.append('<div class="gs-warn">합성(mock) 지질자료 — KIGAM API Key 설정 후 실데이터로 대체</div>')
        if geo.stale:
            rows.append('<div class="gs-warn">데이터 최신성 미확인 (KIGAM 캐시)</div>')
    if ai:
        rows.append(_ai_panel(ai))
    rows.append(f'<div class="gs-meta">{e(site.site_id)} · 면적 {site.area_m2:,.0f} m² · 중심 '
                f'{site.centroid_wgs84.y:.5f}N, {site.centroid_wgs84.x:.5f}E</div>')
    rows.append('<div class="gs-foot">참고용 초안 — 지반기술자 검토·승인 필요</div>')
    return f'<div class="gs-panel"><h4>{e(site.project_name)}</h4>{"".join(rows)}</div>'


_CSS = """
<style>
.gs-panel{position:absolute;top:12px;right:12px;z-index:9999;width:300px;background:#fff;border-radius:10px;
 box-shadow:0 2px 12px rgba(0,0,0,.18);padding:12px 14px;font:13px/1.45 'Pretendard','Noto Sans KR',system-ui,sans-serif;color:#222}
.gs-panel h4{margin:0 0 8px;font-size:15px}
.gs-big{color:#fff;border-radius:6px;padding:6px 8px;font-weight:700;margin-bottom:8px}
.gs-row{display:flex;align-items:center;gap:6px;margin:4px 0;flex-wrap:wrap}
.gs-row span{width:92px;color:#555}.gs-row b{width:28px;text-align:right}
.gs-row small{width:100%;color:#777;padding-left:98px;margin-top:-2px}
.gs-bar{flex:1;height:8px;background:#eee;border-radius:4px;overflow:hidden}.gs-bar i{display:block;height:100%}
.gs-meta{color:#666;font-size:12px;margin-top:6px}.gs-warn{color:#b45309;font-size:12px;margin-top:4px}
.gs-foot{border-top:1px solid #eee;margin-top:8px;padding-top:6px;color:#999;font-size:11px}
.gs-legend{position:absolute;bottom:24px;left:12px;z-index:9999;background:#fff;border-radius:8px;padding:8px 10px;
 box-shadow:0 1px 8px rgba(0,0,0,.15);font:12px 'Noto Sans KR',system-ui,sans-serif}
.gs-ai{margin-top:8px;padding:6px 8px;background:#f5f3ff;border-radius:6px;font-size:12px;color:#333}
.gs-ai div{margin:2px 0}.gs-ai-h{font-weight:700;color:#4c1d95}
.gs-pin{width:20px;height:20px;border-radius:50%;color:#fff;font:700 11px/20px system-ui;text-align:center;
 border:2px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.4)}
.gs-legend i{display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:-2px;border-radius:2px}
</style>
"""


def build_map(
    site: Site, geo: GeologyResult | None = None, risk: RiskResult | None = None, plan: BoringPlan | None = None,
    rain: RainAlert | None = None, wms_url: str | None = None, ai: dict | None = None,
) -> folium.Map:
    c = site.centroid_wgs84
    m = folium.Map(location=[c.y, c.x], zoom_start=17, tiles="OpenStreetMap", control_scale=True)
    if wms_url:
        folium.WmsTileLayer(url=wms_url, layers="geology_50k", fmt="image/png", transparent=True,
                            name="KIGAM 지질도 (WMS)", opacity=0.6, version="1.3.0").add_to(m)

    legend: dict[str, str] = {}
    if geo:
        g_poly = folium.FeatureGroup(name="지질 (암종)")
        g_fault = folium.FeatureGroup(name="지질구조 (단층)")
        for f in geo.features:
            gj = _to_wgs(f.geometry.model_dump())
            if is_fault(f):
                folium.GeoJson(gj, style_function=lambda _: {"color": "#d32f2f", "weight": 3, "dashArray": "8 6"},
                               tooltip=f"{f.structure_type} ({f.source_system})").add_to(g_fault)
                legend["단층"] = "#d32f2f"
            elif f.lithology:
                col = LITHOLOGY_COLORS.get(f.lithology, "#bdbdbd")
                legend[f.lithology] = col
                tip = f"{f.lithology} · {f.geologic_age or '-'} · {f.weathering_grade or '-'}"
                folium.GeoJson(gj, style_function=lambda _, col=col: {"fillColor": col, "color": col, "weight": 1,
                                                                       "fillOpacity": 0.45}, tooltip=tip).add_to(g_poly)
        g_poly.add_to(m)
        g_fault.add_to(m)

    site_col = RISK_COLORS[risk.overall_risk] if risk else "#1565c0"
    folium.GeoJson(_to_wgs(site.boundary_wgs84.model_dump()), name="대지 경계",
                   style_function=lambda _: {"color": site_col, "weight": 3, "fillOpacity": 0.08},
                   tooltip=f"{site.project_name} ({site.area_m2:,.0f} m²)").add_to(m)

    if plan:
        g_b = folium.FeatureGroup(name="보링 계획")
        for b in plan.borings:
            p = b.position_wgs84
            popup = (f"<b>{b.boring_id}</b> ({b.priority})<br>심도 {b.planned_depth_m:g} m<br>"
                     f"시험: {', '.join(b.tests)}<br>{html.escape(b.reason)}<br>"
                     f"<small>TM {b.position_internal.x:.1f}, {b.position_internal.y:.1f} ({b.position_internal.crs})</small>")
            folium.CircleMarker([p.y, p.x], radius=8, color="#fff", weight=2, fill=True, fill_opacity=0.95,
                                fill_color=PRIORITY_COLORS[b.priority], popup=folium.Popup(popup, max_width=260),
                                tooltip=b.boring_id).add_to(g_b)
        g_b.add_to(m)
        legend.update({"보링 HIGH": "red", "보링 MEDIUM": "orange", "보링 LOW": "blue"})

    if ai:
        legend.update(_ai_layers(m, ai))

    folium.LayerControl(collapsed=True, position="topleft").add_to(m)
    legend_html = "".join(f'<div><i style="background:{v}"></i>{html.escape(k)}</div>' for k, v in legend.items())
    tpl = ("{% macro html(this, kwargs) %}" + _CSS + _panel(site, risk, rain, geo, ai)
           + (f'<div class="gs-legend">{legend_html}</div>' if legend else "") + "{% endmacro %}")
    el = MacroElement()
    el._template = Template(tpl)
    m.get_root().add_child(el)
    b = C.geojson_to_shape(site.boundary_wgs84.model_dump()).buffer(0.0015).bounds  # 약 150 m 여유
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    return m


def render_html(**kw: Any) -> str:
    return build_map(**kw).get_root().render()


# ── AI 레이어 ─────────────────────────────────────────────────────
def _ai_panel(ai: dict) -> str:
    e = html.escape
    items = []
    if (ls := ai.get("landslide")) is not None:
        items.append(f"사면 취약성 대지평균 <b>{ls.site_mean:.2f}</b> · 최소 FS <b>{ls.min_fs_site:.2f}</b> "
                     f"<small>(강우 {ls.rain_mm_day:g} mm/일)</small>")
    if (k := ai.get("kinematics")) is not None:
        items.append("절리 운동학: <b>" + e(", ".join(k.critical_modes) or "파괴모드 없음") + "</b>")
    if ai.get("joints"):
        j = ai["joints"][-1]
        rqd = f" · RQD≈{j.rqd_priest_hudson:.0f}" if j.rqd_priest_hudson is not None else ""
        items.append(f"절리 추출 {len(ai['joints'])}건 · 최근 {j.trace_count}개 트레이스 {len(j.sets)}개 방향군{rqd}")
    rocks = [r for r in ai.get("rocks") or [] if r is not None]
    if rocks:
        items.append("암석 판별 " + e(", ".join(f"{r.confirmed_label_ko or r.top['class_ko']}"
                                              f"{'' if not r.needs_confirmation else '(확인필요)'}" for r in rocks[-3:])))
    if (gp := ai.get("geoprops")) is not None:
        items.append(f"지반분류 <b>{e(gp.governing_site_class or '-')}</b> · 추가 시추 권장 {len(gp.recommendations)}곳")
    if not items:
        return ""
    return '<div class="gs-ai"><div class="gs-ai-h">AI 현장판독</div>' + "".join(f"<div>{i}</div>" for i in items) + "</div>"


def _ai_layers(m: folium.Map, ai: dict) -> dict[str, str]:
    import base64

    legend: dict[str, str] = {}
    if ai.get("landslide_png"):
        uri = "data:image/png;base64," + base64.b64encode(ai["landslide_png"]).decode()
        g = folium.FeatureGroup(name="사면 취약성 (AI)")
        folium.raster_layers.ImageOverlay(uri, bounds=ai["landslide_bounds"], opacity=0.55, interactive=False).add_to(g)
        for h in ai["landslide"].hotspots:
            p = h.position_wgs84
            folium.Marker([p.y, p.x], icon=folium.DivIcon(html=('<svg width="22" height="20"><polygon points="11,1 21,19 1,19" fill="#b71c1c" '
                                                                      'stroke="#fff" stroke-width="1.5"/><text x="11" y="16" font-size="9" '
                                                                      f'font-weight="700" fill="#fff" text-anchor="middle">{h.rank}</text></svg>'), icon_size=(22, 20),
                                                          icon_anchor=(11, 14)),
                          popup=folium.Popup(f"<b>취약 지점 #{h.rank}</b><br>취약성 {h.susceptibility:.2f}"
                                             f"<br>FS {h.factor_of_safety:.2f} · 경사 {h.slope_deg:g}°<br>"
                                             f"<small>TM {h.position_internal.x:.1f}, {h.position_internal.y:.1f}</small>",
                                             max_width=220), tooltip=f"취약 #{h.rank}").add_to(g)
        g.add_to(m)
        legend.update({"취약성 낮음": "#1a9850", "취약성 보통": "#fee08b", "취약성 높음": "#d73027", "취약 지점 ▲": "#7f0000"})
    pts = folium.FeatureGroup(name="AI 현장판독 지점")
    used = False
    for j in ai.get("joints") or []:
        if j.position_wgs84 is None:
            continue
        p = j.position_wgs84
        sets = "<br>".join(f"{s.set_id}: {s.count}개, 간격 {s.spacing_m if s.spacing_m is not None else '-'} m" for s in j.sets)
        folium.Marker([p.y, p.x], icon=folium.DivIcon(html='<div class="gs-pin" style="background:#6a1b9a">J</div>'),
                      popup=folium.Popup(f"<b>{html.escape(j.label or j.survey_id)}</b><br>{sets}", max_width=240),
                      tooltip="절리 추출").add_to(pts)
        used = True
    for r in [r for r in ai.get("rocks") or [] if r is not None and r.position_wgs84 is not None]:
        p = r.position_wgs84
        lab = (r.confirmed_label_ko + " (확정)") if r.confirmed_label_ko else (r.top["class_ko"] + (" (확인필요)" if r.needs_confirmation else ""))
        chk = r.geology_check or {}
        extra = f"<br>지질도: {html.escape(str(chk.get('map_lithology', '-')))} → {html.escape(str(chk.get('note', '')))}" if chk else ""
        folium.Marker([p.y, p.x], icon=folium.DivIcon(html='<div class="gs-pin" style="background:#00695c">R</div>'),
                      popup=folium.Popup(f"<b>{html.escape(lab)}</b> ({r.top['probability']:.2f}){extra}", max_width=240),
                      tooltip="암석 판별").add_to(pts)
        used = True
    gp = ai.get("geoprops")
    if gp is not None:
        for b in gp.boreholes:
            p = b.position_wgs84
            folium.CircleMarker([p.y, p.x], radius=6, color="#263238", weight=2, fill=True, fill_color="#90a4ae",
                                fill_opacity=0.95, tooltip=f"{b.boring_id} · Vs30 {b.vs30} · {b.site_class}",
                                popup=f"{b.boring_id}<br>Vs30 {b.vs30} m/s<br>기반암 {b.bedrock_depth_m} m<br>"
                                      f"지반분류 {b.site_class}<br>측정비율 {b.measured_ratio:.0%}").add_to(pts)
        for i, rc in enumerate(gp.recommendations, 1):
            p = rc.position_wgs84
            folium.Marker([p.y, p.x], icon=folium.DivIcon(html='<div class="gs-pin" style="background:#e65100">+</div>'),
                          tooltip=f"추가 시추 권장 {i}", popup=html.escape(rc.reason)).add_to(pts)
        legend.update({"기존 시추공(물성)": "#90a4ae", "추가 시추 권장 +": "#e65100"})
        used = True
    if used:
        pts.add_to(m)
    return legend
