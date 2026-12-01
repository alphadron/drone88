"""암반사면 운동학적 해석 (평면·쐐기·전도) · SMR · 평면 적합 · 평사투영(SVG).

참고: Markland(1972) 시험, Goodman(1980)/Hudson & Harrison(1997) 전도 조건,
Romana(1985) SMR (F1·F2 는 Tomás et al. (2007) 연속식), 하반구 등면적(Schmidt) 투영.
결과는 1차 스크리닝이며 확정 판정은 현장 불연속면 조사·한계평형해석으로 검증한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Plane:
    dip: float
    dip_dir: float
    name: str = ""

    def normal(self) -> np.ndarray:  # 하향 법선이 아닌 '극(pole)' 방향(하반구)
        t, p = math.radians((self.dip_dir + 180) % 360), math.radians(90 - self.dip)
        return np.array([math.sin(t) * math.cos(p), math.cos(t) * math.cos(p), -math.sin(p)])

    def dip_vector(self) -> np.ndarray:
        t, p = math.radians(self.dip_dir), math.radians(self.dip)
        return np.array([math.sin(t) * math.cos(p), math.cos(t) * math.cos(p), -math.sin(p)])


def _tp(v: np.ndarray) -> tuple[float, float]:
    v = v / np.linalg.norm(v)
    if v[2] > 0:
        v = -v
    return math.degrees(math.atan2(v[0], v[1])) % 360, math.degrees(math.asin(-v[2]))


def _adiff(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


@dataclass
class KinematicResult:
    planar: list[dict] = field(default_factory=list)
    wedge: list[dict] = field(default_factory=list)
    toppling: list[dict] = field(default_factory=list)
    smr: list[dict] = field(default_factory=list)
    critical: list[str] = field(default_factory=list)

    @property
    def any_failure(self) -> bool:
        return bool(self.critical)


def intersection(a: Plane, b: Plane) -> tuple[float, float] | None:
    v = np.cross(a.normal(), b.normal())
    if np.linalg.norm(v) < 1e-6:
        return None
    return _tp(v)


def analyze(face: Plane, joints: list[Plane], friction_deg: float = 30.0, lateral_deg: float = 20.0,
            rmr_basic: float | None = None, f4: float = 0.0) -> KinematicResult:
    r = KinematicResult()
    for j in joints:
        planar = (_adiff(j.dip_dir, face.dip_dir) <= lateral_deg and friction_deg < j.dip < face.dip)
        r.planar.append({"joint": j.name, "possible": planar,
                         "reason": f"경사방향차 {_adiff(j.dip_dir, face.dip_dir):.0f}° (≤{lateral_deg:g}), "
                                   f"φ {friction_deg:g}° < 경사 {j.dip:g}° < 사면 {face.dip:g}°"})
        # 휨 전도: 경사방향이 사면과 반대(±lateral), 법선 경사(90−dip) ≤ 사면경사 − φ
        topp = (_adiff(j.dip_dir, (face.dip_dir + 180) % 360) <= lateral_deg and (90 - j.dip) <= face.dip - friction_deg)
        r.toppling.append({"joint": j.name, "possible": topp,
                           "reason": f"역경사 방향차 {_adiff(j.dip_dir, (face.dip_dir + 180) % 360):.0f}°, "
                                     f"법선경사 {90 - j.dip:g}° ≤ {face.dip - friction_deg:g}°"})
        if planar:
            r.critical.append(f"평면파괴({j.name})")
        if topp:
            r.critical.append(f"전도파괴({j.name})")
        if rmr_basic is not None:
            r.smr.append(smr(rmr_basic, face, j, f4))
    for i in range(len(joints)):
        for k in range(i + 1, len(joints)):
            it = intersection(joints[i], joints[k])
            if it is None:
                continue
            trend, plunge = it
            ok = friction_deg < plunge < _apparent_dip(face, trend) and _adiff(trend, face.dip_dir) < 90
            name = f"{joints[i].name}×{joints[k].name}"
            r.wedge.append({"pair": name, "trend": round(trend, 1), "plunge": round(plunge, 1), "possible": ok,
                            "reason": f"교선 {trend:.0f}/{plunge:.0f}, 해당 방향 사면 겉보기경사 {_apparent_dip(face, trend):.0f}°"})
            if ok:
                r.critical.append(f"쐐기파괴({name})")
    return r


def _apparent_dip(face: Plane, trend: float) -> float:
    return math.degrees(math.atan(math.tan(math.radians(face.dip)) * math.cos(math.radians(trend - face.dip_dir))))


def smr(rmr_basic: float, face: Plane, j: Plane, f4: float = 0.0) -> dict:
    """Romana(1985) SMR = RMRb + F1·F2·F3 + F4 (평면·전도 중 불리한 값)."""
    out = []
    # 평면
    A = (j.dip_dir - face.dip_dir + 180) % 360 - 180
    f1 = (1 - math.sin(math.radians(abs(A)))) ** 2
    f2 = math.tan(math.radians(j.dip)) ** 2
    d = j.dip - face.dip
    f3 = 0 if d > 10 else -6 if d > 0 else -25 if d == 0 else -50 if d >= -10 else -60
    out.append(("평면", rmr_basic + min(f1, 1.0) * min(f2, 1.0) * f3 + f4, f1, min(f2, 1.0), f3))
    # 전도
    A2 = (j.dip_dir - face.dip_dir) % 360 - 180
    f1t = (1 - math.sin(math.radians(abs(A2)))) ** 2
    s = j.dip + face.dip
    f3t = 0 if s < 110 else -6 if s <= 120 else -25
    out.append(("전도", rmr_basic + min(f1t, 1.0) * 1.0 * f3t + f4, f1t, 1.0, f3t))
    mode, val, f1v, f2v, f3v = min(out, key=lambda o: o[1])
    val = max(0.0, min(100.0, val))
    cls = ("V", "매우 불량", "완전 불안정") if val <= 20 else ("IV", "불량", "불안정") if val <= 40 else \
        ("III", "보통", "부분 안정") if val <= 60 else ("II", "양호", "안정") if val <= 80 else ("I", "매우 양호", "완전 안정")
    return {"joint": j.name, "mode": mode, "SMR": round(val, 1), "class": cls[0], "description": cls[1],
            "stability": cls[2], "F1": round(f1v, 3), "F2": round(f2v, 3), "F3": f3v, "F4": f4}


def fit_plane(points: np.ndarray) -> tuple[Plane, float]:
    """3D 점군(N×3, 동·북·표고 m — 예: 드론 점군에서 선택한 절리면) → (평면, RMS 잔차 m)."""
    p = np.asarray(points, float)
    mu = p.mean(0)
    _, sv, vt = np.linalg.svd(p - mu, full_matrices=False)
    n = vt[2]
    if n[2] < 0:
        n = -n  # 상향 법선
    dip = math.degrees(math.acos(min(1.0, abs(n[2]))))
    dipdir = math.degrees(math.atan2(n[0], n[1])) % 360
    rms = float(sv[2] / math.sqrt(len(p)))
    return Plane(round(dip, 1), round(dipdir, 1) % 360), rms


# ── 평사투영 (하반구 등면적) ──────────────────────────────────────
def _proj(trend: float, plunge: float, R: float) -> tuple[float, float]:
    r = R * math.sqrt(2) * math.sin(math.radians(90 - plunge) / 2)
    return r * math.sin(math.radians(trend)), -r * math.cos(math.radians(trend))


def _great_circle(p: Plane, R: float) -> str:
    """평면 위 선 v(a) = cos(a)·주향 + sin(a)·경사벡터 (a=0…180°) 를 투영 → 대원."""
    st = math.radians(p.dip_dir - 90)
    s_vec = np.array([math.sin(st), math.cos(st), 0.0])
    d_vec = p.dip_vector()
    pts = []
    for a in np.radians(np.linspace(0, 180, 61)):
        v = math.cos(a) * s_vec + math.sin(a) * d_vec
        t = math.degrees(math.atan2(v[0], v[1])) % 360
        pl = math.degrees(math.asin(max(-1.0, min(1.0, -v[2]))))
        pts.append(_proj(t, pl, R))
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


PALETTE = ["#1565c0", "#2e7d32", "#6a1b9a", "#00838f", "#ad1457", "#5d4037"]


def stereonet_svg(face: Plane, joints: list[Plane], friction_deg: float, size: int = 360,
                  wedges: list[dict] | None = None) -> str:
    R = size / 2 - 28
    c = size / 2
    g = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size + 40}" width="{size}" '
         f'font-family="Noto Sans KR, sans-serif" font-size="11">',
         f'<g transform="translate({c},{c})">',
         f'<circle r="{R}" fill="#fff" stroke="#333" stroke-width="1.2"/>']
    for deg in range(0, 360, 10):
        x, y = math.sin(math.radians(deg)), -math.cos(math.radians(deg))
        L = 6 if deg % 90 else 10
        g.append(f'<line x1="{x * R:.1f}" y1="{y * R:.1f}" x2="{x * (R + L):.1f}" y2="{y * (R + L):.1f}" stroke="#333"/>')
    g.append(f'<text x="0" y="{-R - 13}" text-anchor="middle" font-weight="700">N</text>')
    # 마찰원 (극점 기준: 극이 이 원 밖이면 평면 경사 > φ)
    rf = R * math.sqrt(2) * math.sin(math.radians(friction_deg) / 2)
    g.append(f'<circle r="{rf:.1f}" fill="none" stroke="#c62828" stroke-dasharray="5 4"/>')
    # 사면
    g.append(f'<polyline points="{_great_circle(face, R)}" fill="none" stroke="#111" stroke-width="2.4"/>')
    for i, j in enumerate(joints):
        col = PALETTE[i % len(PALETTE)]
        g.append(f'<polyline points="{_great_circle(j, R)}" fill="none" stroke="{col}" stroke-width="1.6"/>')
        px, py = _proj((j.dip_dir + 180) % 360, 90 - j.dip, R)
        g.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{col}"/>'
                 f'<text x="{px + 6:.1f}" y="{py - 5:.1f}" fill="{col}">{j.name}</text>')
    for w in wedges or []:
        x, y = _proj(w["trend"], w["plunge"], R)
        col = "#c62828" if w["possible"] else "#757575"
        g.append(f'<rect x="{x - 3.5:.1f}" y="{y - 3.5:.1f}" width="7" height="7" fill="{col}" transform="rotate(45 {x:.1f} {y:.1f})"/>')
    g.append("</g>")
    y0 = size + 6
    g.append(f'<g transform="translate(8,{y0})"><line x1="0" y1="6" x2="18" y2="6" stroke="#111" stroke-width="2.4"/>'
             f'<text x="22" y="10">사면 {face.dip:g}/{face.dip_dir:03.0f}</text>'
             f'<line x1="120" y1="6" x2="138" y2="6" stroke="#c62828" stroke-dasharray="5 4"/>'
             f'<text x="142" y="10">마찰각 φ={friction_deg:g}°</text>'
             f'<rect x="232" y="2" width="7" height="7" fill="#c62828" transform="rotate(45 235.5 5.5)"/>'
             f'<text x="244" y="10">쐐기 교선</text></g>')
    g.append(f'<text x="8" y="{y0 + 28}" fill="#666">하반구 등면적 투영 · 원=극점 · 선=대원</text></svg>')
    return "".join(g)
