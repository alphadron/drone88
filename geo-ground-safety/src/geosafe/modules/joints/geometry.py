"""절리 트레이스 정량화 — 방향군 분류, 수직간격·빈도, 트레이스 밀도(P21), RQD 추정, 3D 방향 환산.

좌표 규약
* 영상 각도 θ: 영상 수평축(오른쪽)에서 영상 '위' 방향으로 반시계(0–180°, 축자료)
* 3D: ENU (x=동, y=북, z=위), 방위각은 북에서 시계방향
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .extract import Segment


@dataclass
class JointSet:
    set_id: str
    mean_angle_deg: float  # 영상 각도
    count: int
    total_length_px: float
    mean_trace_px: float
    spacing_px: float | None  # 직교 스캔라인 평균 간격
    members: list[int]  # segments 인덱스


def _axial_peaks(angles: np.ndarray, weights: np.ndarray, min_frac: float = 0.12, bw: float = 8.0) -> list[float]:
    """축자료(0–180°) 길이가중 KDE 의 극대값 → 방향군 중심."""
    grid = np.arange(0.0, 180.0, 1.0)
    diff = (grid[:, None] - angles[None, :] + 90.0) % 180.0 - 90.0
    dens = (np.exp(-0.5 * (diff / bw) ** 2) * weights[None, :]).sum(1)
    dens /= dens.sum() + 1e-12
    peaks = []
    for i in range(len(grid)):
        if dens[i] >= dens[i - 1] and dens[i] >= dens[(i + 1) % len(grid)]:
            mass = dens[[(i + k) % len(grid) for k in range(-15, 16)]].sum()
            if mass >= min_frac:
                peaks.append((mass, grid[i]))
    peaks.sort(reverse=True)
    out: list[float] = []
    for _, a in peaks:
        if all(abs((a - b + 90) % 180 - 90) > 20 for b in out):
            out.append(float(a))
    return out[:4]


def set_spacing(segs: list[Segment], angle_deg: float, merge_px: float = 6.0) -> float | None:
    """방향군 평균 수직간격(px) — 트레이스 중점을 법선 방향으로 투영해 같은 절리(끊긴 조각)를 병합한 뒤
    인접 절리 간 거리의 중앙값. 스캔라인 교차법보다 트레이스 끊김(비지속성)에 강건하다."""
    if len(segs) < 2:
        return None
    a = np.radians(angle_deg)
    nrm = np.array([np.sin(a), np.cos(a)])  # 영상좌표(y 아래)에서 방향 (cos, -sin) 의 법선
    off = np.sort([np.dot(nrm, [(s.x1 + s.x2) / 2, (s.y1 + s.y2) / 2]) for s in segs])
    groups = [[off[0]]]
    for v in off[1:]:
        if v - groups[-1][-1] <= merge_px:
            groups[-1].append(v)
        else:
            groups.append([v])
    centers = np.array([np.mean(g) for g in groups])
    if len(centers) < 2:
        return None
    return float(np.median(np.diff(centers)))


def classify_sets(segs: list[Segment], shape: tuple[int, int]) -> list[JointSet]:
    if not segs:
        return []
    ang = np.array([s.angle_deg for s in segs])
    wt = np.array([s.length for s in segs])
    centers = _axial_peaks(ang, wt)
    if not centers:
        centers = [float(np.degrees(np.arctan2((wt * np.sin(np.radians(2 * ang))).sum(),
                                               (wt * np.cos(np.radians(2 * ang))).sum())) / 2 % 180)]
    dist = np.abs((ang[:, None] - np.array(centers)[None, :] + 90) % 180 - 90)
    lab = dist.argmin(1)
    out = []
    for k, cang in enumerate(centers):
        idx = [int(i) for i in np.nonzero((lab == k) & (dist[:, k] <= 25))[0]]
        if not idx:
            continue
        a = ang[idx]
        w = wt[idx]
        mean = float(np.degrees(np.arctan2((w * np.sin(np.radians(2 * a))).sum(), (w * np.cos(np.radians(2 * a))).sum())) / 2 % 180)
        out.append(JointSet(f"J{k + 1}", round(mean, 1), len(idx), float(w.sum()), float(w.mean()),
                            set_spacing([segs[i] for i in idx], mean), idx))
    return out


def rqd_priest_hudson(freq_per_m: float, threshold_m: float = 0.1) -> float:
    """Priest & Hudson (1976): RQD = 100·e^(−λt)(λt + 1), λ=절리빈도(/m), t=0.1 m."""
    x = freq_per_m * threshold_m
    return float(100.0 * np.exp(-x) * (x + 1.0))


def rqd_palmstrom(jv: float) -> float:
    """Palmström (2005): RQD = 110 − 2.5·Jv (0–100 으로 제한)."""
    return float(np.clip(110.0 - 2.5 * jv, 0.0, 100.0))


# ── 3D 방향 ──────────────────────────────────────────────────────
def _vec(trend: float, plunge: float) -> np.ndarray:
    t, p = np.radians(trend), np.radians(plunge)
    return np.array([np.sin(t) * np.cos(p), np.cos(t) * np.cos(p), -np.sin(p)])


def _trend_plunge(v: np.ndarray) -> tuple[float, float]:
    v = v / np.linalg.norm(v)
    if v[2] > 0:
        v = -v  # 하향(아래쪽) 표시
    return float(np.degrees(np.arctan2(v[0], v[1])) % 360), float(np.degrees(np.arcsin(-v[2])))


def face_trace_to_line(theta_deg: float, face_dip: float, face_dipdir: float) -> tuple[float, float]:
    """정면 촬영한 사면(dip/dipdir) 위 트레이스의 영상각 → 3D 선 방향(trend, plunge).

    관측자는 사면을 마주 보고(시선 방위 = dipdir+180) 영상 위쪽 = 사면 상향 경사 방향으로 가정한다.
    """
    right = np.array([np.sin(np.radians(face_dipdir - 90)), np.cos(np.radians(face_dipdir - 90)), 0.0])
    up = -_vec(face_dipdir, face_dip)
    th = np.radians(theta_deg)
    return _trend_plunge(np.cos(th) * right + np.sin(th) * up)


def plan_trace_to_strike(theta_deg: float, rotation_deg: float = 0.0) -> float:
    """정사영상(평면) 트레이스 영상각 → 주향 방위각(0–180). rotation = 영상 위쪽의 방위각."""
    return float((rotation_deg + 90.0 - theta_deg) % 180.0)
