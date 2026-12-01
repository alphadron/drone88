"""DEM 지형인자 — 경사·경사향·곡률·D8 흐름누적·TWI·SPI·TPI (G12 입력 스택과 동일 계열).

모든 연산은 미터 단위 투영격자(EPSG:5186)에서 수행한다.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _fill_nan(z: np.ndarray) -> np.ndarray:
    if not np.isnan(z).any():
        return z
    idx = ndi.distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True)
    return z[tuple(idx)]


def derivatives(z: np.ndarray, cell: float) -> dict[str, np.ndarray]:
    """Zevenbergen–Thorne (1987) 2차 다항 근사."""
    z = _fill_nan(z.astype(np.float64))
    p = np.pad(z, 1, mode="edge")
    z1, z2, z3 = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    z4, z5, z6 = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    z7, z8, z9 = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    L = cell
    D = ((z4 + z6) / 2 - z5) / L ** 2
    E = ((z2 + z8) / 2 - z5) / L ** 2
    F = (-z1 + z3 + z7 - z9) / (4 * L ** 2)
    G = (-z4 + z6) / (2 * L)  # ∂z/∂x (동)
    H = (z2 - z8) / (2 * L)  # ∂z/∂y (북; 행이 위→아래이므로 부호 반전)
    slope = np.degrees(np.arctan(np.hypot(G, H)))
    aspect = (np.degrees(np.arctan2(-G, -H)) % 360.0)  # 내리막 방향 방위각
    g2 = G ** 2 + H ** 2 + 1e-12
    profile = -2 * (D * G ** 2 + E * H ** 2 + F * G * H) / g2
    plan = 2 * (D * H ** 2 + E * G ** 2 - F * G * H) / g2
    return {"slope": slope, "aspect": aspect, "profile_curv": profile, "plan_curv": plan}


_D8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def flow_accumulation(z: np.ndarray) -> np.ndarray:
    """D8 흐름누적(셀 수). 높은 셀부터 최급경사 이웃으로 흘려보낸다."""
    z = _fill_nan(z.astype(np.float64))
    h, w = z.shape
    p = np.pad(z, 1, mode="edge")
    drops = np.stack([(z - p[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]) / (np.hypot(dr, dc)) for dr, dc in _D8])
    best = drops.argmax(0)
    has = drops.max(0) > 0
    acc = np.ones(h * w)
    order = np.argsort(-z, axis=None)
    rr, cc = np.divmod(order, w)
    for i, r, c in zip(order, rr, cc):
        if not has[r, c]:
            continue
        dr, dc = _D8[best[r, c]]
        r2, c2 = r + dr, c + dc
        if 0 <= r2 < h and 0 <= c2 < w:
            acc[r2 * w + c2] += acc[i]
    return acc.reshape(h, w)


def terrain_factors(z: np.ndarray, cell: float) -> dict[str, np.ndarray]:
    f = derivatives(z, cell)
    acc = flow_accumulation(z)
    sca = acc * cell  # 비유역면적 a/b (m)
    tanb = np.tan(np.radians(np.maximum(f["slope"], 0.1)))
    f["sca"] = sca
    f["twi"] = np.log(sca / tanb)
    f["spi"] = np.log1p(sca * tanb)
    zf = _fill_nan(z.astype(np.float64))
    f["tpi"] = zf - ndi.uniform_filter(zf, size=max(3, int(round(60.0 / cell)) | 1), mode="nearest")
    return f


def synthetic_dem(x0: float, y0: float, n: int, cell: float, seed: int = 3) -> np.ndarray:
    """mock DEM — 북서→남동으로 낮아지는 구릉 + 계곡 + 대지 북측 급경사부(절토 가정)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] * cell
    L = n * cell
    z = 80 + 45 * (1 - xx / L) * (1 - yy / L)  # 북서 고지
    z += 18 * np.exp(-(((xx - 0.30 * L) ** 2) + ((yy - 0.25 * L) ** 2)) / (2 * (0.12 * L) ** 2))  # 봉우리
    z -= 10 * np.exp(-((xx - 0.65 * L - 0.25 * (yy - 0.5 * L)) ** 2) / (2 * (0.05 * L) ** 2))  # 계곡
    ridge = 1 / (1 + np.exp(-(0.44 * L - yy) / (0.015 * L)))  # 대지 북측 단차(급사면)
    z += 14 * ridge
    z += ndi.gaussian_filter(rng.normal(0, 1.2, (n, n)), 2)
    return z.astype(np.float32)
