"""암석 사진 색상·조직 특징 (학습 없이 계산 가능한 설명형 특징 9종)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

FEATURE_NAMES = ["brightness", "saturation", "warm_hue", "speckle", "fine_texture", "coherence",
                 "clast_heterogeneity", "dark_fraction", "light_fraction"]


def rgb_to_hsv(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = a.astype(np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn + 1e-9
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return h, s, mx


def features(rgb: np.ndarray, size: int = 384) -> np.ndarray:
    h0, w0 = rgb.shape[:2]
    sc = size / max(h0, w0)
    if sc < 1:
        rgb = ndi.zoom(rgb, (sc, sc, 1), order=1)
    hue, sat, val = rgb_to_hsv(rgb)
    g = rgb.astype(np.float32).mean(-1) / 255.0
    bright = float(np.median(val))
    satm = float(np.median(sat))
    w = sat * (val > 0.15)
    warm = float((w * ((hue >= 10) & (hue <= 55))).sum() / (w.sum() + 1e-9))  # 황·갈색 계열 비율
    speckle = float(np.abs(g - ndi.gaussian_filter(g, 2.0)).mean() * 10)  # 반점(결정 입자) 대비
    fine = float(np.abs(ndi.gaussian_filter(g, 1.0) - ndi.gaussian_filter(g, 3.0)).mean() * 10)
    gx, gy = ndi.sobel(ndi.gaussian_filter(g, 1.0), 1), ndi.sobel(ndi.gaussian_filter(g, 1.0), 0)
    jxx, jyy, jxy = (ndi.gaussian_filter(v, 6.0) for v in (gx * gx, gy * gy, gx * gy))
    coh = float((np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)).mean())  # 엽리·호상 구조
    blk = ndi.gaussian_filter(g, 10.0)
    clast = float(blk.std() / (g.std() + 1e-9))  # 큰 자갈(역) 크기의 불균질
    return np.array([bright, satm, warm, speckle, fine, coh, clast, float((g < 0.3).mean()), float((g > 0.7).mean())])
