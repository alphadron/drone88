"""합성 암석 사진 (시연·회귀테스트용, 시드 고정). 실제 성능 검증은 KIGAM 암석 사진 DOI 데이터셋으로 한다."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def rock_photo(kind: str, n: int = 320, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)

    def noise(s: float) -> np.ndarray:
        z = ndi.gaussian_filter(rng.normal(size=(n, n)), s)
        return (z - z.mean()) / (z.std() + 1e-9)

    if kind == "granite":  # 밝은 바탕 + 흑운모·장석 반점
        base = np.full((n, n, 3), [0.78, 0.72, 0.70])
        spots = noise(1.2)
        base[spots > 1.1] = [0.12, 0.12, 0.12]
        base[(spots < -1.2)] = [0.88, 0.66, 0.62]
    elif kind == "basalt":
        base = np.full((n, n, 3), 0.22) + 0.03 * noise(1.5)[..., None]
    elif kind == "gneiss":  # 호상 띠
        yy, xx = np.mgrid[0:n, 0:n]
        band = np.sin((xx * 0.5 + yy * 0.85) / 4.0 + 0.6 * noise(12)) > 0.2
        base = np.where(band[..., None], [0.25, 0.24, 0.26], [0.75, 0.73, 0.72]) + 0.04 * noise(1)[..., None]
    elif kind == "sandstone":
        base = np.full((n, n, 3), [0.72, 0.58, 0.38]) + 0.03 * noise(1.0)[..., None]
    elif kind == "mudstone":
        base = np.full((n, n, 3), [0.42, 0.43, 0.44]) + 0.015 * noise(4)[..., None]
    else:  # conglomerate — 큰 원마 자갈
        base = np.full((n, n, 3), [0.55, 0.50, 0.44]) + 0.03 * noise(1)[..., None]
        yy, xx = np.mgrid[0:n, 0:n]
        for _ in range(28):
            cy, cx, r = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(12, 34)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
            base[m] = rng.uniform(0.15, 0.9, 3)
    return (np.clip(base, 0, 1) * 255).astype(np.uint8)
