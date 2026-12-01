"""합성 암반면 영상 생성기 — 시연·자체 벤치마크용 (정답 마스크 포함, 시드 고정).

실제 학습·검증은 KIGAM 암반 이미지(C31, 150장)·자체 드론 촬영 영상으로 대체한다.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


def rock_face(h: int = 512, w: int = 768, sets: tuple[tuple[float, float], ...] = ((35.0, 70.0), (125.0, 95.0)),
              seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """(RGB uint8, 정답 절리 마스크 bool). sets = ((영상각°, 간격 px), ...)."""
    rng = np.random.default_rng(seed)
    base = sum(ndi.gaussian_filter(rng.normal(size=(h, w)), s) * s ** 0.8 for s in (1, 3, 8, 24))
    base = (base - base.min()) / (np.ptp(base) + 1e-9)
    tone = 0.55 + 0.30 * (base - 0.5)
    im = Image.new("L", (w, h), 0)
    truth = Image.new("L", (w, h), 0)
    dr, dt = ImageDraw.Draw(im), ImageDraw.Draw(truth)
    diag = float(np.hypot(h, w))
    for ang, spacing in sets:
        a = np.radians(ang)
        d = np.array([np.cos(a), -np.sin(a)])  # 영상 좌표 (y 아래)
        nrm = np.array([-d[1], d[0]])
        c = np.array([w / 2, h / 2])
        for off in np.arange(-diag / 2, diag / 2, spacing) + rng.uniform(0, spacing):
            # 불연속(끊김) 있는 트레이스: 2~3 조각
            t0 = -diag / 2
            while t0 < diag / 2:
                seg_len = rng.uniform(0.25, 0.7) * diag
                p1 = c + nrm * (off + rng.normal(0, 2)) + d * t0
                p2 = p1 + d * seg_len
                wid = int(rng.integers(2, 5))
                dr.line([tuple(p1), tuple(p2)], fill=int(rng.integers(150, 230)), width=wid)
                dt.line([tuple(p1), tuple(p2)], fill=255, width=3)
                t0 += seg_len + rng.uniform(0.05, 0.25) * diag
    lines = ndi.gaussian_filter(np.asarray(im, float) / 255.0, 0.8)
    g = np.clip(tone - 0.45 * lines + rng.normal(0, 0.025, (h, w)), 0, 1)
    rgb = np.stack([g * 0.98 + 0.02, g * 0.93 + 0.03, g * 0.86 + 0.04], -1)
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    t = np.asarray(truth) > 0
    t &= np.ones_like(t)  # 영상 범위로 잘림
    return rgb, t
