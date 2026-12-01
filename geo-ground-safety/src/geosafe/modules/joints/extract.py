"""암반 사진 절리선 자동 추출.

전수조사 C31(R-DoGAN, IoU 0.453) 을 벤치마크로 삼되, 학습 가중치가 없는 1차 프로토타입에서는
**다중스케일 Hessian 능선(ridge) 필터 + DoG 경계 보강**의 결정론적 baseline 으로 동작한다.
`models/joints_seg.onnx` (입력 1×1×256×256 또는 1×3×256×256, 출력 확률맵) 이 있으면 학습 모델로 자동 전환된다.

처리 흐름
1. 휘도 정규화(2–98 백분위) → 2. DoG 피라미드 경계 + Hessian 고유값(어두운 선) 응답
3. 이력(hysteresis) 이진화 → 4. 세선화(Zhang–Suen) → 5. 반복 Hough 직선 추출·공선 병합 → 절리 트레이스
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from geosafe.ml.backends import BackendInfo, find_weights, onnx_session

BASELINE = BackendInfo("baseline:hessian-ridge+DoG", "baseline", "joints-baseline-0.1",
                       "학습 가중치 없이 동작하는 결정론적 필터. 학습 모델(ONNX) 확보 시 자동 대체")


@dataclass
class ExtractParams:
    scales: tuple[float, ...] = (1.5, 2.5, 4.0)
    sensitivity: float = 1.0  # 1 보다 크면 더 많은 선을 검출
    min_trace_px: int = 25  # 최소 트레이스 길이 (px)
    gap_px: float = 6.0  # 한 트레이스로 잇는 최대 끊김 (px)
    max_side: int = 1024  # 처리 해상도 상한


@dataclass
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float
    support_px: int  # 세선화 화소 수 (검출 신뢰 근거)

    @property
    def length(self) -> float:
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))

    @property
    def angle_deg(self) -> float:
        """영상 좌표에서 수평축 기준 반시계 각도(0–180°, 영상 '위' 방향이 +)."""
        return float(np.degrees(np.arctan2(-(self.y2 - self.y1), self.x2 - self.x1)) % 180.0)


@dataclass
class Extraction:
    segments: list[Segment]
    mask: np.ndarray  # 세선화된 절리 화소 (bool, 처리 해상도)
    prob: np.ndarray  # 0..1 응답 맵
    scale: float  # 원본 대비 처리 해상도 배율
    backend: BackendInfo
    notes: list[str] = field(default_factory=list)


# ── 필터 ─────────────────────────────────────────────────────────
def normalize(g: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(g, (2, 98))
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def ridge_response(g: np.ndarray, scales: tuple[float, ...]) -> np.ndarray:
    """어두운 선형 구조(절리 틈) 응답 — Frangi 형 vesselness 의 최대값 (스케일 정규화)."""
    best = np.zeros_like(g)
    for s in scales:
        hxx = ndi.gaussian_filter(g, s, order=(0, 2)) * s * s
        hyy = ndi.gaussian_filter(g, s, order=(2, 0)) * s * s
        hxy = ndi.gaussian_filter(g, s, order=(1, 1)) * s * s
        tmp = np.sqrt((hxx - hyy) ** 2 + 4 * hxy ** 2)
        l1 = 0.5 * (hxx + hyy + tmp)  # 큰 고유값 (어두운 선을 가로지르는 곡률 > 0)
        l2 = 0.5 * (hxx + hyy - tmp)
        rb = np.abs(l2) / (np.abs(l1) + 1e-9)
        ss = np.sqrt(l1 ** 2 + l2 ** 2)
        c = 0.5 * ss.max() + 1e-9
        v = np.exp(-(rb ** 2) / 0.5) * (1 - np.exp(-(ss ** 2) / (2 * c * c)))
        v[l1 <= 0] = 0.0
        best = np.maximum(best, v)
    return best / (np.percentile(best, 99.5) + 1e-9)


def dog_edges(g: np.ndarray, s1: float = 1.0, k: float = 1.6, levels: int = 3) -> np.ndarray:
    """DoG 피라미드 (C31 의 SIFT 착안 다중스케일 입력) — 어두운 선에서 양수."""
    acc = np.zeros_like(g)
    s = s1
    for _ in range(levels):
        acc += np.clip(ndi.gaussian_filter(g, s * k) - ndi.gaussian_filter(g, s), 0, None)
        s *= k
    return acc / (np.percentile(acc, 99.5) + 1e-9)


def hysteresis(r: np.ndarray, high: float, low: float) -> np.ndarray:
    lab, n = ndi.label(r >= low, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros_like(r, bool)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[r >= high])] = True
    keep[0] = False
    return keep[lab]


def thin(mask: np.ndarray, max_iter: int = 60) -> np.ndarray:
    """Zhang–Suen 세선화 (numpy 벡터화)."""
    m = np.pad(mask.astype(np.uint8), 1)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p2, p3, p4 = m[:-2, 1:-1], m[:-2, 2:], m[1:-1, 2:]
            p5, p6, p7 = m[2:, 2:], m[2:, 1:-1], m[2:, :-2]
            p8, p9 = m[1:-1, :-2], m[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            b = sum(nb)  # 이웃 수
            seq = nb + [p2]
            a = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            c = m[1:-1, 1:-1] == 1
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            rm = c & (b >= 2) & (b <= 6) & (a == 1) & cond
            if rm.any():
                m[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            break
    return m[1:-1, 1:-1].astype(bool)


# ── 직선 분할 ─────────────────────────────────────────────────────
def _fit(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
    d = vt[0]
    t = (pts - mu) @ d
    resid = np.abs((pts - mu) @ np.array([-d[1], d[0]]))
    return mu, d, np.c_[t, resid]


def hough_segments(pts: np.ndarray, min_px: int, tol: float = 1.5, gap_px: float = 6.0,
                   max_lines: int = 400) -> list[Segment]:
    """세선화 화소(N×2, x/y) → 직선 트레이스. 교차 절리에도 강건한 반복 Hough 추출.

    누적배열 최대 bin 의 직선 주변 화소를 모아 간격(gap) 기준으로 끊고, 충분히 길고 조밀한 구간만
    PCA 재적합하여 트레이스로 채택한 뒤 해당 화소의 투표를 제거한다.
    """
    if len(pts) < min_px:
        return []
    pts = pts.astype(float)
    th = np.radians(np.arange(0.0, 180.0, 1.0))
    cs, sn = np.cos(th), np.sin(th)
    D = int(np.ceil(np.abs(pts).max() * 1.5)) + 2
    rho = np.rint(pts[:, :1] * cs + pts[:, 1:] * sn).astype(int) + D  # N×180
    acc = np.zeros((len(th), 2 * D + 1), np.int32)
    cols = np.broadcast_to(np.arange(len(th)), rho.shape)
    np.add.at(acc, (cols.ravel(), rho.ravel()), 1)
    alive = np.ones(len(pts), bool)
    segs: list[Segment] = []
    min_votes = max(8, int(min_px * 0.6))
    for _ in range(max_lines * 4):
        ti, ri = np.unravel_index(int(acc.argmax()), acc.shape)
        if acc[ti, ri] < min_votes or len(segs) >= max_lines:
            break
        r0 = ri - D
        dist = np.abs(pts[:, 0] * cs[ti] + pts[:, 1] * sn[ti] - r0)
        idx = np.nonzero(alive & (dist <= tol))[0]
        d = np.array([-sn[ti], cs[ti]])
        t = pts[idx] @ d
        order = np.argsort(t)
        idx, t = idx[order], t[order]
        breaks = np.nonzero(np.diff(t) > gap_px)[0] + 1
        taken: list[np.ndarray] = []
        for run in np.split(np.arange(len(idx)), breaks):
            if len(run) < 3:
                continue
            span = t[run[-1]] - t[run[0]]
            if span >= min_px and len(run) >= 0.6 * span:
                rp = pts[idx[run]]
                mu = rp.mean(0)
                _, _, vt = np.linalg.svd(rp - mu, full_matrices=False)
                dd = vt[0]
                tt = (rp - mu) @ dd
                a, b = mu + dd * tt.min(), mu + dd * tt.max()
                segs.append(Segment(float(a[0]), float(a[1]), float(b[0]), float(b[1]), int(len(run))))
                taken.append(idx[run])
        if taken:
            rm = np.concatenate(taken)
            alive[rm] = False
            np.subtract.at(acc, (cols[rm].ravel(), rho[rm].ravel()), 1)
        else:  # 채택 구간이 없으면 해당 bin 주변을 억제해 무한 반복 방지
            acc[max(ti - 1, 0):ti + 2, max(ri - 1, 0):ri + 2] = 0
    return segs


def merge_collinear(segs: list[Segment], ang_tol: float = 6.0, gap_px: float = 12.0, off_px: float = 3.0) -> list[Segment]:
    """같은 절리가 끊겨 검출된 조각을 하나로 병합(방향·연장선 거리·간격 기준)."""
    segs = sorted(segs, key=lambda s: -s.length)
    out: list[Segment] = []
    for s in segs:
        merged = False
        for i, o in enumerate(out):
            da = abs((s.angle_deg - o.angle_deg + 90) % 180 - 90)
            if da > ang_tol:
                continue
            p = np.array([[s.x1, s.y1], [s.x2, s.y2], [o.x1, o.y1], [o.x2, o.y2]], float)
            mu, d, tr = _fit(p)
            if tr[:, 1].max() > off_px:
                continue
            to = np.sort(tr[2:, 0])
            ts = np.sort(tr[:2, 0])
            gap = max(ts[0] - to[1], to[0] - ts[1], 0.0)
            if gap > gap_px:
                continue
            a, b = mu + d * tr[:, 0].min(), mu + d * tr[:, 0].max()
            out[i] = Segment(float(a[0]), float(a[1]), float(b[0]), float(b[1]), o.support_px + s.support_px)
            merged = True
            break
        if not merged:
            out.append(s)
    return out


# ── 백엔드 ───────────────────────────────────────────────────────
def _onnx_prob(sess, g: np.ndarray, tile: int = 256) -> np.ndarray:  # type: ignore[no-untyped-def]
    inp = sess.get_inputs()[0]
    ch = inp.shape[1] if isinstance(inp.shape[1], int) else 1
    h, w = g.shape
    H, W = -(-h // tile) * tile, -(-w // tile) * tile
    pad = np.pad(g, ((0, H - h), (0, W - w)), mode="reflect")
    out = np.zeros_like(pad)
    for r in range(0, H, tile):
        for c in range(0, W, tile):
            x = pad[r:r + tile, c:c + tile][None, None].astype(np.float32)
            if ch == 3:
                x = np.repeat(x, 3, axis=1)
            y = sess.run(None, {inp.name: x})[0]
            out[r:r + tile, c:c + tile] = np.asarray(y).reshape(-1, tile, tile)[-1]
    return out[:h, :w]


def extract(gray: np.ndarray, p: ExtractParams | None = None, use_learned: bool = True) -> Extraction:
    p = p or ExtractParams()
    h, w = gray.shape
    scale = min(1.0, p.max_side / max(h, w))
    g = ndi.zoom(gray, scale, order=1) if scale < 1.0 else gray.astype(np.float32)
    g = normalize(g)
    notes: list[str] = []
    backend = BASELINE
    prob = None
    wpath = find_weights("joints_seg.onnx") if use_learned else None
    if wpath is not None and (sess := onnx_session(wpath)) is not None:
        try:
            prob = _onnx_prob(sess, g)
            backend = BackendInfo(f"onnx:{wpath.name}", "learned", wpath.stem)
        except Exception as e:  # noqa: BLE001
            notes.append(f"학습모델 추론 실패로 baseline 사용: {e}")
    if prob is None:
        prob = np.clip(0.75 * ridge_response(g, p.scales) + 0.25 * dog_edges(g), 0, 1.5)
        prob = prob / (prob.max() + 1e-9)
        hi = float(np.clip(np.percentile(prob, 96.5) / p.sensitivity, 0.15, 0.9))
        binm = hysteresis(prob, hi, 0.45 * hi)
    else:
        binm = hysteresis(prob, 0.5 / p.sensitivity, 0.3 / p.sensitivity)
    # 작은 잡음 제거
    lab, n = ndi.label(binm, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(binm, lab, index=np.arange(1, n + 1))
        keep = np.r_[False, sizes >= p.min_trace_px]
        binm = keep[lab]
    sk = thin(binm)
    yy, xx = np.nonzero(sk)
    segs = merge_collinear(hough_segments(np.c_[xx, yy], p.min_trace_px, gap_px=p.gap_px))
    # 원본 해상도 좌표로 환산
    if scale < 1.0:
        segs = [Segment(s.x1 / scale, s.y1 / scale, s.x2 / scale, s.y2 / scale, s.support_px) for s in segs]
    return Extraction(segs, sk, prob.astype(np.float32), scale, backend, notes)


def rasterize_segments(segs: list[Segment], shape: tuple[int, int], width: int = 3) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.new("L", (shape[1], shape[0]), 0)
    dr = ImageDraw.Draw(im)
    for s in segs:
        dr.line([(s.x1, s.y1), (s.x2, s.y2)], fill=255, width=width)
    return np.asarray(im) > 0
