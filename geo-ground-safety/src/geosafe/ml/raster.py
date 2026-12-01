"""절대좌표 래스터 격자 (내부 투영좌표계 EPSG:5186, m 단위).

픽셀 (r, c) 의 셀 중심 = (x0 + (c + 0.5)·cell, y0 − (r + 0.5)·cell)  — x0, y0 는 좌상단 모서리.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geosafe.modules.coords import crs as C


@dataclass
class Grid:
    data: np.ndarray
    x0: float  # 좌상단 X (m)
    y0: float  # 좌상단 Y (m)
    cell: float  # 셀 크기 (m)
    crs: str = "EPSG:5186"
    nodata: float = float("nan")

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape  # type: ignore[return-value]

    def like(self, data: np.ndarray) -> "Grid":
        return Grid(data, self.x0, self.y0, self.cell, self.crs)

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        h, w = self.shape
        xs = self.x0 + (np.arange(w) + 0.5) * self.cell
        ys = self.y0 - (np.arange(h) + 0.5) * self.cell
        return np.meshgrid(xs, ys)

    def bounds(self) -> tuple[float, float, float, float]:
        h, w = self.shape
        return self.x0, self.y0 - h * self.cell, self.x0 + w * self.cell, self.y0

    def rc(self, x: float, y: float) -> tuple[int, int]:
        return int((self.y0 - y) // self.cell), int((x - self.x0) // self.cell)

    def sample(self, x: float, y: float) -> float:
        r, c = self.rc(x, y)
        h, w = self.shape
        return float(self.data[r, c]) if 0 <= r < h and 0 <= c < w else float("nan")

    def bounds_wgs84(self) -> list[list[float]]:
        """folium ImageOverlay 용 [[south, west], [north, east]] (모서리 4점 변환 후 외접)."""
        xmin, ymin, xmax, ymax = self.bounds()
        pts = [C.transform_point(x, y, self.crs, "EPSG:4326") for x, y in
               ((xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax))]
        lons, lats = [p[0] for p in pts], [p[1] for p in pts]
        return [[min(lats), min(lons)], [max(lats), max(lons)]]


def read_esri_ascii(text: str, crs: str = "EPSG:5186") -> Grid:
    """ESRI ASCII Grid (.asc) 파서 — 드론 DSM·수치표고모델을 텍스트로 받을 때 사용."""
    lines = text.strip().splitlines()
    hdr: dict[str, float] = {}
    i = 0
    while i < len(lines) and lines[i].split() and lines[i].split()[0][0].isalpha():
        k, v = lines[i].split()[:2]
        hdr[k.lower()] = float(v)
        i += 1
    ncols, nrows, cell = int(hdr["ncols"]), int(hdr["nrows"]), hdr["cellsize"]
    xll = hdr.get("xllcorner", hdr.get("xllcenter", 0.0) - cell / 2)
    yll = hdr.get("yllcorner", hdr.get("yllcenter", 0.0) - cell / 2)
    arr = np.array(" ".join(lines[i:]).split(), dtype=np.float32).reshape(nrows, ncols)
    nod = hdr.get("nodata_value")
    if nod is not None:
        arr[arr == nod] = np.nan
    return Grid(arr, xll, yll + nrows * cell, cell, crs)


def colorize(values: np.ndarray, stops: list[tuple[float, str]], alpha: int = 170) -> np.ndarray:
    """0..1 값 → RGBA uint8 (선형 보간 컬러맵). NaN 은 투명."""
    v = np.clip(np.nan_to_num(values, nan=-1.0), -1.0, 1.0)
    pos = np.array([s for s, _ in stops])
    cols = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in stops], float)
    out = np.zeros(values.shape + (4,), np.uint8)
    for ch in range(3):
        out[..., ch] = np.interp(v, pos, cols[:, ch]).astype(np.uint8)
    out[..., 3] = np.where(np.isnan(values), 0, alpha)
    return out


#: 취약성(0 낮음 → 1 높음) 표준 색상 (녹 → 황 → 주황 → 적)
SUSCEPTIBILITY_STOPS = [(0.0, "#1a9850"), (0.35, "#a6d96a"), (0.5, "#fee08b"), (0.7, "#fc8d59"), (1.0, "#d73027")]
