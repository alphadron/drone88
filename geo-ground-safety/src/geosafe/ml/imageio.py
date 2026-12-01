"""영상 입출력 — base64/바이트 → numpy, EXIF GPS 절대좌표 추출, PNG 인코딩."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import ExifTags, Image


class ImageDecodeError(ValueError):
    pass


@dataclass
class GeoTag:
    """사진 촬영 위치 (EXIF GPS). lon/lat 은 WGS84, alt 는 m."""

    lon: float
    lat: float
    alt: float | None = None
    source: str = "EXIF"


def decode_image(data: bytes | str, max_side: int = 2048) -> tuple[np.ndarray, GeoTag | None]:
    """바이트 또는 base64 문자열 → (H×W×3 uint8 RGB, GeoTag|None). 긴 변을 ``max_side`` 로 축소."""
    if isinstance(data, str):
        s = data.split(",", 1)[1] if data.startswith("data:") else data
        try:
            data = base64.b64decode(s, validate=False)
        except Exception as e:  # noqa: BLE001
            raise ImageDecodeError(f"base64 디코딩 실패: {e}") from e
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as e:  # noqa: BLE001
        raise ImageDecodeError(f"이미지를 읽을 수 없습니다: {e}") from e
    tag = read_gps(im)
    im = im.convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return np.asarray(im, dtype=np.uint8), tag


def _dms(v: Any) -> float:
    d, m, s = (float(x) for x in v)
    return d + m / 60.0 + s / 3600.0


def read_gps(im: Image.Image) -> GeoTag | None:
    try:
        exif = im.getexif()
        gps = exif.get_ifd(0x8825) if exif else None
    except Exception:  # noqa: BLE001
        return None
    if not gps:
        return None
    g = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
    try:
        lat = _dms(g["GPSLatitude"]) * (-1 if g.get("GPSLatitudeRef", "N") == "S" else 1)
        lon = _dms(g["GPSLongitude"]) * (-1 if g.get("GPSLongitudeRef", "E") == "W" else 1)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    alt = float(g["GPSAltitude"]) if "GPSAltitude" in g else None
    return GeoTag(lon=lon, lat=lat, alt=alt)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 → 0..1 float 휘도."""
    a = rgb.astype(np.float32) / 255.0
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def png_b64(arr: np.ndarray) -> str:
    return base64.b64encode(png_bytes(arr)).decode()


def encode_b64(rgb: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()
