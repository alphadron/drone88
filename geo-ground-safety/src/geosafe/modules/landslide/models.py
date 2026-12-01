"""산사태·사면 취약성 모델.

* ``WeightedIndex``   : 인자별 퍼지 소속함수 × 가중치(AHP 가정값) — 학습 없이 동작하는 baseline
* ``infinite_slope_fs``: 무한사면 안전율 + 강우 포화도(SHALSTAB형) — 강우 실시간 연동 물리 검증층
* ``UNetOnnx``        : G12 형 회귀 U-Net (학습 후 ONNX 내보내기) — 가중치가 있으면 자동 사용
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from geosafe.ml.backends import BackendInfo, find_weights, onnx_session

#: 암종별 풍화·붕괴 민감도 (0–1, 국내 산사태 연구 경향을 반영한 가정값 — 이력자료로 보정 필요)
LITHO_SUSCEPT = {"화강암": 0.6, "편마암": 0.6, "편암": 0.65, "셰일": 0.7, "이암": 0.7, "사암": 0.5,
                 "석회암": 0.4, "안산암": 0.4, "현무암": 0.35, "충적층": 0.3}

DEFAULT_WEIGHTS = {"slope": 0.35, "lithology": 0.15, "twi": 0.15, "curvature": 0.10, "fault": 0.15, "tpi": 0.05,
                   "landcover": 0.05}

#: U-Net 입력 채널 표준 순서 (학습 스크립트 tools/train_landslide_unet.py 와 동일)
CHANNELS = ["slope", "aspect_sin", "aspect_cos", "plan_curv", "profile_curv", "twi", "spi", "tpi", "lithology",
            "fault_dist", "ndvi"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class WeightedIndex:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    info: BackendInfo = field(default_factory=lambda: BackendInfo(
        "baseline:weighted-index(AHP)", "baseline", "landslide-wi-0.1",
        "퍼지 소속함수·가중치는 가정값. 산사태 이력(AUC) 검증 후 보정 또는 U-Net 으로 대체"))

    def memberships(self, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        m = {
            "slope": sigmoid((f["slope"] - 28.0) / 5.0),
            "lithology": f["lithology"],
            "twi": np.clip((f["twi"] - 4.0) / 8.0, 0, 1),
            "curvature": sigmoid(-f["plan_curv"] * 60.0),
            "fault": np.exp(-f["fault_dist"] / 150.0),
            "tpi": sigmoid(-f["tpi"] / 2.0) * 0.6 + 0.2,
        }
        if "ndvi" in f and np.isfinite(f["ndvi"]).any():
            m["landcover"] = np.clip(1.0 - (f["ndvi"] + 0.1) / 0.8, 0, 1)
        return m

    def predict(self, f: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        m = self.memberships(f)
        w = {k: v for k, v in self.weights.items() if k in m}
        tot = sum(w.values())
        return sum(w[k] * m[k] for k in w) / tot, m


def infinite_slope_fs(slope_deg: np.ndarray, sca: np.ndarray, rain_mm_day: float, c_kpa: float = 5.0,
                      phi_deg: float = 32.0, gamma: float = 19.0, depth_m: float = 2.0,
                      transmissivity: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """(안전율 FS, 포화비 m). m = min(1, R·a/(T·b·sinβ)) — Montgomery & Dietrich(1994) 정상상태 수문."""
    b = np.radians(np.clip(slope_deg, 0.5, 89.0))
    m = np.clip((rain_mm_day / 1000.0) * sca / (transmissivity * np.sin(b)), 0.0, 1.0)
    gw = 9.81
    fs = (c_kpa + (gamma - m * gw) * depth_m * np.cos(b) ** 2 * np.tan(np.radians(phi_deg))) / (
        gamma * depth_m * np.sin(b) * np.cos(b))
    return np.minimum(fs, 10.0), m


def fs_hazard(fs: np.ndarray) -> np.ndarray:
    """FS ≤ 1.0 → 1, FS ≥ 2.0 → 0 선형."""
    return np.clip((2.0 - fs) / 1.0, 0.0, 1.0)


class UNetOnnx:
    """`models/landslide_unet.onnx` (+ 선택 `landslide_unet.json`: {"channels": [...], "mean": [...], "std": [...]})."""

    def __init__(self, sess, spec: dict) -> None:  # type: ignore[no-untyped-def]
        self.sess = sess
        self.channels = spec.get("channels", CHANNELS)
        self.mean = np.array(spec.get("mean", [0.0] * len(self.channels)), np.float32)
        self.std = np.array(spec.get("std", [1.0] * len(self.channels)), np.float32)
        self.info = BackendInfo("onnx:landslide_unet.onnx", "learned", spec.get("version", "landslide-unet"),
                                "G12 형 Modified U-Net 회귀 모델")

    @classmethod
    def load(cls) -> "UNetOnnx | None":
        p = find_weights("landslide_unet.onnx")
        if p is None or (sess := onnx_session(p)) is None:
            return None
        sp = p.with_suffix(".json")
        spec = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
        return cls(sess, spec)

    def stack(self, f: dict[str, np.ndarray]) -> np.ndarray:
        a = np.radians(f["aspect"])
        src = {**f, "aspect_sin": np.sin(a), "aspect_cos": np.cos(a)}
        h, w = f["slope"].shape
        x = np.stack([np.nan_to_num(src.get(c, np.zeros((h, w)))).astype(np.float32) for c in self.channels])
        return (x - self.mean[:, None, None]) / self.std[:, None, None]

    def predict(self, f: dict[str, np.ndarray]) -> np.ndarray:
        x = self.stack(f)
        c, h, w = x.shape
        H, W = -(-h // 16) * 16, -(-w // 16) * 16
        xp = np.pad(x, ((0, 0), (0, H - h), (0, W - w)), mode="reflect")[None]
        y = self.sess.run(None, {self.sess.get_inputs()[0].name: xp})[0]
        return np.clip(np.asarray(y).reshape(H, W)[:h, :w], 0.0, 1.0)
