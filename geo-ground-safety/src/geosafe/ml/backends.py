"""학습 모델 백엔드 탐색·로딩.

모델 가중치는 ``GEOSAFE_MODEL_DIR`` (기본 ``./models``) 아래에 기능별 파일명으로 둔다.
가중치가 없거나 런타임이 설치되지 않았으면 ``None`` 을 돌려주고, 각 모듈은 baseline 으로 동작한다.

| 기능 | 파일명 (우선순위 순) | 런타임 |
|---|---|---|
| 절리선 분할 | joints_seg.onnx | onnxruntime |
| 산사태 취약성 U-Net | landslide_unet.onnx | onnxruntime |
| 암석 판별 YOLO | rockid_yolo.onnx, rockid_yolo.pt | onnxruntime / ultralytics |
"""

from __future__ import annotations

import logging
import os
import pathlib
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("geosafe.ml")


def model_dir() -> pathlib.Path:
    return pathlib.Path(os.environ.get("GEOSAFE_MODEL_DIR", "models")).resolve()


def find_weights(*names: str) -> pathlib.Path | None:
    d = model_dir()
    for n in names:
        p = d / n
        if p.is_file():
            return p
    return None


@dataclass
class BackendInfo:
    name: str  # 예: "onnx:joints_seg.onnx", "baseline:hessian-ridge"
    kind: str  # "learned" | "baseline" | "hosted"
    model_version: str
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "model_version": self.model_version, "note": self.note}


def onnx_session(path: pathlib.Path) -> Any | None:
    try:
        import onnxruntime as ort  # 지연 import
    except ImportError:
        log.info("onnxruntime 미설치 — %s 사용 불가", path.name)
        return None
    try:
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001
        log.warning("ONNX 모델 로딩 실패 %s: %s", path, e)
        return None
