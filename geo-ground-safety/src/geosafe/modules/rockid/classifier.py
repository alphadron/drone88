"""암석 판별 백엔드.

전수조사 C30(YOLOv5 + Jetson Nano, 6종 mAP 0.81) 과 같은 6개 클래스(KIGAM 암석 사진 DOI 데이터셋)를 쓴다.

우선순위
1. ``models/rockid_yolo.onnx`` (YOLOv5/v8 ONNX) — onnxruntime, 엣지(Jetson) 배포 동일 포맷
2. ``models/rockid_yolo.pt``  — ultralytics 설치 시
3. Roboflow 호스팅 추론 — ``ROBOFLOW_API_KEY`` + ``GEOSAFE_ROCKID_ROBOFLOW_MODEL``(예: project/3)
4. **반자동 baseline** — 설명형 특징 규칙 점수 + (확인 라벨이 쌓이면) 최근접 원형 kNN.
   상위 3개 후보를 제시하고 사용자 확인을 요구하며, 확인 라벨은 YOLO 학습 데이터로 저장된다.
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass

import numpy as np

from geosafe.ml.backends import BackendInfo, find_weights, onnx_session

from .features import FEATURE_NAMES

CLASSES = ["conglomerate", "sandstone", "mudstone", "basalt", "granite", "gneiss"]
KO = {"conglomerate": "역암", "sandstone": "사암", "mudstone": "이암", "basalt": "현무암", "granite": "화강암",
      "gneiss": "편마암"}
ROCK_GROUP = {"conglomerate": "퇴적암", "sandstone": "퇴적암", "mudstone": "퇴적암", "basalt": "화성암",
              "granite": "화성암", "gneiss": "변성암"}


@dataclass
class Detection:
    cls: str
    confidence: float
    bbox: list[float]  # x1, y1, x2, y2 (원본 px). 영상 전체 판별이면 [0,0,w,h]

    def as_dict(self) -> dict:
        return {"class": self.cls, "class_ko": KO.get(self.cls, self.cls), "group": ROCK_GROUP.get(self.cls, "-"),
                "confidence": round(self.confidence, 3), "bbox": [round(v, 1) for v in self.bbox]}


# ── 규칙 기반 사전점수 (설명 가능) ────────────────────────────────
def rule_scores(f: np.ndarray) -> dict[str, float]:
    d = dict(zip(FEATURE_NAMES, f))
    b, s, warm, spk, fine, coh, clast = (d[k] for k in ("brightness", "saturation", "warm_hue", "speckle",
                                                          "fine_texture", "coherence", "clast_heterogeneity"))

    def hi(x: float, a: float, w: float) -> float:
        return float(1 / (1 + np.exp(-(x - a) / w)))

    return {
        "basalt": hi(-b, -0.38, 0.05) * hi(-s, -0.25, 0.05) * (0.6 + 0.4 * hi(-spk, -0.6, 0.15)),
        "granite": hi(b, 0.5, 0.06) * hi(spk, 0.55, 0.12) * (1 - 0.6 * hi(coh, 0.45, 0.05)),
        "gneiss": hi(coh, 0.42, 0.04) * (0.5 + 0.5 * hi(spk, 0.4, 0.12)),
        "sandstone": hi(warm, 0.35, 0.1) * hi(b, 0.42, 0.06) * (1 - 0.5 * hi(spk, 0.8, 0.12)),
        "mudstone": hi(-fine, -0.35, 0.08) * hi(-s, -0.3, 0.06) * (1 - 0.6 * hi(b, 0.7, 0.05)) * (1 - 0.8 * hi(clast, 0.55, 0.06)),
        "conglomerate": hi(clast, 0.55, 0.06),
    }


def softmax(d: dict[str, float], t: float = 0.15) -> dict[str, float]:
    v = np.array([d[c] for c in CLASSES]) / t
    e = np.exp(v - v.max())
    return dict(zip(CLASSES, (e / e.sum()).tolist()))


class PrototypeKNN:
    """사용자 확인 라벨로 학습되는 최근접 이웃(표준화 특징, k=3). 데이터가 쌓일수록 규칙 점수보다 가중."""

    def __init__(self) -> None:
        self.X: list[np.ndarray] = []
        self.y: list[str] = []

    def add(self, f: np.ndarray, label: str) -> None:
        self.X.append(f)
        self.y.append(label)

    @property
    def ready(self) -> bool:
        return len(self.y) >= 6 and len(set(self.y)) >= 2

    def proba(self, f: np.ndarray, k: int = 3) -> dict[str, float]:
        X = np.array(self.X)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        dist = np.linalg.norm((X - mu) / sd - (f - mu) / sd, axis=1)
        idx = dist.argsort()[:k]
        p = {c: 0.0 for c in CLASSES}
        for i in idx:
            p[self.y[i]] += 1.0 / (dist[i] + 1e-3)
        s = sum(p.values())
        return {c: v / s for c, v in p.items()}


# ── YOLO ONNX ───────────────────────────────────────────────────
def letterbox(rgb: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    from PIL import Image

    h, w = rgb.shape[:2]
    r = size / max(h, w)
    im = Image.fromarray(rgb).resize((max(1, round(w * r)), max(1, round(h * r))))
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - im.height) // 2, (size - im.width) // 2
    canvas[top:top + im.height, left:left + im.width] = np.asarray(im)
    return canvas, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
        iou = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][iou < iou_thr]
    return keep


def parse_yolo(out: np.ndarray, nc: int, conf: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """YOLOv8 (1, 4+nc, N) 또는 YOLOv5 (1, N, 5+nc) 출력 → (xyxy, score, class)."""
    a = np.asarray(out)[0]
    if a.shape[0] == 4 + nc and a.shape[1] != 4 + nc:  # v8
        a = a.T
        boxes, cls_p = a[:, :4], a[:, 4:4 + nc]
    else:  # v5
        boxes, cls_p = a[:, :4], a[:, 5:5 + nc] * a[:, 4:5]
    cls = cls_p.argmax(1)
    score = cls_p.max(1)
    m = score >= conf
    b = boxes[m]
    xyxy = np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]
    return xyxy, score[m], cls[m]


class YoloOnnx:
    def __init__(self, sess, names: list[str], version: str) -> None:  # type: ignore[no-untyped-def]
        self.sess, self.names = sess, names
        self.info = BackendInfo("onnx:rockid_yolo.onnx", "learned", version, "C30 형 YOLO 암종 탐지")

    @classmethod
    def load(cls) -> "YoloOnnx | None":
        p = find_weights("rockid_yolo.onnx")
        if p is None or (sess := onnx_session(p)) is None:
            return None
        sp = p.with_suffix(".json")
        spec = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
        return cls(sess, spec.get("names", CLASSES), spec.get("version", "rockid-yolo"))

    def detect(self, rgb: np.ndarray, conf: float = 0.25) -> list[Detection]:
        inp = self.sess.get_inputs()[0]
        size = inp.shape[2] if isinstance(inp.shape[2], int) else 640
        img, r, (dx, dy) = letterbox(rgb, size)
        x = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.sess.run(None, {inp.name: x})[0]
        xyxy, sc, cl = parse_yolo(out, len(self.names), conf)
        dets = []
        for i in nms(xyxy, sc):
            b = (xyxy[i] - np.array([dx, dy, dx, dy])) / r
            dets.append(Detection(self.names[int(cl[i])], float(sc[i]), b.tolist()))
        return dets


class UltralyticsYolo:
    def __init__(self, model, version: str) -> None:  # type: ignore[no-untyped-def]
        self.model = model
        self.info = BackendInfo("ultralytics:rockid_yolo.pt", "learned", version)

    @classmethod
    def load(cls) -> "UltralyticsYolo | None":
        p = find_weights("rockid_yolo.pt")
        if p is None:
            return None
        try:
            from ultralytics import YOLO  # 지연 import
        except ImportError:
            return None
        return cls(YOLO(str(p)), p.stem)

    def detect(self, rgb: np.ndarray, conf: float = 0.25) -> list[Detection]:
        res = self.model(rgb, conf=conf, verbose=False)[0]
        names = res.names
        return [Detection(names[int(c)], float(s), b.tolist())
                for b, s, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy())]


class RoboflowHosted:
    """Roboflow 호스팅 추론 (자체 학습 후 배포한 모델). 키는 서버 환경변수로만 보관."""

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key, self.model = api_key, model
        self.info = BackendInfo(f"roboflow:{model}", "hosted", model)

    @classmethod
    def load(cls) -> "RoboflowHosted | None":
        k, m = os.environ.get("ROBOFLOW_API_KEY", ""), os.environ.get("GEOSAFE_ROCKID_ROBOFLOW_MODEL", "")
        return cls(k, m) if (k and m) else None

    def detect(self, rgb: np.ndarray, conf: float = 0.25) -> list[Detection]:
        import httpx
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
        r = httpx.post(f"https://detect.roboflow.com/{self.model}", params={"api_key": self.api_key,
                       "confidence": int(conf * 100)}, content=base64.b64encode(buf.getvalue()),
                       headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=15.0)
        r.raise_for_status()
        return [Detection(p["class"], float(p["confidence"]),
                          [p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2])
                for p in r.json().get("predictions", [])]


SEMI_AUTO = BackendInfo("baseline:semi-auto(rules+kNN)", "baseline", "rockid-semiauto-0.1",
                        "학습 가중치 없이 설명형 특징 규칙 + 사용자 확인 라벨 kNN. 상위 3 후보를 제시하고 확인 필요")
