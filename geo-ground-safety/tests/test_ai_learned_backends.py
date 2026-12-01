"""학습모델(ONNX) 백엔드 자동 전환 경로 검증 — 소형 ONNX 그래프를 즉석 생성해 models/ 에 배치한다.

실제 가중치(C31·G12·C30 형 모델)는 tools/ 의 학습 스크립트로 만든 뒤 같은 파일명으로 두면 된다.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402

from geosafe.ml.imageio import encode_b64  # noqa: E402


def _save(model, path) -> None:  # type: ignore[no-untyped-def]
    model.opset_import[0].version = 17
    model.ir_version = 8
    onnx.save(model, str(path))


def make_joint_model(path) -> None:  # type: ignore[no-untyped-def]
    """확률 = sigmoid(20·(0.45 − 휘도)) — 어두운 선을 절리로 보는 최소 분할 모델."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 256, 256])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 256, 256])
    nodes = [helper.make_node("Constant", [], ["c"], value=helper.make_tensor("c", TensorProto.FLOAT, [], [0.45])),
             helper.make_node("Constant", [], ["k"], value=helper.make_tensor("k", TensorProto.FLOAT, [], [20.0])),
             helper.make_node("Sub", ["c", "x"], ["d"]), helper.make_node("Mul", ["d", "k"], ["e"]),
             helper.make_node("Sigmoid", ["e"], ["y"])]
    _save(helper.make_model(helper.make_graph(nodes, "joints", [x], [y])), path)


def make_unet_model(path) -> None:  # type: ignore[no-untyped-def]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, "H", "W"])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, "H", "W"])
    _save(helper.make_model(helper.make_graph([helper.make_node("Sigmoid", ["x"], ["y"])], "unet", [x], [y])), path)
    path.with_suffix(".json").write_text(json.dumps({"channels": ["slope"], "mean": [30.0], "std": [5.0],
                                                     "version": "test-unet"}))


def make_yolo_model(path) -> None:  # type: ignore[no-untyped-def]
    """입력과 무관하게 화강암 박스 1개를 내는 YOLOv8 형 출력 (1, 4+6, 1)."""
    out = np.zeros((1, 10, 1), np.float32)
    out[0, :4, 0] = [320, 320, 200, 200]
    out[0, 4 + 4, 0] = 0.92
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 10, 1])
    nodes = [helper.make_node("ReduceSum", ["images"], ["s"], keepdims=0),
             helper.make_node("Constant", [], ["z"], value=helper.make_tensor("z", TensorProto.FLOAT, [], [0.0])),
             helper.make_node("Mul", ["s", "z"], ["s0"]),
             helper.make_node("Constant", [], ["o"], value=helper.make_tensor("o", TensorProto.FLOAT, [1, 10, 1],
                                                                              out.ravel().tolist())),
             helper.make_node("Add", ["o", "s0"], ["output0"])]
    _save(helper.make_model(helper.make_graph(nodes, "yolo", [x], [y])), path)


@pytest.fixture()
def learned_client(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from geosafe.api.app import create_app
    from geosafe.core.config import Settings

    make_joint_model(tmp_path / "joints_seg.onnx")
    make_unet_model(tmp_path / "landslide_unet.onnx")
    make_yolo_model(tmp_path / "rockid_yolo.onnx")
    monkeypatch.setenv("GEOSAFE_MODEL_DIR", str(tmp_path))
    with TestClient(create_app(Settings(rain_poll_seconds=0))) as c:
        yield c


def test_learned_backends_are_used(learned_client) -> None:  # type: ignore[no-untyped-def]
    from tests.conftest import SITE_PAYLOAD

    from geosafe.modules.joints.synthetic import rock_face
    from geosafe.modules.rockid.synthetic import rock_photo

    c = learned_client
    sid = c.post("/api/v1/sites", json=SITE_PAYLOAD).json()["site_id"]
    rgb, _ = rock_face(h=300, w=400, seed=3)
    j = c.post("/api/v1/joints/extract", json={"image_b64": encode_b64(rgb), "return_overlay": False}).json()
    assert j["backend"]["kind"] == "learned" and j["trace_count"] > 5
    ls = c.post(f"/api/v1/sites/{sid}/landslide", json={"cell_m": 10}).json()
    assert ls["backend"]["name"] == "onnx:landslide_unet.onnx" and ls["backend"]["model_version"] == "test-unet"
    r = c.post("/api/v1/rockid/classify", json={"image_b64": encode_b64(rock_photo("basalt"))}).json()
    assert r["backend"]["kind"] == "learned" and r["top"]["class"] == "granite"
    assert r["detections"][0]["bbox"][0] == pytest.approx(220 * 320 / 640, abs=1)  # letterbox 역변환
