"""U-Net 학습·ONNX 내보내기 (사용자 PC/GPU 서버에서 실행).

    pip install torch onnx numpy pillow
    # ① 절리선 분할 (C31 대응): 영상/마스크 폴더 → models/joints_seg.onnx
    python tools/train_unet.py joints --images data/joints/images --masks data/joints/masks --epochs 40
    # ② 산사태 취약성 회귀 (G12 대응): 인자 스택 npz(x: C×H×W, y: H×W 0~1) 폴더 → models/landslide_unet.onnx(+.json)
    python tools/train_unet.py landslide --stacks data/landslide --epochs 60

플랫폼은 models/ 에 파일이 생기면 재기동 시 자동으로 학습모델을 사용한다(baseline 은 그대로 대체 경로로 남음).
산사태 인자 스택은 ``geosafe.modules.landslide`` 의 terrain_factors + CHANNELS 순서로 만든다(make_stack 참고).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

import numpy as np

CHANNELS = ["slope", "aspect_sin", "aspect_cos", "plan_curv", "profile_curv", "twi", "spi", "tpi", "lithology",
            "fault_dist", "ndvi"]


def build_unet(in_ch: int, out_ch: int = 1, base: int = 32):  # type: ignore[no-untyped-def]
    import torch
    from torch import nn

    def block(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class MultiScaleIn(nn.Module):
        """G12·C33 의 '다중 크기 합성곱 인코더' — 3·5·7 커널 병렬 후 결합."""

        def __init__(self, i: int, o: int) -> None:
            super().__init__()
            self.b = nn.ModuleList([nn.Conv2d(i, o // 4, k, padding=k // 2) for k in (3, 5, 7)])
            self.fuse = block(3 * (o // 4), o)

        def forward(self, x):  # type: ignore[no-untyped-def]
            return self.fuse(torch.cat([b(x) for b in self.b], 1))

    class UNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c = [base, base * 2, base * 4, base * 8]
            self.e1, self.e2, self.e3, self.e4 = MultiScaleIn(in_ch, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])
            self.pool = nn.MaxPool2d(2)
            self.u3, self.d3 = nn.ConvTranspose2d(c[3], c[2], 2, 2), block(c[3], c[2])
            self.u2, self.d2 = nn.ConvTranspose2d(c[2], c[1], 2, 2), block(c[2], c[1])
            self.u1, self.d1 = nn.ConvTranspose2d(c[1], c[0], 2, 2), block(c[1], c[0])
            self.head = nn.Conv2d(c[0], out_ch, 1)

        def forward(self, x):  # type: ignore[no-untyped-def]
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            e4 = self.e4(self.pool(e3))
            d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
            d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
            return torch.sigmoid(self.head(d1))

    return UNet()


def load_joints(images: pathlib.Path, masks: pathlib.Path, tile: int = 256) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    xs, ys = [], []
    for p in sorted(images.glob("*")):
        m = masks / (p.stem + ".png")
        if not m.exists():
            continue
        g = np.asarray(Image.open(p).convert("L"), np.float32) / 255.0
        lo, hi = np.percentile(g, (2, 98))
        g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)  # 플랫폼 추론과 같은 정규화
        t = (np.asarray(Image.open(m).convert("L")) > 127).astype(np.float32)
        for r in range(0, g.shape[0] - tile + 1, tile // 2):
            for c in range(0, g.shape[1] - tile + 1, tile // 2):
                xs.append(g[None, r:r + tile, c:c + tile])
                ys.append(t[None, r:r + tile, c:c + tile])
    return np.stack(xs), np.stack(ys)


def load_landslide(stacks: pathlib.Path, tile: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys = [], []
    for p in sorted(stacks.glob("*.npz")):
        d = np.load(p)
        x, y = d["x"].astype(np.float32), d["y"].astype(np.float32)
        for r in range(0, x.shape[1] - tile + 1, tile // 2):
            for c in range(0, x.shape[2] - tile + 1, tile // 2):
                xs.append(x[:, r:r + tile, c:c + tile])
                ys.append(y[None, r:r + tile, c:c + tile])
    X = np.nan_to_num(np.stack(xs))
    mean, std = X.mean((0, 2, 3)), X.std((0, 2, 3)) + 1e-6
    return (X - mean[None, :, None, None]) / std[None, :, None, None], np.stack(ys), mean, std


def train(task: str, X: np.ndarray, Y: np.ndarray, epochs: int, lr: float, out: pathlib.Path, extra: dict) -> None:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    idx = list(range(len(X)))
    random.Random(0).shuffle(idx)
    nv = max(1, len(idx) // 10)
    va, tr = idx[:nv], idx[nv:]
    net = build_unet(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    bce = torch.nn.BCELoss()

    def loss_fn(p, t):  # type: ignore[no-untyped-def]
        if task == "landslide":
            return torch.mean((p - t) ** 2)  # G12: 회귀(MSE)
        inter = (p * t).sum()
        return bce(p, t) + 1 - (2 * inter + 1) / (p.sum() + t.sum() + 1)  # BCE + Dice (가는 선 불균형 대응)

    best = 1e9
    for ep in range(epochs):
        net.train()
        random.shuffle(tr)
        for i in range(0, len(tr), 8):
            b = tr[i:i + 8]
            x, y = torch.from_numpy(X[b]).to(dev), torch.from_numpy(Y[b]).to(dev)
            if task == "joints" and random.random() < 0.5:
                x, y = torch.flip(x, [3]), torch.flip(y, [3])
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = net(torch.from_numpy(X[va]).to(dev))
            t = torch.from_numpy(Y[va]).to(dev)
            vl = float(loss_fn(p, t))
            if task == "joints":
                pb, tb = p > 0.5, t > 0.5
                iou = float((pb & tb).sum() / max(1, (pb | tb).sum()))
                print(f"epoch {ep + 1}: val loss {vl:.4f}, IoU {iou:.3f} (C31 기준선 0.453)")
            else:
                print(f"epoch {ep + 1}: val MSE {vl:.4f}")
        if vl < best:
            best = vl
            torch.save(net.state_dict(), out.with_suffix(".pt"))
    net.load_state_dict(torch.load(out.with_suffix(".pt"), map_location=dev))
    net.eval().cpu()
    h = X.shape[2]
    dyn = {"x": {2: "H", 3: "W"}, "y": {2: "H", 3: "W"}} if task == "landslide" else None
    torch.onnx.export(net, torch.zeros(1, X.shape[1], h, h), str(out), input_names=["x"], output_names=["y"],
                      opset_version=17, dynamic_axes=dyn)
    if extra:
        out.with_suffix(".json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["joints", "landslide"])
    ap.add_argument("--images", type=pathlib.Path)
    ap.add_argument("--masks", type=pathlib.Path)
    ap.add_argument("--stacks", type=pathlib.Path)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("models"))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.task == "joints":
        X, Y = load_joints(a.images, a.masks)
        train("joints", X, Y, a.epochs, a.lr, a.out_dir / "joints_seg.onnx", {})
    else:
        X, Y, mean, std = load_landslide(a.stacks)
        train("landslide", X, Y, a.epochs, a.lr, a.out_dir / "landslide_unet.onnx",
              {"channels": CHANNELS[:X.shape[1]], "mean": mean.tolist(), "std": std.tolist(), "version": "landslide-unet-v1"})


if __name__ == "__main__":
    main()
