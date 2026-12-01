"""AI 모듈 성능지표 — 전수조사 보고서 §4.1 성능 기준선과 같은 지표로 자체 검증한다."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    p, t = pred.astype(bool), truth.astype(bool)
    union = np.logical_or(p, t).sum()
    return float(np.logical_and(p, t).sum() / union) if union else 1.0


def precision_recall(pred: np.ndarray, truth: np.ndarray, tol_px: int = 0) -> tuple[float, float]:
    """선형 객체(절리·균열)용 정밀도/재현율. ``tol_px`` 만큼의 위치 허용오차를 둔다."""
    p, t = pred.astype(bool), truth.astype(bool)
    if tol_px > 0:
        st = ndi.generate_binary_structure(2, 1)
        t_d = ndi.binary_dilation(t, st, iterations=tol_px)
        p_d = ndi.binary_dilation(p, st, iterations=tol_px)
    else:
        t_d, p_d = t, p
    prec = float((p & t_d).sum() / p.sum()) if p.sum() else 0.0
    rec = float((t & p_d).sum() / t.sum()) if t.sum() else 0.0
    return prec, rec


def tolerant_iou(pred: np.ndarray, truth: np.ndarray, tol_px: int = 2) -> float:
    """위치 허용오차를 둔 IoU = TP / (TP + FP + FN) (선형 객체 분할 평가에 통용)."""
    p, t = pred.astype(bool), truth.astype(bool)
    st = ndi.generate_binary_structure(2, 1)
    t_d = ndi.binary_dilation(t, st, iterations=tol_px)
    p_d = ndi.binary_dilation(p, st, iterations=tol_px)
    tp = float((p & t_d).sum())
    fp = float((p & ~t_d).sum())
    fn = float((t & ~p_d).sum())
    return tp / (tp + fp + fn) if (tp + fp + fn) else 1.0


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else 0.0


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann–Whitney U 기반 AUC (동순위 평균). 산사태 이력 대비 취약성 지도 검증용."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = s.argsort(kind="mergesort")
    r = np.empty(len(s), float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((r[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
