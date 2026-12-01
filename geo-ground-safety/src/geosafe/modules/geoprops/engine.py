"""결측 지반물성 추정 엔진 — 전수조사 C21(누락 S파 검층 추론, R² 0.98) 의 아이디어를 지반조사에 이식.

핵심 아이디어 (C21 → 지반)
* 측정 심도 대신 **절대표고 z = 지반고 − 심도** 를 특성으로 사용 (C21 의 TVD 보정과 같은 역할, 절대좌표 원칙)
* 결측 물성을 한 번에 추정하지 않고 **단계적으로** 추정 (N 값 → N 을 특성으로 Vs) — C21 의 DT→DTS 단계 추론
* 공 단위 교차검증(leave-one-borehole-out) 으로 성능을 정직하게 보고

모델: scikit-learn RandomForest (설치 시) — 트리 분산으로 불확실성 산출. 없거나 자료가 부족하면 경험식·IDW 로 대체.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from geosafe.ml.metrics import r2, rmse

#: 지층 서열 (상부 → 하부), 국내 시추주상도 관용 분류
LAYER_ORDER = {"매립층": 0, "퇴적층": 1, "충적층": 1, "풍화토": 2, "풍화암": 3, "연암": 4, "경암": 5}
#: N 측정이 의미 없는 암반층 대표 Vs (m/s) — 자료 부족 시 가정값 (현장 탄성파 시험으로 대체)
ROCK_VS = {"풍화암": 550.0, "연암": 1000.0, "경암": 1600.0}
SOIL_LAYERS = ("매립층", "퇴적층", "충적층", "풍화토")


def layer_code(name: str | None) -> float:
    if not name:
        return 2.0
    for k, v in LAYER_ORDER.items():
        if k in name:
            return float(v)
    return 2.0


def vs_imai_tonouchi(n: float) -> float:
    """Imai & Tonouchi (1982) 전체 토질: Vs = 97.0·N^0.314 (m/s)."""
    return 97.0 * max(n, 1.0) ** 0.314


def phi_from_n(n: float) -> float:
    """Dunham 형 (국내 구조물기초설계기준 해설에서 인용되는 식) φ = √(12N) + 15, 상한 45°. 사질토에 한함."""
    return min(45.0, math.sqrt(12.0 * max(n, 0.0)) + 15.0)


@dataclass
class Row:
    bid: str
    x: float
    y: float
    elev: float
    depth: float
    layer: str
    values: dict[str, float | None]
    est: dict[str, tuple[float, float, str]] = field(default_factory=dict)  # 값, 표준편차, 출처

    def feats(self, with_n: bool = False) -> list[float]:
        f = [self.x, self.y, self.elev - self.depth, self.depth, layer_code(self.layer)]
        if with_n:
            f.append(self.get("n_value") or 0.0)
        return f

    def get(self, k: str) -> float | None:
        v = self.values.get(k)
        if v is not None:
            return float(v)
        e = self.est.get(k)
        return e[0] if e else None


def _rf(n_trees: int = 200, seed: int = 0):  # type: ignore[no-untyped-def]
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError:
        return None
    return RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=2, random_state=seed, n_jobs=1)


def _rf_predict(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[no-untyped-def]
    per = np.stack([t.predict(X) for t in model.estimators_])
    return per.mean(0), per.std(0)


def _lobo_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, float] | None:
    ug = np.unique(groups)
    if len(ug) < 3 or _rf() is None:
        return None
    pred = np.zeros_like(y)
    for g in ug:
        tr, te = groups != g, groups == g
        m = _rf(100)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return {"r2": round(r2(y, pred), 3), "rmse": round(rmse(y, pred), 2), "n": int(len(y)), "boreholes": int(len(ug))}


def impute_target(rows: list[Row], key: str, with_n: bool = False, empirical=None) -> dict:  # type: ignore[no-untyped-def]
    """rows 중 key 결측값을 추정해 row.est 에 기록하고 교차검증 지표를 반환."""
    known = [r for r in rows if r.values.get(key) is not None]
    missing = [r for r in rows if r.values.get(key) is None and key not in r.est]
    info: dict = {"target": key, "measured": len(known), "missing": len(missing), "method": None, "cv": None}
    if not missing:
        info["method"] = "측정값만 존재"
        return info
    X = np.array([r.feats(with_n) for r in known]) if known else np.zeros((0, 5 + with_n))
    y = np.array([r.values[key] for r in known], float)
    groups = np.array([r.bid for r in known])
    model = _rf() if len(known) >= 8 and len(set(groups)) >= 2 else None
    cv = _lobo_cv(X, y, groups) if model is not None else None
    info["cv"] = cv
    if model is not None and cv is None:
        info["note"] = f"측정 공 {len(set(groups))}개 — 공 단위 교차검증 불가(3공 이상 필요), 추정 신뢰도 낮음"
    use_ml = model is not None and (cv is None or cv["r2"] >= 0.3)
    if use_ml:
        model.fit(X, y)
        mu, sd = _rf_predict(model, np.array([r.feats(with_n) for r in missing]))
        for r, m, s in zip(missing, mu, sd):
            r.est[key] = (float(m), float(s), "ML(RF)")
        info["method"] = "RandomForest (x, y, 절대표고, 심도, 지층" + (", N)" if with_n else ")")
    if empirical is not None:
        for r in missing:
            emp = empirical(r)
            if emp is None:
                continue
            if key not in r.est:
                r.est[key] = (emp[0], emp[1], emp[2])
        if info["method"] is None:
            info["method"] = "경험식·층별 대표값 (학습자료 부족 또는 CV R² < 0.3)"
    return info


def vs30_and_class(profile: list[tuple[float, float, str]]) -> dict:
    """profile: [(심도 m, Vs m/s, 지층)] 오름차순 → Vs30, 기반암 깊이 H, 토층 평균 Vs, KDS 17 10 00 지반분류.

    지반분류(KDS 17 10 00:2018 기준, 기반암 Vs ≥ 760 m/s): S1 H<1 m · S2 1≤H≤20, Vs,soil≥260 · S3 1≤H≤20, Vs,soil<260
    · S4 H>20, Vs,soil≥180 · S5 H>20, Vs,soil<180. (S6 는 부지 고유 평가 대상 — 자동 판정하지 않음)
    """
    if not profile:
        return {}
    prof = sorted(profile)
    bounds = [0.0] + [(prof[i][0] + prof[i + 1][0]) / 2 for i in range(len(prof) - 1)] + [max(30.0, prof[-1][0])]
    t30, H, t_soil = 0.0, None, 0.0
    for i, (d, vs, layer) in enumerate(prof):
        top, bot = bounds[i], bounds[i + 1]
        if H is None and (vs >= 760.0 or any(k in layer for k in ("연암", "경암"))):
            H = top
        if top < 30.0:
            t30 += (min(bot, 30.0) - top) / vs
        if H is None:
            t_soil += (bot - top) / vs
    if bounds[-1] < 30.0:
        t30 += (30.0 - bounds[-1]) / prof[-1][1]
    vs30 = 30.0 / t30
    h = H if H is not None else bounds[-1]
    vs_soil = h / t_soil if t_soil > 0 else None
    if H is not None and H < 1.0:
        cls = "S1"
    elif h <= 20.0:
        cls = "S2" if (vs_soil or 0) >= 260 else "S3"
    else:
        cls = "S4" if (vs_soil or 0) >= 180 else "S5"
    return {"vs30": round(vs30, 1), "bedrock_depth_m": round(H, 2) if H is not None else None,
            "bedrock_reached": H is not None, "vs_soil": round(vs_soil, 1) if vs_soil else None, "site_class": cls}
