"""Interpretation across the members of a trained Result, weighted by their CV selection scores.

importance        normalised feature importance per member, score-weighted mean and mean rank
shap_values       SHAP Explanation of one member on its preprocessed inputs
pdp2d             2-D partial dependence, score-weighted over members
h_statistic       pairwise Friedman H on a percentile grid, score-weighted over members
tree_interactions parent -> child split pairs across trees (EIX / TBRFA-style interaction counts)

All functions use the rows the Result was fitted on (`Result.X_train`).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config

_TREES = {"LGBM", "XGB", "CAT", "GB", "RF", "ET", "DT"}


def training_rows(res):
    return res.X_train, res.y_train


def _names(model, columns):
    red = model.named_steps.get("reduce")
    if red is None:
        return list(columns)
    prefix = "tsne" if type(red).__name__ == "TSNEReducer" else "pc"
    return [f"{prefix}{i + 1}" for i in range(red.n_components)]


def _member_importance(model, Xt, y):
    est = model[-1]
    if hasattr(est, "feature_importances_"):
        return np.asarray(est.feature_importances_, float)
    if hasattr(est, "estimators_") and hasattr(est.estimators_[0], "feature_importances_"):  # multi-output
        return np.mean([e.feature_importances_ for e in est.estimators_], axis=0)
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(est, Xt, y, n_repeats=config.INTERPRET["permutation_repeats"])
    return np.clip(imp.importances_mean, 0, None)


def importance(res, power: float | None = None) -> pd.DataFrame:
    """Columns: one per member (normalised to sum 1), `weighted`, `weighted_rank` (1 = most important)."""
    X, y = training_rows(res)
    w = res.weights(power)
    cols = {}
    for alg, model in res.models.items():
        imp = _member_importance(model, model[:-1].transform(X), y)
        cols[alg] = imp / imp.sum() if imp.sum() > 0 else imp
    df = pd.DataFrame(cols, index=_names(next(iter(res.models.values())), res.columns))
    df["weighted"] = (df[w.index] * w).sum(axis=1)
    df["weighted_rank"] = (df[w.index].rank(ascending=False) * w).sum(axis=1)
    return df.sort_values("weighted", ascending=False)


def shap_values(res, alg: str | None = None, max_rows: int | None = None):
    """shap.Explanation for one member (default: best by CV) on its preprocessed fit rows."""
    import shap
    alg = alg or res.best
    model = res.models[alg]
    X, _ = training_rows(res)
    if max_rows:
        X = X.sample(min(max_rows, len(X)))
    Xt = pd.DataFrame(model[:-1].transform(X), columns=_names(model, res.columns), index=X.index)
    est = model[-1]
    if alg in _TREES and type(est).__name__ != "MultiOutputRegressor":
        try:
            return shap.TreeExplainer(est)(Xt, check_additivity=False)
        except Exception:  # model-agnostic explainer below
            pass
    pred = est.predict_proba if res.kind != "regression" else est.predict
    return shap.Explainer(lambda a: pred(np.asarray(a)), Xt)(Xt, silent=True)


def _predict_fn(model, kind, target_class):
    if kind == "regression":
        return lambda X: np.asarray(model.predict(X), float).reshape(len(X), -1).mean(1)
    k = 1 if target_class is None and kind == "binary" else target_class
    if k is None:  # multiclass without a class: expected class index
        return lambda X: model.predict_proba(X) @ np.arange(len(model.classes_))
    return lambda X: model.predict_proba(X)[:, list(model.classes_).index(k)]


def _grid(x, n):
    x = x[~np.isnan(x)]
    return np.unique(np.percentile(x, np.linspace(0, 100, n)))


def pdp2d(res, f1: str, f2: str, grid: int | None = None, target_class=None):
    """(grid1, grid2, Z) with Z[i, j] = score-weighted mean prediction at f1=grid1[i], f2=grid2[j].

    Classification: probability of `target_class` (binary default: class 1; multiclass default: expected
    class index). Multi-output regression: mean over outputs.
    """
    X, _ = training_rows(res)
    n = grid or config.INTERPRET["pdp_grid"]
    g1, g2 = _grid(X[f1].to_numpy(float), n), _grid(X[f2].to_numpy(float), n)
    w = res.weights()
    Z = np.zeros((len(g1), len(g2)))
    for alg, model in res.models.items():
        f = _predict_fn(model, res.kind, target_class)
        for i, a in enumerate(g1):
            Xg = pd.concat([X] * len(g2), ignore_index=True)
            Xg[f1] = a
            Xg[f2] = np.repeat(g2, len(X))
            Z[i] += w[alg] * f(Xg).reshape(len(g2), len(X)).mean(1)
    return g1, g2, Z


def _pd(f, X, feats, grids):
    """Centred partial dependence of f on the Cartesian grid of `feats`."""
    combos = list(itertools.product(*grids))
    Xg = pd.concat([X] * len(combos), ignore_index=True)
    for j, c in enumerate(feats):
        Xg[c] = np.repeat([v[j] for v in combos], len(X))
    pd_ = f(Xg).reshape(len(combos), len(X)).mean(1).reshape([len(g) for g in grids])
    return pd_ - pd_.mean()


def h_statistic(res, features: list | None = None, grid: int | None = None, sample: int | None = None,
                target_class=None) -> pd.DataFrame:
    """Symmetric matrix of pairwise Friedman H (0 = additive, 1 = pure interaction), score-weighted.

    H_jk^2 = sum[(PD_jk - PD_j - PD_k)^2] / sum[PD_jk^2] over the percentile grid of j and k.
    Cost ~ pairs x grid^2 x rows predictions per member; restrict `features` / `sample` for quick looks.
    """
    X, _ = training_rows(res)
    n = sample or config.INTERPRET["h_sample"]
    X = X.sample(min(n, len(X))).reset_index(drop=True)
    feats = features or res.columns
    g = grid or config.INTERPRET["h_grid"]
    grids = {c: _grid(X[c].to_numpy(float), g) for c in feats}
    w = res.weights()
    H = pd.DataFrame(0.0, index=feats, columns=feats)
    for alg, model in res.models.items():
        f = _predict_fn(model, res.kind, target_class)
        one = {c: _pd(f, X, [c], [grids[c]]) for c in feats}
        for a, b in itertools.combinations(feats, 2):
            pab = _pd(f, X, [a, b], [grids[a], grids[b]])
            num = ((pab - one[a][:, None] - one[b][None, :]) ** 2).sum()
            den = (pab ** 2).sum()
            h = np.sqrt(min(num / den, 1.0)) if den > 0 else 0.0
            H.loc[a, b] += w[alg] * h
            H.loc[b, a] += w[alg] * h
    return H


def tree_interactions(res, alg: str = "RF"):
    """(pairs, occurrences): counts of parent -> child split pairs on different features across all trees,
    and per-feature totals (as parent + as child). Supports sklearn trees/forests, GB, AdaBoost, XGB, LGBM."""
    model = res.models[alg]
    est = model[-1]
    wrapped = type(est).__name__ == "MultiOutputRegressor"
    if alg not in {"RF", "ET", "DT", "GB", "ADA", "XGB", "LGBM"} or wrapped:
        raise ValueError(f"tree_interactions supports single-output RF, ET, DT, GB, ADA, XGB and LGBM members, "
                         f"not {alg}" + (" (multi-output wrapper)" if wrapped else ""))
    names = _names(model, res.columns)
    pairs = []
    if alg == "XGB":
        df = est.get_booster().trees_to_dataframe()
        feat = dict(zip(df["ID"], df["Feature"]))
        for _, r in df[df["Feature"] != "Leaf"].iterrows():
            for ch in (r["Yes"], r["No"]):
                if feat.get(ch, "Leaf") != "Leaf":
                    pairs.append((r["Feature"], feat[ch]))
        to_name = {f"f{i}": n for i, n in enumerate(names)}
        pairs = [(to_name.get(a, a), to_name.get(b, b)) for a, b in pairs]
    elif alg == "LGBM":
        df = est.booster_.trees_to_dataframe()
        feat = dict(zip(df["node_index"], df["split_feature"]))
        for _, r in df[df["split_feature"].notna() & df["parent_index"].notna()].iterrows():
            pairs.append((feat[r["parent_index"]], r["split_feature"]))
        to_name = {f"Column_{i}": n for i, n in enumerate(names)}
        pairs = [(to_name.get(a, a), to_name.get(b, b)) for a, b in pairs]
    else:
        trees = getattr(est, "estimators_", [est])
        trees = np.ravel(trees) if isinstance(trees, np.ndarray) else trees
        for t in trees:
            tr = t.tree_
            for node in range(tr.node_count):
                if tr.feature[node] < 0:
                    continue
                for ch in (tr.children_left[node], tr.children_right[node]):
                    if tr.feature[ch] >= 0:
                        pairs.append((names[tr.feature[node]], names[tr.feature[ch]]))
    p = pd.DataFrame(pairs, columns=["parent", "child"])
    p = p[p["parent"] != p["child"]].value_counts().rename("occurrences").reset_index()
    occ = (p.groupby("parent")["occurrences"].sum().add(p.groupby("child")["occurrences"].sum(), fill_value=0)
           .sort_values(ascending=False))
    return p, occ
