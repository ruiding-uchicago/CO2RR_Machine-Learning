"""Train one task with several algorithms: CV grid search per algorithm, refit, evaluation.

For each algorithm, GridSearchCV runs over the pipeline (imputation, PCA / t-SNE and the estimator are
pipeline steps) with one shared list of CV folds. The configuration with the best mean CV selection score
(config.SCORERS) is refitted and evaluated on the rows set aside by config.SPLIT.
"""
from __future__ import annotations

import pickle
import tempfile
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn import metrics
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)

from . import config
from .data import column_values, load, task_table
from .models import available, param_grid, pipeline


@dataclass
class Result:
    task: str
    feature_set: str
    profile: str
    kind: str
    columns: list
    train_ids: list
    test_ids: list
    groups: str | None = None                      # grouping column, if any
    imputer: str | None = None
    X_train: pd.DataFrame | None = None            # rows the models were fitted on (index = id)
    y_train: object = None
    models: dict = field(default_factory=dict)     # alg -> fitted Pipeline
    params: dict = field(default_factory=dict)     # alg -> selected hyper-parameters
    cv: dict = field(default_factory=dict)         # alg -> {metric: {"mean", "sd", "folds"}}
    test: dict = field(default_factory=dict)       # alg -> evaluation metrics
    skipped: list = field(default_factory=list)    # algorithms not fitted (missing package or no entry)

    @property
    def scores(self) -> pd.Series:
        """Mean CV selection score per algorithm (R2 or AUC)."""
        m = config.SCORERS[self.kind]["select"]
        return pd.Series({a: self.cv[a][m]["mean"] for a in self.models})

    def weights(self, power: float | None = None) -> pd.Series:
        """Interpretation weights: CV selection score (R2 clipped at 0, or AUC) ** power, normalised to sum 1."""
        p = config.INTERPRET["weight_power"] if power is None else power
        w = self.scores.clip(lower=0).fillna(0) ** p
        return w / w.sum() if w.sum() > 0 else pd.Series(1 / len(w), index=w.index)  # equal if all scores <= 0

    @property
    def best(self) -> str:
        return self.scores.idxmax()

    def predict(self, X: pd.DataFrame, alg: str | None = None):
        return self.models[alg or self.best].predict(X[self.columns])

    def report(self) -> dict:
        return {"task": self.task, "features": self.feature_set, "profile": self.profile, "imputer": self.imputer,
                "groups": self.groups, "n_train": len(self.train_ids), "n_test": len(self.test_ids),
                "best_by_cv": self.best, "skipped": self.skipped,
                "models": {a: {"params": self.params[a],
                               "cv": {k: [round(v["mean"], 4), round(v["sd"], 4)] for k, v in self.cv[a].items()},
                               "test": self.test[a]} for a in self.models}}

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "Result":
        with open(path, "rb") as f:
            return pickle.load(f)


def split(y: pd.Series, groups: pd.Series | None, kind: str):
    """Positions of the fit rows and of the evaluation rows; stratified for classification, grouped by `groups`."""
    frac = config.SPLIT["test_fraction"]
    idx = np.arange(len(y))
    strat = kind != "regression"
    if groups is None:
        tr, te = train_test_split(idx, test_size=frac, stratify=y if strat else None)
    elif strat:
        tr, te = next(StratifiedGroupKFold(max(2, int(round(1 / frac))), shuffle=True).split(idx, y, groups))
    else:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=frac).split(idx, groups=groups))
    return np.sort(tr), np.sort(te)


def folds(y: pd.Series, groups: pd.Series | None, kind: str) -> list:
    """One list of CV folds, reused by every algorithm and metric."""
    k = config.SPLIT["cv_folds"]
    strat = kind != "regression"
    if groups is None:
        cv = StratifiedKFold(k, shuffle=True) if strat else KFold(k, shuffle=True)
        return list(cv.split(np.zeros(len(y)), y if strat else None))
    cv = StratifiedGroupKFold(k, shuffle=True) if strat else GroupKFold(k, shuffle=True)
    return list(cv.split(np.zeros(len(y)), y if strat else None, groups))


def evaluate(kind: str, y_true, y_pred, proba=None, classes=None) -> dict:
    """Regression: r2, mse, rmse, mae and pearson_r (r2_per_output for several outputs).
    Classification: accuracy, f1, auc, per-class precision/recall/f1 and the confusion matrix."""
    if kind == "regression":
        yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
        mse = metrics.mean_squared_error(yt, yp)
        out = {"r2": metrics.r2_score(yt, yp), "mse": mse, "rmse": float(np.sqrt(mse)),
               "mae": metrics.mean_absolute_error(yt, yp)}
        if yt.ndim == 1:
            out["pearson_r"] = float(np.corrcoef(yt, yp)[0, 1])
        else:
            out["r2_per_output"] = [round(float(v), 4) for v in metrics.r2_score(yt, yp, multioutput="raw_values")]
        return {k: (round(float(v), 4) if not isinstance(v, list) else v) for k, v in out.items()}
    out = {"accuracy": metrics.accuracy_score(y_true, y_pred),
           "f1": metrics.f1_score(y_true, y_pred, average="binary" if kind == "binary" else "macro")}
    if proba is not None:
        try:
            out["auc"] = (metrics.roc_auc_score(y_true, proba[:, 1]) if kind == "binary"
                          else metrics.roc_auc_score(y_true, proba, multi_class="ovr", labels=classes))
        except ValueError:  # a class is absent from the evaluation rows
            out["auc"] = float("nan")
    out = {k: round(float(v), 4) for k, v in out.items()}
    rep = metrics.classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    out["per_class"] = {c: {m: round(rep[c][m], 4) for m in ("precision", "recall", "f1-score", "support")}
                        for c in rep if c not in ("accuracy", "macro avg", "weighted avg")}
    out["confusion"] = metrics.confusion_matrix(y_true, y_pred).tolist()
    return out


def fit_task(task: str, feature_set: str = "full", algorithms=None, profile: str = "quick",
             n_jobs: int | None = None, verbose: int = 0, test_ids=None, groups: str | None = None,
             df: pd.DataFrame | None = None, data=None, imputer: str | None = None) -> Result:
    """Fit every algorithm of `algorithms` (default config.ALGORITHMS) on one task / feature set.

    profile: quick | full | paper (config.PROFILES). imputer: median | iterative, overrides the profile.
    df / data: a loaded table or a CSV path with the database columns (default: the packaged database).
    groups: database column; rows sharing a value stay together. test_ids: record ids to set aside.
    """
    if profile not in config.PROFILES:
        raise ValueError(f"profile must be one of {list(config.PROFILES)}")
    if config.PROFILES[profile]["grids"] == "paper" and not any(t == task for t, _ in config.PAPER_PARAMS):
        raise ValueError(f"no hyper-parameters of the study for task {task!r}; use profile 'quick' or 'full'")
    kind = config.TASKS[task]["kind"]
    df = load(data) if df is None else df
    imputer = imputer or config.PROFILES[profile]["imputer"]
    X, y = task_table(task, feature_set, df)
    groups = groups or config.SPLIT["groups"]
    g = None if groups is None else column_values(groups, X.index, df)
    multi = isinstance(y, pd.DataFrame)
    if test_ids is None:
        tr, te = split(y, g, kind)
    else:
        held = X.index.isin(list(test_ids))
        if g is not None:
            held |= g.isin(column_values(groups, test_ids, df).dropna()).to_numpy()
        tr, te = np.flatnonzero(~held), np.flatnonzero(held)
        if len(te) == 0 or len(tr) == 0:
            raise ValueError("test_ids leave no rows on one side for this task")
    Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
    cv = folds(ytr, None if g is None else g.iloc[tr], kind)
    scorers = config.SCORERS[kind]
    res = Result(task, feature_set, profile, kind, list(X.columns), list(X.index[tr]), list(X.index[te]), groups,
                 imputer, Xtr, ytr)
    with tempfile.TemporaryDirectory() as tmp:
        cache = Memory(tmp, verbose=0)
        for alg in algorithms or config.ALGORITHMS:
            grid = param_grid(alg, task, feature_set, profile, multi)
            if grid is None:
                warnings.warn(f"{alg} skipped: no {profile!r} hyper-parameters for {task}/{feature_set}")
                res.skipped.append(alg)
                continue
            if not available(alg):
                res.skipped.append(alg)
                continue
            pipe = pipeline(alg, kind, feature_set, profile, multi, imputer).set_params(memory=cache)
            gs = GridSearchCV(pipe, grid, cv=cv, scoring=scorers["metrics"], refit=scorers["select"],
                              n_jobs=config.N_JOBS if n_jobs is None else n_jobs, verbose=verbose)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                gs.fit(Xtr, ytr)
            b = gs.best_index_
            r = gs.cv_results_
            res.cv[alg] = {}
            for m, scorer in scorers["metrics"].items():
                vals = np.array([r[f"split{k}_test_{m}"][b] for k in range(len(cv))], float)
                vals = -vals if scorer.startswith("neg_") else vals
                res.cv[alg][m] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)), "folds": vals.tolist()}
            model = gs.best_estimator_.set_params(memory=None)
            res.models[alg] = model
            res.params[alg] = {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
            proba = model.predict_proba(Xte) if kind != "regression" else None
            classes = getattr(model, "classes_", None)
            res.test[alg] = evaluate(kind, yte, model.predict(Xte), proba, classes)
    if not res.models:
        raise RuntimeError(f"no algorithm was fitted; skipped: {res.skipped}")
    return res
