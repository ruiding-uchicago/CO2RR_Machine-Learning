"""Model pipelines: imputer -> [scaler] -> [PCA / t-SNE] -> [scaler] -> estimator.

The ANN is a small PyTorch MLP (extra `[ann]`).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


# ---------------------------------------------------------------- estimators
def estimator(alg: str, kind: str):
    """Unfitted estimator with the base settings of config.ESTIMATOR_BASE(_BY_KIND) / config.ANN."""
    cls = kind != "regression"
    base = {**config.ESTIMATOR_BASE.get(alg, {}), **config.ESTIMATOR_BASE_BY_KIND.get((alg, kind), {})}
    if alg == "LGBM":
        import lightgbm as lgb
        return lgb.LGBMClassifier(**base) if cls else lgb.LGBMRegressor(**base)
    if alg == "XGB":
        import xgboost as xgb
        return xgb.XGBClassifier(**base) if cls else xgb.XGBRegressor(**base)
    if alg == "CAT":
        import catboost as cb
        return cb.CatBoostClassifier(**base) if cls else cb.CatBoostRegressor(**base)
    if alg == "ANN":
        a = config.ANN
        args = dict(optimizer=a["optimizer"][kind], early_stopping=a["early_stopping"][kind])
        return TorchMLPClassifier(**args) if cls else TorchMLPRegressor(**args)
    from sklearn import ensemble, tree
    return {
        "GB": (ensemble.GradientBoostingClassifier, ensemble.GradientBoostingRegressor),
        "RF": (ensemble.RandomForestClassifier, ensemble.RandomForestRegressor),
        "ET": (tree.ExtraTreeClassifier, tree.ExtraTreeRegressor),
        "DT": (tree.DecisionTreeClassifier, tree.DecisionTreeRegressor),
        "ADA": (ensemble.AdaBoostClassifier, ensemble.AdaBoostRegressor),
    }[alg][0 if cls else 1]()


def imputer(name: str = "median"):
    """`median` or `iterative` (config.IMPUTER)."""
    if name == "median":
        return SimpleImputer(strategy="median")
    s = config.IMPUTER[name]
    est = estimator(s["estimator"], "regression").set_params(n_estimators=s["n_estimators"])
    return IterativeImputer(estimator=est, initial_strategy=s["initial_strategy"], max_iter=s["max_iter"],
                            tol=s["tol"], skip_complete=True)


def pipeline(alg: str, kind: str, feature_set: str = "full", profile: str = "quick", multioutput: bool = False,
             imputer_name: str | None = None):
    prof = config.PROFILES[profile]
    steps = [("impute", imputer(imputer_name or prof["imputer"]))]
    if feature_set.startswith(("pca", "tsne")):
        if config.REDUCE["standardize"]:
            steps.append(("scale", StandardScaler()))
        dims = int(feature_set[-1])
        red = PCA(n_components=dims) if feature_set.startswith("pca") else \
            TSNEReducer(n_components=dims, **config.TSNE[prof["tsne"]])
        steps.append(("reduce", red))
    if alg == "ANN":
        steps.append(("scale_nn", StandardScaler()))
    est = estimator(alg, kind)
    if multioutput and alg not in config.NATIVE_MULTIOUTPUT:
        est = MultiOutputRegressor(est)
    steps.append(("model", est))
    return Pipeline(steps)


def hyperparameters(alg: str, task: str, feature_set: str, profile: str) -> dict | None:
    """Values searched (lists) for one algorithm; None if the profile has no entry for it."""
    grids = config.PROFILES[profile]["grids"]
    if grids == "quick":
        return {k: list(v) for k, v in config.QUICK_GRIDS[alg].items()}
    if grids == "paper":
        p = config.PAPER_PARAMS.get((task, feature_set), {}).get(alg)
        return None if p is None else {k: [v] for k, v in p.items()}
    g = config.GRIDS[alg]
    g = g.get(f"{task}/{feature_set}", g.get(config.grid_family(task, feature_set)))
    return None if g is None else {k: list(v) for k, v in g.items()}


def param_grid(alg: str, task: str, feature_set: str = "full", profile: str = "quick",
               multioutput: bool = False) -> dict | None:
    """Grid with pipeline prefixes, restricted to settings valid for this task kind."""
    grid = hyperparameters(alg, task, feature_set, profile)
    if grid is None:
        return None
    if alg == "GB" and config.TASKS[task]["kind"] == "multiclass" and "loss" in grid:
        grid["loss"] = [v for v in grid["loss"] if v != "exponential"]
    prefix = "model__estimator__" if multioutput and alg not in config.NATIVE_MULTIOUTPUT else "model__"
    return {prefix + k: v for k, v in grid.items()}


# ---------------------------------------------------------------- t-SNE as a pipeline step
class TSNEReducer(TransformerMixin, BaseEstimator):
    """t-SNE embedding of the rows passed to `fit`; other rows are placed on that embedding by
    distance-weighted kNN regression from the input feature space."""

    def __init__(self, n_components=2, perplexity=30, learning_rate=500, init="random", max_iter=1000,
                 method="barnes_hut", n_neighbors=5):
        self.n_components, self.perplexity, self.learning_rate = n_components, perplexity, learning_rate
        self.init, self.max_iter, self.method, self.n_neighbors = init, max_iter, method, n_neighbors

    def fit_transform(self, X, y=None):
        from sklearn.manifold import TSNE
        X = np.asarray(X, dtype=float)
        emb = TSNE(n_components=self.n_components, perplexity=min(self.perplexity, (len(X) - 1) / 3),
                   learning_rate=self.learning_rate, init=self.init, max_iter=self.max_iter,
                   method=self.method).fit_transform(X)
        self.knn_ = KNeighborsRegressor(n_neighbors=self.n_neighbors, weights="distance").fit(X, emb)
        return emb

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        return self.knn_.predict(np.asarray(X, dtype=float))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"tsne{i + 1}" for i in range(self.n_components)])


# ---------------------------------------------------------------- PyTorch MLP
_ACT = {"relu": "ReLU", "tanh": "Tanh", "sigmoid": "Sigmoid", "softsign": "Softsign"}
_OPT = {"adam": "Adam", "rmsprop": "RMSprop", "sgd": "SGD", "adagrad": "Adagrad"}


def _torch():
    import torch
    torch.set_num_threads(config.ANN["threads"])
    return torch


class _TorchMLP(BaseEstimator):
    """Fully connected net: `layers` hidden layers of `hidden` units, dropout, L2 (weight decay).

    early_stopping=True: training stops after `patience` epochs without improvement of the loss on a random
    `val_fraction` of the rows passed to `fit`, and the best weights are kept. Otherwise all rows are used
    for `epochs` epochs.
    """

    def __init__(self, hidden=400, layers=None, activation="relu", dropout=0.0, l2=0.0, lr=1e-3,
                 optimizer="adam", batch_size=32, epochs=200, early_stopping=True, patience=None,
                 val_fraction=None):
        self.hidden, self.layers, self.activation, self.dropout, self.l2 = hidden, layers, activation, dropout, l2
        self.lr, self.optimizer, self.batch_size, self.epochs = lr, optimizer, batch_size, epochs
        self.early_stopping, self.patience, self.val_fraction = early_stopping, patience, val_fraction

    def _net(self, n_in, n_out):
        import torch.nn as nn
        layers, d = [], n_in
        for _ in range(self.layers or config.ANN["layers"]):
            layers += [nn.Linear(d, self.hidden), getattr(nn, _ACT[self.activation])(), nn.Dropout(self.dropout)]
            d = self.hidden
        return nn.Sequential(*layers, nn.Linear(d, n_out))

    def _fit(self, X, Y, loss_fn, n_out):
        torch = _torch()
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        Y = torch.as_tensor(Y)
        n = len(X)
        perm = torch.randperm(n)
        if self.early_stopping:
            n_val = max(1, int(round(n * (self.val_fraction or config.ANN["val_fraction"]))))
            va, tr = perm[:n_val], perm[n_val:]
        else:
            va, tr = None, perm
        self.net_ = self._net(X.shape[1], n_out)
        opt = getattr(torch.optim, _OPT[self.optimizer])(self.net_.parameters(), lr=self.lr, weight_decay=self.l2)
        best, best_state, wait = np.inf, None, 0
        patience = self.patience or config.ANN["patience"]
        for _ in range(self.epochs):
            self.net_.train()
            for idx in tr[torch.randperm(len(tr))].split(self.batch_size):
                opt.zero_grad()
                loss_fn(self.net_(X[idx]), Y[idx]).backward()
                opt.step()
            if va is None:
                continue
            self.net_.eval()
            with torch.no_grad():
                v = float(loss_fn(self.net_(X[va]), Y[va]))
            if v < best - 1e-7:
                best, wait = v, 0
                best_state = {k: t.clone() for k, t in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def _forward(self, X):
        torch = _torch()
        self.net_.eval()
        with torch.no_grad():
            return self.net_(torch.as_tensor(np.asarray(X, dtype=np.float32))).numpy()


class TorchMLPRegressor(RegressorMixin, _TorchMLP):
    def fit(self, X, y):
        import torch
        y = np.asarray(y, dtype=np.float32)
        self.multi_ = y.ndim == 2
        Y = y if self.multi_ else y[:, None]
        self.y_mean_, self.y_std_ = Y.mean(0), Y.std(0) + 1e-8  # standardized targets
        return self._fit(X, ((Y - self.y_mean_) / self.y_std_).astype(np.float32), torch.nn.MSELoss(), Y.shape[1])

    def predict(self, X):
        out = self._forward(X) * self.y_std_ + self.y_mean_
        return out if self.multi_ else out[:, 0]


class TorchMLPClassifier(ClassifierMixin, _TorchMLP):
    def fit(self, X, y):
        import torch
        self.classes_, idx = np.unique(np.asarray(y), return_inverse=True)
        return self._fit(X, idx.astype(np.int64), torch.nn.CrossEntropyLoss(), len(self.classes_))

    def predict_proba(self, X):
        z = self._forward(X)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def available(alg: str) -> bool:
    """True if the package behind `alg` imports; otherwise warn and return False."""
    mod = {"LGBM": "lightgbm", "XGB": "xgboost", "CAT": "catboost", "ANN": "torch"}.get(alg)
    if mod is None:
        return True
    try:
        __import__(mod)
        return True
    except ImportError:
        warnings.warn(f"{alg} skipped: package '{mod}' is not installed")
        return False
