"""All settings of the M-N-C CO2RR workflow in one place.

Sections: tasks and labels | feature sets | profiles | split and CV | imputation and reduction | estimators |
search grids of the study | quick grids | hyper-parameters selected in the study | interpretation |
association rules | candidate screening.
"""


def _r(a, b, step):
    return [round(a + i * step, 4) for i in range(int(round((b - a) / step)) + 1)]


# ---------------------------------------------------------------- tasks and labels
# kind: binary | multiclass | regression. Class labels = number of `edges` the target passes;
# right=True puts a value equal to an edge in the lower class (e.g. OVP = 0.50 V -> class 0).
# A task uses every row whose target is reported. `selected` names the core feature set.
TASKS = {
    "mfe90":    {"target": "MFE", "kind": "binary", "edges": [90], "right": False, "selected": "MFE"},
    "mfe95":    {"target": "MFE", "kind": "binary", "edges": [95], "right": False, "selected": "MFE"},
    "ovp_cls":  {"target": "OVP", "kind": "multiclass", "edges": [0.5, 0.8], "right": True, "selected": "OVP"},
    "ovp":      {"target": "OVP", "kind": "regression", "selected": "OVP"},
    "pcd_cls":  {"target": "PCD", "kind": "multiclass", "edges": [8, 20], "right": False, "selected": "PCD"},
    "pcd":      {"target": "PCD", "kind": "regression", "selected": "PCD"},
    "tof_cls":  {"target": "logTOF", "kind": "multiclass", "edges": [2, 4], "right": False, "selected": "TOF"},
    "tof":      {"target": "logTOF", "kind": "regression", "selected": "TOF"},
    "fe_curve": {"target": ["FE_05", "FE_06", "FE_07", "FE_08", "FE_09"], "kind": "regression", "selected": "MFE"},
}

FARADAY = 96485  # C mol-1, used in the TOF definition (data.py)

# ---------------------------------------------------------------- feature sets
# full = the 32 features; selected = core sets below; pca2/pca3/tsne2/tsne3 = the 32 features
# reduced to 2 or 3 dimensions inside the model pipeline.
FEATURE_SETS = ["full", "selected", "pca2", "pca3", "tsne2", "tsne3"]
SELECTED = {
    "MFE": ["IP", "ENEG", "NDE", "ZIF", "CTUBE", "CBLACK", "BIO", "MT", "NC", "MNN", "PYRID", "PYRRO",
            "RAMAN", "BET", "PTEMP", "PTIME", "RR", "EC", "CL", "EPH"],
    "OVP": ["IP", "ENEG", "NDE", "ZIF", "POLY", "CTUBE", "BIO", "MT", "NC", "MNN", "PYRID", "PYRRO",
            "RAMAN", "BET", "PTEMP", "PTIME", "RR", "EC", "CL", "NMT", "CPGC", "EPH"],
    "PCD": ["IP", "ENEG", "NDE", "ZIF", "CTUBE", "BIO", "MT", "NC", "MNN", "PYRID", "PYRRO", "RAMAN",
            "BET", "PTEMP", "RR", "FLOWCELL", "EC", "CL", "EPH"],
    "TOF": ["IP", "ENEG", "NDE", "GRAPHENE", "CTUBE", "BIO", "MT", "NC", "MNN", "PYRID", "PYRRO",
            "RAMAN", "BET", "PTEMP", "PTIME", "RR", "FLOWCELL", "EC", "CL", "CPGC", "EPH"],
}

# ---------------------------------------------------------------- profiles
# grids: "quick" = QUICK_GRIDS (1-2 points per algorithm); "study" = GRIDS, the search space of the study;
# "paper" = PAPER_PARAMS, one point per algorithm with the hyper-parameters selected in the study.
# imputer / tsne name an entry of IMPUTER / TSNE (train --imputer overrides the imputer).
PROFILES = {
    "quick": {"grids": "quick", "imputer": "median", "tsne": "quick"},
    "full":  {"grids": "study", "imputer": "iterative", "tsne": "full"},
    "paper": {"grids": "paper", "imputer": "iterative", "tsne": "full"},
}

# ---------------------------------------------------------------- split and cross-validation
# groups: optional database column (CLI --groups); rows with the same value stay together.
SPLIT = {"test_fraction": 0.1, "cv_folds": 5, "groups": None}
# CV metrics per task kind; "select" names the metric that picks the configuration and weights members.
SCORERS = {
    "regression": {"select": "r2", "metrics": {"r2": "r2", "mse": "neg_mean_squared_error",
                                               "rmse": "neg_root_mean_squared_error",
                                               "mae": "neg_mean_absolute_error"}},
    "binary":     {"select": "auc", "metrics": {"auc": "roc_auc", "accuracy": "accuracy", "f1": "f1"}},
    "multiclass": {"select": "auc", "metrics": {"auc": "roc_auc_ovr", "accuracy": "accuracy", "f1": "f1_macro"}},
}
N_JOBS = -1  # GridSearchCV workers

# ---------------------------------------------------------------- imputation and reduction
# The study imputed with IterativeImputer around a CatBoost regressor (800 trees, median start).
IMPUTER = {
    "iterative": {"estimator": "CAT", "n_estimators": 800, "initial_strategy": "median", "max_iter": 500,
                  "tol": 1e-3},
    "median": {},
}
REDUCE = {"standardize": False}  # PCA / t-SNE input: the imputed features (standardize=True adds a scaler)
TSNE = {  # rows not passed to fit are placed on the fitted embedding by distance-weighted kNN regression
    "full": {"perplexity": 30, "learning_rate": 500, "init": "random", "max_iter": 10000, "method": "exact",
             "n_neighbors": 5},
    "quick": {"perplexity": 30, "learning_rate": 500, "init": "random", "max_iter": 1000, "method": "barnes_hut",
              "n_neighbors": 5},
}

# ---------------------------------------------------------------- estimators
ALGORITHMS = ["LGBM", "XGB", "CAT", "GB", "RF", "ET", "DT", "ADA", "ANN"]  # ET = single extra-tree
ESTIMATOR_BASE = {  # settings added to every instance of these libraries
    "LGBM": {"subsample_freq": 1, "verbose": -1, "n_jobs": 1},
    "XGB": {"verbosity": 0, "n_jobs": 1},
    "CAT": {"verbose": 0, "allow_writing_files": False, "thread_count": 1},
}
ESTIMATOR_BASE_BY_KIND = {("CAT", "multiclass"): {"bootstrap_type": "Bernoulli"}}  # row sampling via `subsample`
# Fully connected net with `layers` hidden layers. Optimizer and early stopping per task kind as in the study:
# RMSprop for binary, Adam otherwise; regression stops after `patience` epochs without improvement on a
# `val_fraction` hold-out of the fit rows and keeps the best weights.
ANN = {"layers": 2, "optimizer": {"binary": "rmsprop", "multiclass": "adam", "regression": "adam"},
       "early_stopping": {"binary": False, "multiclass": False, "regression": True},
       "patience": 20, "val_fraction": 0.2, "threads": 1}
# fe_curve fits one model per potential; algorithms in this set predict all five outputs with one model.
NATIVE_MULTIOUTPUT = {"ANN"}

# ---------------------------------------------------------------- search grids of the study (profile "full")
# GRIDS[alg][family]; grid_family() maps a task / feature set to its family. A "task/feature_set" key
# replaces the family grid for that combination.
_LR11 = [0.001, 0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5]
_LR13 = _LR11 + [0.75, 1]
_LR21 = [0.001, 0.002, 0.004, 0.005, 0.006, 0.008, 0.01, 0.02, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.14, 0.15,
         0.16, 0.18, 0.2, 0.4, 0.5]
_LR24 = _LR21 + [0.6, 0.8, 1]
_LR_MFE = [0.03] + _r(0.04, 0.06, 0.002) + [0.07]
_LR_OVP = [0.05, 0.06, 0.07] + _r(0.08, 0.11, 0.002) + [0.12, 0.13, 0.14, 0.15]
_SS11 = _r(0.5, 1.0, 0.05)
_SS12 = [0.4] + _SS11
_SS13 = _r(0.4, 1.0, 0.05)
_SS25 = [0.3, 0.35] + _r(0.4, 0.6, 0.01) + [0.65, 0.7]
_REG = [0, 1e-5, 1e-4, 1e-3, 1e-2]
_N3, _N4, _N5 = [100, 200, 400], [50, 100, 200, 400], [50, 100, 200, 400, 800]
_D_GB = [3, 5, 7, 9, 11, 13, 16]
_D_TREE = [5, 6, 7, 8, 9, 10, 11, None]
_GB_CLS = {"criterion": ["friedman_mse", "squared_error"], "max_features": ["sqrt", "log2"],
           "loss": ["log_loss", "exponential"]}  # exponential: binary tasks only
_GB_REG = {"criterion": ["friedman_mse", "squared_error"], "max_features": [1.0, "sqrt", "log2"],
           "loss": ["squared_error", "absolute_error", "huber", "quantile"]}
_RF_CLS = {"max_depth": [3, 5, 7, 9, 11, None], "criterion": ["gini", "entropy"], "max_features": ["sqrt", "log2"]}
_RF_REG = {"max_depth": [3, 5, 7, 9, 11, None], "criterion": ["squared_error", "absolute_error"],
           "max_features": [1.0, "sqrt", "log2"]}
_TREE_CLS = {"max_depth": _D_TREE, "criterion": ["gini", "entropy"], "splitter": ["best", "random"],
             "max_features": ["sqrt", "log2"]}
_TREE_REG = {"max_depth": _D_TREE, "criterion": ["squared_error", "absolute_error"], "splitter": ["best", "random"],
             "max_features": [1.0, "sqrt", "log2"]}
_ADA_LOSS = {"loss": ["linear", "square", "exponential"]}
_ANN_CLS = {"hidden": [100, 200, 400, 600, 800], "epochs": list(range(100, 800, 100)), "dropout": [0, 0.25, 0.5],
            "batch_size": [8, 16, 32], "l2": [0, 1e-4, 1e-3], "activation": ["sigmoid", "tanh", "relu", "softsign"]}
_ANN_REG = {"hidden": list(range(200, 1000, 100)), "epochs": list(range(150, 850, 100)), "dropout": _r(0, 0.5, 0.1),
            "batch_size": [16, 24, 32], "l2": [0, 1e-4, 1e-3], "activation": ["relu"],
            "lr": [5e-4, 7.5e-4, 1e-3, 2.5e-3, 5e-3, 7.5e-3, 1e-2, 2e-2]}


def _lgbm_grid(lr, ss, depth=(5, 7, 9, 11, -1), n=_N4):
    return {"boosting_type": ["gbdt", "rf"], "learning_rate": lr, "subsample": ss, "n_estimators": n,
            "max_depth": list(depth), "reg_alpha": _REG, "reg_lambda": _REG}


def _xgb_grid(lr, ss, depth, n=_N4):
    return {"booster": ["gbtree"], "learning_rate": lr, "subsample": ss, "n_estimators": n, "max_depth": depth,
            "reg_alpha": _REG, "reg_lambda": _REG}


def _cat_grid(lr, ss, depth, n=_N4, plain=True):
    g = {"learning_rate": lr, "subsample": ss, "n_estimators": n, "max_depth": depth, "reg_lambda": _REG}
    return {**g, "boosting_type": ["Plain"]} if plain else g


def grid_family(task: str, feature_set: str) -> str:
    """mfe | cls | reg | tof | fe_curve | reduced_cls | reduced_reg."""
    reg = TASKS[task]["kind"] == "regression"
    if feature_set in ("pca2", "pca3", "tsne2", "tsne3"):
        return "reduced_reg" if reg else "reduced_cls"
    if task in ("mfe90", "mfe95"):
        return "mfe"
    if task in ("tof", "fe_curve"):
        return task
    return "reg" if reg else "cls"


_g = {
    "lgbm_cls": _lgbm_grid(_LR13, _SS13), "lgbm_red": _lgbm_grid(_LR24, _SS13, (5, 7, 9, 11, 13, -1)),
    "xgb_red": _xgb_grid(_LR24, _SS13, [5, 7, 9, 11, 13, None], _N3),
    "xgb_red3": _xgb_grid(_LR21, _SS13, [5, 7, 9, 11, 13, None], _N3),
    "cat_cls": _cat_grid(_LR13, _SS12, [5, 7, 9, 11]), "cat_red": _cat_grid(_LR21, _SS12, [5, 7, 9, 11, None]),
    "cat_red3": _cat_grid(_LR24, _SS12, [5, 7, 9, 11, None]),
    "cat_16": _cat_grid(_LR13, _SS12, [5, 7, 9, 11, 16], plain=False),
    "gb_reg": {"learning_rate": _LR13, "max_depth": _D_GB, **_GB_REG},
    "rf_cls": {"n_estimators": [10, 50, 100, 200, 400], **_RF_CLS},
    "rf_reg": {"n_estimators": [10, 50, 100, 200, 400], **_RF_REG},
    "ada_reg": {"learning_rate": _LR13, "n_estimators": [50, 100, 200], **_ADA_LOSS},
    "ann_reg": _ANN_REG,
}
GRIDS = {
    "LGBM": {"cls": _g["lgbm_cls"], "tof": _g["lgbm_cls"], "reg": _lgbm_grid(_LR13, _SS11),
             "fe_curve": _lgbm_grid(_LR11, _SS12), "mfe": _lgbm_grid(_LR_MFE, [0.35, 0.4, 0.45, 0.5, 0.6], n=_N3),
             "reduced_cls": _g["lgbm_red"], "reduced_reg": _g["lgbm_red"],
             "mfe95/full": _lgbm_grid([0.005, 0.006, 0.007, 0.008] + _r(0.0082, 0.0098, 0.0002) + _r(0.01, 0.03, 0.002),
                                      _SS25),
             "ovp/full": _lgbm_grid([0.03] + _r(0.04, 0.06, 0.001) + [0.07], _SS25)},
    "XGB": {"cls": _xgb_grid(_LR13, _SS13, [5, 7, 9, 11, 16]), "tof": _xgb_grid(_LR13, _SS13, [5, 7, 9, 11]),
            "reg": _xgb_grid(_LR13, _SS11, [5, 7, 9, 11, None]), "fe_curve": _xgb_grid(_LR11, _SS13, [5, 7, 9, 11, 16]),
            "mfe": _xgb_grid(_r(0.01, 0.03, 0.002), _r(0.6, 0.8, 0.05), [5, 7, 9, 11, None], _N3),
            "reduced_cls": _g["xgb_red"], "reduced_reg": _g["xgb_red"],
            "mfe95/pca3": _g["xgb_red3"], "mfe95/tsne3": _g["xgb_red3"],
            "mfe95/full": _xgb_grid([0.05, 0.06, 0.07, 0.08, 0.09] + _r(0.091, 0.099, 0.001) + _r(0.1, 0.2, 0.01),
                                    [0.6, 0.65, 0.7, 0.8, 0.85, 0.9, 0.95, 1], [5, 7, 9, 11, 16]),
            "ovp/full": _xgb_grid(_LR_OVP, _SS13, [5, 7, 9, 11, 16])},
    "CAT": {"cls": _g["cat_cls"], "tof": _g["cat_cls"], "reg": _cat_grid(_LR13, _SS11, [5, 7, 9, 11]),
            "fe_curve": _cat_grid(_LR11, _SS12, [5, 7, 9, 11], plain=False),
            "mfe": _cat_grid(_r(0.01, 0.015, 0.001) + _r(0.02, 0.1, 0.01) + [0.2, 1],
                             [0.4] + _r(0.5, 0.9, 0.05) + [1], [5, 7, 9, 11, None], _N3, plain=False),
            "reduced_cls": _g["cat_red"], "reduced_reg": _g["cat_red"],
            "mfe95/pca3": _g["cat_red3"], "mfe95/tsne3": _g["cat_red3"],
            "mfe95/full": _g["cat_16"], "ovp/full": _g["cat_16"]},
    "GB": {"cls": {"learning_rate": _LR13, "n_estimators": _N4, "max_depth": _D_GB, **_GB_CLS},
           "reg": _g["gb_reg"], "tof": _g["gb_reg"], "fe_curve": {"learning_rate": _LR11, **_GB_REG},
           "mfe": {"learning_rate": _LR_MFE, "n_estimators": _N4, "max_depth": [3, 5, 7, 9, 11], **_GB_CLS},
           "reduced_cls": {"learning_rate": _LR24, "n_estimators": _N4, "max_depth": _D_GB, **_GB_CLS},
           "reduced_reg": {"learning_rate": _LR24, "n_estimators": _N4, "max_depth": _D_GB, **_GB_REG},
           "mfe95/full": {"learning_rate": [0.7, 0.8] + _r(0.9, 1.1, 0.01) + [1.2, 1.3],
                          "max_depth": [3, 5, 7, 9, 11, 16], **_GB_CLS},
           "ovp/full": {"learning_rate": _LR_OVP, **_GB_REG}},
    "RF": {"cls": _g["rf_cls"], "mfe": {"n_estimators": _N3, **_RF_CLS}, "mfe95/full": _g["rf_cls"],
           "reg": _g["rf_reg"], "tof": _g["rf_reg"], "fe_curve": _g["rf_reg"],
           "reduced_cls": {"n_estimators": _N4, **_RF_CLS}, "reduced_reg": {"n_estimators": _N4, **_RF_REG}},
    "ET": {"cls": _TREE_CLS, "mfe": _TREE_CLS, "reduced_cls": _TREE_CLS,
           "reg": _TREE_REG, "tof": _TREE_REG, "fe_curve": _TREE_REG, "reduced_reg": _TREE_REG},
    "DT": {"cls": _TREE_CLS, "mfe": _TREE_CLS, "reduced_cls": _TREE_CLS,
           "reg": _TREE_REG, "tof": _TREE_REG, "fe_curve": _TREE_REG, "reduced_reg": _TREE_REG},
    "ADA": {"cls": {"learning_rate": _r(0.5, 1.5, 0.1), "n_estimators": _N4},
            "ovp_cls/selected": {"learning_rate": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
                                 + _r(0.6, 1.5, 0.1), "n_estimators": _N4},
            "tof_cls/selected": {"learning_rate": _LR13, "n_estimators": _N4},
            "reg": _g["ada_reg"], "tof": _g["ada_reg"],
            "fe_curve": {"learning_rate": _LR11, "n_estimators": [50, 100, 200], **_ADA_LOSS},
            "mfe": {"learning_rate": _r(0.1, 0.3, 0.01) + [0.4, 0.51], "n_estimators": _N5},
            "reduced_cls": {"learning_rate": _LR24, "n_estimators": _N5},
            "reduced_reg": {"learning_rate": _LR24, "n_estimators": _N5, **_ADA_LOSS},
            "mfe95/full": {"learning_rate": _r(0.005, 0.009, 0.001) + _r(0.0092, 0.0098, 0.0002)
                           + _r(0.01, 0.02, 0.002), "n_estimators": [30, 40, 50, 100, 200]},
            "ovp/full": {"learning_rate": _r(0.1, 0.3, 0.01), "n_estimators": [50, 100, 200], **_ADA_LOSS}},
    "ANN": {"cls": _ANN_CLS, "mfe": _ANN_CLS, "reduced_cls": _ANN_CLS,
            "reg": _ANN_REG, "tof": _ANN_REG, "reduced_reg": _ANN_REG,
            "fe_curve": {**_ANN_REG, "hidden": list(range(100, 1000, 50)), "epochs": list(range(50, 950, 50))}},
}
GRIDS["ADA"]["pcd_cls/selected"] = GRIDS["ADA"]["ovp_cls/selected"]

# ---------------------------------------------------------------- quick grids (profile "quick")
QUICK_GRIDS = {  # same for every task
    "LGBM": {"n_estimators": [200], "learning_rate": [0.05], "max_depth": [-1, 7]},
    "XGB": {"n_estimators": [200], "learning_rate": [0.05], "max_depth": [5]},
    "CAT": {"n_estimators": [200], "learning_rate": [0.05], "max_depth": [5]},
    "GB": {"n_estimators": [200], "learning_rate": [0.05], "max_depth": [3]},
    "RF": {"n_estimators": [200], "max_features": ["sqrt", 1.0]},
    "ET": {"max_depth": [8, None]},
    "DT": {"max_depth": [6, None]},
    "ADA": {"n_estimators": [100]},
    "ANN": {"hidden": [200], "epochs": [200], "dropout": [0.1]},
}

# ---------------------------------------------------------------- hyper-parameters selected in the study
# Profile "paper". PAPER_PARAMS[(task, feature_set)][alg]: the model settings reported in the study
# (Supplementary Tables S4-S51). The "paper" profile skips combinations without an entry; fe_curve has none.
def _opt(d, **kw):
    return {**d, **{k: v for k, v in kw.items() if v is not None}}


def _lgbm(lr, d, n, a, l, ss):
    return {"boosting_type": "gbdt", "learning_rate": lr, "max_depth": d, "n_estimators": n, "reg_alpha": a,
            "reg_lambda": l, "subsample": ss}


def _xgb(lr, d, n, a, l, ss):
    return {"booster": "gbtree", "learning_rate": lr, "max_depth": d, "n_estimators": n, "reg_alpha": a,
            "reg_lambda": l, "subsample": ss}


def _cat(d, l, ss, lr=None, n=None, bt="Plain"):
    return _opt({"max_depth": d, "reg_lambda": l, "subsample": ss}, learning_rate=lr, n_estimators=n, boosting_type=bt)


def _gb(lr, loss, mf, crit=None, depth=None, n=None):
    return _opt({"learning_rate": lr, "loss": loss, "max_features": mf}, criterion=crit, max_depth=depth,
                n_estimators=n)


def _rf(crit, d, mf, n):
    return {"criterion": crit, "max_depth": d, "max_features": mf, "n_estimators": n}


def _tree(crit, d, mf, splitter):
    return {"criterion": crit, "max_depth": d, "max_features": mf, "splitter": splitter}


def _ada(lr, n, loss=None):
    return _opt({"learning_rate": lr, "n_estimators": n}, loss=loss)


def _ann(hidden, epochs, dropout, batch, l2, act, lr=None):
    return _opt({"hidden": hidden, "epochs": epochs, "dropout": dropout, "batch_size": batch, "l2": l2,
                 "activation": act}, lr=lr)


PAPER_PARAMS = {
    ("mfe90", "full"): {
        "LGBM": _lgbm(0.048, 7, 400, 0.001, 0.0001, 0.35), "XGB": _xgb(0.024, 5, 100, 1e-5, 0.001, 0.65),
        "CAT": _cat(7, 0.01, 0.5, lr=0.014, n=100, bt=None),
        "GB": _gb(0.042, "exponential", "sqrt", crit="friedman_mse", depth=9, n=100),
        "RF": _rf("entropy", 11, "sqrt", 400), "ET": _tree("gini", 7, "sqrt", "best"),
        "DT": _tree("gini", 7, "sqrt", "best"), "ADA": _ada(0.2, 400),
        "ANN": _ann(800, 600, 0.5, 32, 0.0001, "softsign")},
    ("mfe90", "selected"): {
        "LGBM": _lgbm(0.03, 5, 200, 0.0001, 0.0001, 0.35), "XGB": _xgb(0.016, 5, 100, 0.01, 0, 0.65),
        "CAT": _cat(7, 0.01, 0.9, lr=0.01, n=100, bt=None),
        "GB": _gb(0.046, "exponential", "sqrt", crit="squared_error", depth=5, n=50),
        "RF": _rf("entropy", 9, "sqrt", 200), "ET": _tree("gini", 9, "sqrt", "best"),
        "DT": _tree("gini", 9, "sqrt", "best"), "ADA": _ada(0.24, 200), "ANN": _ann(800, 500, 0, 16, 0.001, "relu")},
    ("mfe90", "pca2"): {
        "LGBM": _lgbm(0.005, 11, 400, 0, 0.001, 0.4), "XGB": _xgb(0.001, 5, 100, 0.001, 0.01, 0.55),
        "GB": _gb(0.005, "log_loss", "sqrt", depth=16, n=50), "RF": _rf("gini", 5, "sqrt", 50),
        "ET": _tree("gini", 5, "sqrt", "best"), "DT": _tree("gini", 5, "sqrt", "best"), "ADA": _ada(0.04, 800),
        "ANN": _ann(200, 200, 0, 16, 0.001, "tanh")},
    ("mfe90", "pca3"): {
        "LGBM": _lgbm(0.15, 9, 100, 0, 0.01, 0.4), "XGB": _xgb(0.1, 5, 200, 0.001, 1e-5, 0.45),
        "CAT": _cat(5, 0, 0.75, lr=0.06, n=200),
        "GB": _gb(0.8, "log_loss", "sqrt", crit="friedman_mse", depth=9, n=400),
        "RF": _rf("entropy", 11, "sqrt", 200), "ET": _tree("entropy", 11, "sqrt", "best"),
        "DT": _tree("entropy", 11, "sqrt", "best"), "ANN": _ann(400, 700, 0, 16, 0, "relu")},
    ("mfe90", "tsne2"): {
        "LGBM": _lgbm(0.02, 5, 100, 0.01, 0, 0.4), "XGB": _xgb(0.01, 5, 100, 0, 0, 0.45),
        "CAT": _cat(9, 0.001, 0.8, lr=0.01, n=200), "GB": _gb(1, "log_loss", "sqrt", depth=16, n=200),
        "RF": _rf("gini", 5, "sqrt", 50), "ET": _tree("gini", 6, "sqrt", "random"),
        "DT": _tree("gini", 6, "sqrt", "random"), "ADA": _ada(0.08, 800), "ANN": _ann(800, 400, 0.5, 32, 0, "tanh")},
    ("mfe90", "tsne3"): {
        "LGBM": _lgbm(0.004, 7, 200, 0.01, 0.01, 0.4), "XGB": _xgb(0.001, 7, 100, 0, 0.01, 0.45),
        "CAT": _cat(5, 0.01, 0.5, lr=0.16, n=50),
        "GB": _gb(1, "log_loss", "sqrt", crit="squared_error", depth=9, n=400), "RF": _rf("gini", 3, "sqrt", 200),
        "ET": _tree("gini", 9, "sqrt", "random"), "DT": _tree("gini", 9, "sqrt", "random"), "ADA": _ada(0.001, 50),
        "ANN": _ann(800, 300, 0.5, 8, 0, "relu")},
    ("mfe95", "full"): {
        "LGBM": _lgbm(0.005, 5, 200, 0, 0, 0.3), "XGB": _xgb(0.13, 5, 50, 0.01, 0.001, 0.6),
        "CAT": _cat(9, 0.01, 0.55, lr=0.0025, n=50),
        "GB": _gb(0.99, "log_loss", "sqrt", crit="friedman_mse", depth=16), "RF": _rf("entropy", 7, "sqrt", 200),
        "ET": _tree("entropy", 5, "sqrt", "best"), "DT": _tree("entropy", 5, "sqrt", "best"), "ADA": _ada(0.005, 30),
        "ANN": _ann(800, 200, 0.5, 32, 0, "tanh")},
    ("mfe95", "selected"): {
        "LGBM": _lgbm(0.07, 5, 100, 0.01, 0.01, 0.35), "XGB": _xgb(0.028, 5, 200, 0.01, 0.001, 0.7),
        "CAT": _cat(5, 0.0001, 0.6, lr=0.01, n=200, bt=None),
        "GB": _gb(0.04, "exponential", "sqrt", crit="friedman_mse", depth=7, n=50),
        "RF": _rf("gini", 7, "sqrt", 400), "ET": _tree("entropy", 6, "sqrt", "random"),
        "DT": _tree("entropy", 6, "sqrt", "random"), "ADA": _ada(0.1, 50), "ANN": _ann(600, 300, 0, 16, 0, "relu")},
    ("mfe95", "pca2"): {
        "LGBM": _lgbm(0.04, 7, 50, 0.01, 0, 0.4), "XGB": _xgb(0.005, 5, 400, 0.01, 0, 0.45),
        "ET": _tree("gini", 7, "sqrt", "random"), "DT": _tree("gini", 7, "sqrt", "random"), "ADA": _ada(0.001, 50),
        "ANN": _ann(800, 600, 0.5, 16, 0.001, "softsign")},
    ("mfe95", "pca3"): {
        "LGBM": _lgbm(0.12, 7, 50, 0.001, 0, 0.4), "XGB": _xgb(0.004, 11, 400, 0.001, 0.001, 0.4),
        "CAT": _cat(11, 0.001, 0.75, lr=0.004, n=200),
        "GB": _gb(0.01, "log_loss", "sqrt", crit="friedman_mse", depth=3, n=200), "RF": _rf("gini", 5, "sqrt", 400),
        "ET": _tree("gini", 5, "sqrt", "random"), "DT": _tree("gini", 5, "sqrt", "random"), "ADA": _ada(0.6, 50),
        "ANN": _ann(200, 500, 0.25, 8, 0, "softsign")},
    ("mfe95", "tsne2"): {
        "LGBM": _lgbm(0.006, 7, 400, 1e-5, 0, 0.4), "XGB": _xgb(0.001, 5, 100, 0, 0, 1),
        "CAT": _cat(5, 0.0001, 0.7, lr=0.01, n=400),
        "GB": _gb(0.18, "exponential", "sqrt", crit="friedman_mse", depth=3, n=50),
        "RF": _rf("entropy", 5, "sqrt", 400), "ET": _tree("gini", 6, "sqrt", "best"),
        "DT": _tree("gini", 6, "sqrt", "best"), "ADA": _ada(0.16, 100),
        "ANN": _ann(600, 100, 0.25, 32, 0.0001, "tanh")},
    ("mfe95", "tsne3"): {
        "LGBM": _lgbm(0.04, 9, 50, 0.001, 0.001, 0.4), "XGB": _xgb(0.02, 5, 100, 0.01, 0, 0.7),
        "CAT": _cat(5, 1e-5, 0.55, lr=0.004, n=400), "GB": _gb(0.01, "exponential", "sqrt", depth=11, n=100),
        "RF": _rf("gini", 3, "sqrt", 50), "ET": _tree("gini", 6, "sqrt", "best"),
        "DT": _tree("gini", 6, "sqrt", "best"), "ADA": _ada(0.15, 50),
        "ANN": _ann(200, 400, 0.25, 32, 0.0001, "tanh")},
    ("ovp_cls", "full"): {
        "LGBM": _lgbm(0.5, 9, 100, 0, 0.01, 0.4), "XGB": _xgb(0.1, 11, 200, 0.0001, 0.0001, 0.55),
        "CAT": _cat(5, 0, 0.8, lr=0.1, n=100), "GB": _gb(0.25, "log_loss", "sqrt", depth=7, n=50),
        "RF": _rf("gini", 11, "sqrt", 50), "ET": _tree("gini", 6, "sqrt", "best"),
        "DT": _tree("gini", 6, "sqrt", "best"), "ADA": _ada(0.02, 50),
        "ANN": _ann(800, 600, 0.5, 32, 0.0001, "softsign")},
    ("ovp_cls", "selected"): {
        "LGBM": _lgbm(0.75, 11, 50, 0, 0.01, 0.4), "XGB": _xgb(0.25, 5, 100, 0.01, 0.0001, 0.5),
        "CAT": _cat(7, 0.01, 0.75, lr=0.075, n=50),
        "GB": _gb(0.05, "log_loss", "sqrt", crit="friedman_mse", depth=3, n=400),
        "RF": _rf("entropy", 9, "sqrt", 10), "ET": _tree("entropy", 8, "sqrt", "best"),
        "DT": _tree("entropy", 8, "sqrt", "best"), "ADA": _ada(0.005, 200),
        "ANN": _ann(600, 500, 0, 32, 0.001, "softsign")},
    ("ovp_cls", "pca2"): {
        "LGBM": _lgbm(0.001, 11, 400, 0, 0, 0.4), "XGB": _xgb(0.18, 5, 100, 0.001, 0.001, 0.8),
        "CAT": _cat(5, 0, 0.7, lr=0.5, n=50),
        "GB": _gb(0.14, "log_loss", "sqrt", crit="friedman_mse", depth=3, n=100), "RF": _rf("gini", 9, "sqrt", 100),
        "ET": _tree("gini", 8, "sqrt", "random"), "DT": _tree("gini", 8, "sqrt", "random"), "ADA": _ada(0.02, 200),
        "ANN": _ann(800, 200, 0.25, 16, 0.001, "sigmoid")},
    ("ovp_cls", "pca3"): {
        "LGBM": _lgbm(0.02, 5, 200, 0.0001, 0.001, 0.4), "XGB": _xgb(0.006, 5, 400, 0.001, 0.001, 0.5),
        "CAT": _cat(9, 0.01, 0.75, lr=0.12, n=50),
        "GB": _gb(0.05, "log_loss", "sqrt", crit="friedman_mse", depth=3, n=50), "RF": _rf("gini", 5, "sqrt", 50),
        "ET": _tree("gini", 5, "sqrt", "best"), "DT": _tree("gini", 5, "sqrt", "best"), "ADA": _ada(0.08, 800),
        "ANN": _ann(100, 300, 0, 16, 0.0001, "tanh")},
    ("ovp_cls", "tsne2"): {
        "LGBM": _lgbm(0.001, 11, 200, 0, 0, 0.4), "XGB": _xgb(1, 13, 100, 0.0001, 1e-5, 0.5),
        "ET": _tree("entropy", 7, "sqrt", "best"), "DT": _tree("entropy", 7, "sqrt", "best"), "ADA": _ada(0.6, 100),
        "ANN": _ann(800, 700, 0.25, 8, 0, "relu")},
    ("ovp_cls", "tsne3"): {
        "LGBM": _lgbm(0.01, 9, 50, 0, 0.01, 0.4), "XGB": _xgb(0.006, 9, 100, 0, 0, 0.55),
        "CAT": _cat(11, 1e-5, 0.7, lr=0.4, n=400), "GB": _gb(0.005, "log_loss", "sqrt", depth=3, n=100),
        "RF": _rf("entropy", 5, "sqrt", 100), "ADA": _ada(0.18, 50), "ANN": _ann(100, 400, 0, 32, 0, "relu")},
    ("ovp", "full"): {
        "LGBM": _lgbm(0.05, 9, 100, 1e-5, 0.001, 0.3), "XGB": _xgb(0.05, 11, 100, 0.01, 1e-5, 0.55),
        "CAT": _cat(7, 0.0001, 0.65, lr=0.1, n=100, bt=None), "GB": _gb(0.1, "squared_error", 1.0),
        "RF": _rf("absolute_error", None, "sqrt", 100), "ET": _tree("squared_error", 6, 1.0, "random"),
        "DT": _tree("squared_error", 6, 1.0, "random"), "ADA": _ada(0.21, 50, "exponential"),
        "ANN": _ann(300, 750, 0, 24, 0.0001, "relu", lr=0.01)},
    ("ovp", "selected"): {
        "LGBM": _lgbm(0.05, 7, 100, 0.0001, 1e-5, 0.5), "XGB": _xgb(0.0075, 11, 400, 0.001, 1e-5, 0.5),
        "CAT": _cat(7, 0.01, 0.55, lr=0.05, n=200), "GB": _gb(0.05, "absolute_error", "sqrt", depth=11),
        "RF": _rf("squared_error", None, "sqrt", 50), "ET": _tree("squared_error", 5, 1.0, "best"),
        "DT": _tree("squared_error", 5, 1.0, "best"), "ADA": _ada(0.075, 200, "linear"),
        "ANN": _ann(400, 550, 0, 32, 0.001, "relu", lr=0.005)},
    ("ovp", "pca2"): {
        "LGBM": _lgbm(0.02, 11, 50, 0, 0.01, 0.4), "XGB": _xgb(0.004, 5, 400, 0.01, 0.001, 0.4),
        "CAT": _cat(5, 0.001, 0.4), "GB": _gb(0.008, "absolute_error", 1.0, depth=16, n=100),
        "RF": _rf("squared_error", 3, "sqrt", 50), "ET": _tree("squared_error", 5, 1.0, "random"),
        "DT": _tree("squared_error", 5, 1.0, "random"), "ADA": _ada(0.002, 800, "exponential"),
        "ANN": _ann(300, 750, 0, 16, 0.0001, "relu", lr=0.0025)},
    ("ovp", "pca3"): {
        "LGBM": _lgbm(0.06, 9, 100, 0.01, 0.001, 0.4), "XGB": _xgb(0.008, 9, 200, 0.01, 0.0001, 0.4),
        "CAT": _cat(5, 0.001, 0.4), "GB": _gb(0.005, "squared_error", "sqrt", depth=16, n=200),
        "RF": _rf("absolute_error", 7, 1.0, 100), "ET": _tree("squared_error", 9, 1.0, "random"),
        "DT": _tree("squared_error", 9, 1.0, "random")},
    ("ovp", "tsne2"): {
        "LGBM": _lgbm(0.006, 11, 100, 0, 0.001, 0.4), "XGB": _xgb(0.01, 5, 200, 0.0001, 0.001, 0.4),
        "CAT": _cat(5, 0.01, 0.4), "GB": _gb(0.002, "squared_error", "sqrt", crit="squared_error", depth=16, n=200),
        "RF": _rf("absolute_error", 7, "sqrt", 50), "ET": _tree("squared_error", 5, "sqrt", "random"),
        "DT": _tree("squared_error", 5, "sqrt", "random"), "ADA": _ada(0.12, 50, "linear"),
        "ANN": _ann(200, 550, 0.1, 16, 0.0001, "relu", lr=0.02)},
    ("ovp", "tsne3"): {
        "LGBM": _lgbm(0.008, 9, 100, 0.01, 0.01, 0.4), "XGB": _xgb(0.02, 5, 100, 0.01, 0.001, 0.4),
        "CAT": _cat(5, 0.0001, 0.4), "GB": _gb(0.01, "squared_error", "sqrt", crit="squared_error", depth=16, n=50),
        "RF": _rf("squared_error", 5, "sqrt", 100), "ET": _tree("squared_error", 5, "sqrt", "random"),
        "DT": _tree("squared_error", 5, "sqrt", "random"), "ADA": _ada(0.001, 50, "linear"),
        "ANN": _ann(200, 350, 0, 24, 0, "relu", lr=0.0005)},
    ("pcd_cls", "full"): {
        "LGBM": _lgbm(0.25, 5, 50, 0, 0.001, 0.4), "XGB": _xgb(0.075, 7, 100, 0.01, 0.001, 0.4),
        "CAT": _cat(11, 0, 0.7, lr=0.1, n=50), "GB": _gb(1, "log_loss", "sqrt", depth=16, n=400),
        "RF": _rf("entropy", 9, "sqrt", 200), "ET": _tree("gini", 6, "sqrt", "best"),
        "DT": _tree("gini", 6, "sqrt", "best"), "ADA": _ada(0.02, 400), "ANN": _ann(800, 300, 0, 32, 0.0001, "relu")},
    ("pcd_cls", "selected"): {
        "LGBM": _lgbm(1, 5, 50, 1e-5, 1e-5, 0.4), "XGB": _xgb(1, 7, 200, 0, 0.01, 0.9),
        "CAT": _cat(11, 0.01, 0.5, lr=0.5, n=100), "GB": _gb(0.5, "log_loss", "sqrt", depth=13, n=50),
        "RF": _rf("entropy", None, "sqrt", 200), "ET": _tree("gini", 6, "sqrt", "random"),
        "DT": _tree("gini", 6, "sqrt", "random"), "ADA": _ada(0.02, 400), "ANN": _ann(800, 600, 0.25, 8, 0, "tanh")},
    ("pcd_cls", "pca2"): {
        "LGBM": _lgbm(0.02, 5, 200, 0.0001, 0.01, 0.4), "XGB": _xgb(0.002, 5, 100, 0, 0, 0.55),
        "CAT": _cat(7, 0, 0.8, lr=0.06, n=50),
        "GB": _gb(0.005, "log_loss", "sqrt", crit="friedman_mse", depth=5, n=200),
        "RF": _rf("entropy", 7, "sqrt", 200), "ET": _tree("gini", 8, "sqrt", "random"),
        "DT": _tree("gini", 8, "sqrt", "random"), "ADA": _ada(0.001, 400),
        "ANN": _ann(800, 700, 0.5, 32, 0.0001, "sigmoid")},
    ("pcd_cls", "pca3"): {
        "LGBM": _lgbm(0.006, 5, 400, 1e-5, 0, 0.4), "XGB": _xgb(0.02, 5, 100, 0, 0.01, 0.6),
        "CAT": _cat(7, 0, 0.55, lr=0.01, n=400), "GB": _gb(0.004, "log_loss", "sqrt", depth=9, n=200),
        "ET": _tree("gini", 7, "sqrt", "random"), "DT": _tree("gini", 7, "sqrt", "random"), "ADA": _ada(0.08, 800),
        "ANN": _ann(800, 100, 0.5, 32, 0.0001, "sigmoid")},
    ("pcd_cls", "tsne2"): {
        "LGBM": _lgbm(0.006, 5, 200, 0.0001, 0.0001, 0.4), "XGB": _xgb(0.001, 13, 100, 0, 0, 0.4),
        "CAT": _cat(5, 0, 0.85, lr=0.04, n=200),
        "GB": _gb(0.006, "log_loss", "sqrt", crit="squared_error", depth=7, n=100),
        "RF": _rf("entropy", 3, "sqrt", 400), "ET": _tree("gini", 5, "sqrt", "random"),
        "DT": _tree("gini", 5, "sqrt", "random"), "ADA": _ada(0.2, 100),
        "ANN": _ann(400, 400, 0, 32, 0.0001, "tanh")},
    ("pcd_cls", "tsne3"): {
        "LGBM": _lgbm(0.005, 7, 400, 0.001, 0.0001, 0.4), "XGB": _xgb(0.02, 5, 100, 0.001, 0.001, 0.7),
        "CAT": _cat(5, 0.001, 0.8, lr=0.08, n=100),
        "GB": _gb(0.02, "log_loss", "sqrt", crit="squared_error", depth=9, n=50),
        "RF": _rf("entropy", 9, "sqrt", 200), "ET": _tree("gini", 5, "sqrt", "random"),
        "DT": _tree("gini", 5, "sqrt", "random"), "ADA": _ada(0.18, 200),
        "ANN": _ann(800, 100, 0.5, 8, 0.0001, "tanh")},
    ("pcd", "full"): {
        "LGBM": _lgbm(0.0075, 11, 100, 0.01, 0, 0.5), "XGB": _xgb(0.01, 9, 100, 0.0001, 0.001, 0.65),
        "CAT": _cat(5, 0.01, 0.7, lr=0.1, n=400), "GB": _gb(0.075, "huber", 1.0, crit="squared_error", depth=7),
        "RF": _rf("absolute_error", 5, "sqrt", 50), "ET": _tree("absolute_error", 5, 1.0, "random"),
        "DT": _tree("absolute_error", 5, 1.0, "random"), "ADA": _ada(0.025, 100, "square"),
        "ANN": _ann(200, 150, 0.1, 32, 0.0001, "relu", lr=0.0025)},
    ("pcd", "selected"): {
        "LGBM": _lgbm(0.0075, 9, 100, 0, 1e-5, 0.5), "XGB": _xgb(0.0025, 11, 400, 1e-5, 0.001, 0.7),
        "CAT": _cat(5, 0.01, 0.8, lr=0.25, n=50), "GB": _gb(0.025, "huber", 1.0, crit="squared_error", depth=7),
        "RF": _rf("squared_error", None, "sqrt", 200), "ET": _tree("absolute_error", 11, 1.0, "random"),
        "DT": _tree("absolute_error", 11, 1.0, "random"), "ADA": _ada(0.001, 50, "linear"),
        "ANN": _ann(800, 350, 0.3, 24, 0.001, "relu", lr=0.001)},
    ("pcd", "pca2"): {
        "LGBM": _lgbm(0.002, 7, 100, 0, 0.01, 0.4), "XGB": _xgb(0.004, 13, 100, 0, 0.0001, 0.45),
        "CAT": _cat(5, 1e-5, 0.5), "GB": _gb(0.02, "absolute_error", 1.0, crit="squared_error", depth=13, n=400),
        "ET": _tree("squared_error", 5, "sqrt", "random"), "DT": _tree("squared_error", 5, "sqrt", "random"),
        "ADA": _ada(0.01, 50, "square"), "ANN": _ann(600, 550, 0, 16, 0.001, "relu", lr=0.001)},
    ("pcd", "pca3"): {
        "LGBM": _lgbm(0.002, 9, 100, 0.01, 0.01, 0.4), "XGB": _xgb(0.004, 13, 100, 0, 0.01, 0.4),
        "CAT": _cat(5, 0.001, 0.4), "GB": _gb(0.006, "absolute_error", 1.0, crit="friedman_mse", depth=16, n=400),
        "RF": _rf("absolute_error", 7, "sqrt", 400), "ET": _tree("squared_error", 9, "sqrt", "random"),
        "DT": _tree("squared_error", 9, "sqrt", "random"), "ADA": _ada(0.002, 100, "exponential"),
        "ANN": _ann(900, 150, 0, 24, 0, "relu", lr=0.00075)},
    ("pcd", "tsne2"): {
        "LGBM": _lgbm(0.006, 7, 50, 0, 0.01, 0.4), "XGB": _xgb(0.001, 13, 400, 0, 0.01, 0.4),
        "CAT": _cat(5, 0.01, 0.65), "GB": _gb(0.008, "huber", "sqrt", crit="squared_error", depth=5, n=200),
        "RF": _rf("absolute_error", 9, "sqrt", 50), "ET": _tree("absolute_error", 5, 1.0, "random"),
        "DT": _tree("absolute_error", 5, 1.0, "random"), "ANN": _ann(600, 650, 0.1, 16, 0, "relu", lr=0.02)},
    ("pcd", "tsne3"): {
        "LGBM": _lgbm(0.001, 5, 100, 0.01, 0.01, 0.4), "XGB": _xgb(0.001, 13, 400, 0.01, 0.01, 0.4),
        "CAT": _cat(9, 0.01, 0.85),
        "GB": _gb(0.008, "absolute_error", "sqrt", crit="squared_error", depth=16, n=100),
        "RF": _rf("squared_error", 3, "sqrt", 400), "ADA": _ada(0.04, 100, "square"),
        "ANN": _ann(700, 150, 0, 16, 0, "relu", lr=0.005)},
    ("tof_cls", "full"): {
        "LGBM": _lgbm(0.025, 5, 100, 0.001, 0.0001, 0.4), "XGB": _xgb(0.025, 11, 200, 1e-5, 0.001, 0.45),
        "CAT": _cat(7, 1e-5, 0.8, lr=0.75, n=400),
        "GB": _gb(1, "log_loss", "sqrt", crit="squared_error", depth=7, n=200),
        "RF": _rf("entropy", None, "sqrt", 400), "ET": _tree("entropy", 7, "sqrt", "best"),
        "DT": _tree("entropy", 7, "sqrt", "best"), "ADA": _ada(0.5, 50),
        "ANN": _ann(800, 200, 0.5, 16, 0.0001, "relu")},
    ("tof_cls", "selected"): {
        "LGBM": _lgbm(1, 5, 50, 0.01, 0, 0.4), "XGB": _xgb(0.25, 11, 50, 0.01, 0.01, 0.7),
        "CAT": _cat(7, 0.01, 0.9, lr=0.25, n=50),
        "GB": _gb(1, "log_loss", "sqrt", crit="squared_error", depth=9, n=100), "RF": _rf("entropy", 9, "sqrt", 50),
        "ET": _tree("entropy", 5, "sqrt", "random"), "DT": _tree("entropy", 5, "sqrt", "random"),
        "ADA": _ada(0.001, 50), "ANN": _ann(800, 700, 0.5, 32, 0.0001, "softsign")},
    ("tof_cls", "pca2"): {
        "LGBM": _lgbm(0.001, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.006, 5, 200, 0.0001, 0.01, 0.75),
        "CAT": _cat(5, 0, 0.55, lr=0.02, n=400), "GB": _gb(0.006, "log_loss", "sqrt", depth=7, n=100),
        "RF": _rf("entropy", 7, "sqrt", 400), "ET": _tree("gini", 7, "sqrt", "random"),
        "DT": _tree("gini", 7, "sqrt", "random"), "ADA": _ada(0.12, 50),
        "ANN": _ann(800, 600, 0.5, 32, 0.001, "tanh")},
    ("tof_cls", "pca3"): {
        "LGBM": _lgbm(0.001, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.04, 5, 100, 0, 0, 0.8),
        "CAT": _cat(5, 0, 0.6, lr=0.2, n=100), "GB": _gb(0.01, "log_loss", "sqrt", depth=16, n=50),
        "RF": _rf("entropy", 3, "sqrt", 200), "ET": _tree("gini", 5, "sqrt", "random"),
        "DT": _tree("gini", 5, "sqrt", "random"), "ADA": _ada(0.001, 50),
        "ANN": _ann(800, 600, 0.5, 8, 0, "softsign")},
    ("tof_cls", "tsne2"): {
        "LGBM": _lgbm(0.001, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.006, 5, 200, 0.0001, 0.01, 0.75),
        "CAT": _cat(5, 0, 0.55, lr=0.02, n=400), "GB": _gb(0.006, "log_loss", "sqrt", depth=7, n=100),
        "RF": _rf("entropy", 7, "sqrt", 400), "ET": _tree("gini", 7, "sqrt", "random"),
        "DT": _tree("gini", 7, "sqrt", "random"), "ADA": _ada(0.12, 50),
        "ANN": _ann(800, 600, 0.5, 32, 0.001, "tanh")},
    ("tof_cls", "tsne3"): {
        "LGBM": _lgbm(0.001, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.04, 5, 100, 0, 0, 0.8),
        "CAT": _cat(5, 0, 0.6, lr=0.2, n=100), "GB": _gb(0.01, "log_loss", "sqrt", depth=16, n=50),
        "RF": _rf("entropy", 3, "sqrt", 200), "ET": _tree("gini", 5, "sqrt", "random"),
        "DT": _tree("gini", 5, "sqrt", "random"), "ADA": _ada(0.001, 50),
        "ANN": _ann(800, 600, 0.5, 8, 0, "softsign")},
    ("tof", "full"): {
        "LGBM": _lgbm(0.075, -1, 200, 0.0001, 0.001, 0.4), "XGB": _xgb(0.025, 7, 400, 0.01, 1e-5, 0.4),
        "CAT": _cat(5, 0, 1, lr=0.1, n=400), "GB": _gb(0.1, "huber", "sqrt", crit="friedman_mse", depth=5),
        "RF": _rf("squared_error", None, 1.0, 400), "ET": _tree("absolute_error", 5, 1.0, "best"),
        "DT": _tree("absolute_error", 5, 1.0, "best"), "ADA": _ada(0.75, 200, "square"),
        "ANN": _ann(400, 650, 0, 24, 0, "relu", lr=0.00075)},
    ("tof", "selected"): {
        "LGBM": _lgbm(0.1, 7, 200, 0.001, 0.001, 0.4), "XGB": _xgb(0.025, 9, 400, 0.001, 0.001, 0.4),
        "CAT": _cat(5, 1e-5, 0.4, lr=0.075, n=400), "GB": _gb(0.1, "huber", "sqrt", crit="squared_error", depth=5),
        "RF": _rf("squared_error", None, 1.0, 400), "ET": _tree("absolute_error", 5, 1.0, "best"),
        "DT": _tree("absolute_error", 5, 1.0, "best"), "ADA": _ada(1, 100, "square"),
        "ANN": _ann(300, 550, 0, 24, 0.0001, "relu", lr=0.02)},
    ("tof", "pca2"): {
        "LGBM": _lgbm(0.01, 9, 400, 0, 0.001, 0.4), "XGB": _xgb(0.008, 5, 400, 0, 0.001, 0.45),
        "CAT": _cat(5, 0.01, 0.4), "GB": _gb(0.006, "huber", 1.0, depth=5, n=200),
        "RF": _rf("absolute_error", 5, "sqrt", 50), "ET": _tree("squared_error", 5, 1.0, "random"),
        "DT": _tree("squared_error", 5, 1.0, "random"), "ADA": _ada(0.8, 50, "linear"),
        "ANN": _ann(700, 750, 0, 32, 0.0001, "relu", lr=0.00075)},
    ("tof", "pca3"): {
        "LGBM": _lgbm(0.01, 9, 400, 0.001, 0.0001, 0.4), "XGB": _xgb(0.04, 7, 100, 0.01, 0.0001, 0.45),
        "CAT": _cat(5, 0.0001, 0.4), "GB": _gb(0.02, "absolute_error", "sqrt", crit="squared_error", depth=16, n=50),
        "RF": _rf("absolute_error", 11, "sqrt", 50), "ET": _tree("absolute_error", 5, "sqrt", "best"),
        "DT": _tree("absolute_error", 5, "sqrt", "best"), "ANN": _ann(600, 250, 0, 32, 0, "relu", lr=0.0005)},
    ("tof", "tsne2"): {
        "LGBM": _lgbm(0.01, 9, 400, 0, 0.001, 0.4), "XGB": _xgb(0.008, 5, 400, 0, 0.001, 0.45),
        "CAT": _cat(5, 0.01, 0.4), "GB": _gb(0.006, "huber", 1.0, depth=5, n=200),
        "RF": _rf("absolute_error", 5, "sqrt", 50), "ET": _tree("squared_error", 5, 1.0, "random"),
        "DT": _tree("squared_error", 5, 1.0, "random"), "ADA": _ada(0.8, 50, "linear"),
        "ANN": _ann(700, 750, 0, 32, 0.0001, "relu", lr=0.00075)},
    ("tof", "tsne3"): {
        "LGBM": _lgbm(0.01, 9, 400, 0.001, 0.0001, 0.4), "XGB": _xgb(0.04, 7, 100, 0.01, 0.0001, 0.45),
        "CAT": _cat(5, 0.0001, 0.4), "GB": _gb(0.02, "absolute_error", "sqrt", crit="squared_error", depth=16, n=50),
        "RF": _rf("absolute_error", 11, "sqrt", 50), "ET": _tree("absolute_error", 5, "sqrt", "best"),
        "DT": _tree("absolute_error", 5, "sqrt", "best"), "ANN": _ann(600, 250, 0, 32, 0, "relu", lr=0.0005)},
}

# ---------------------------------------------------------------- interpretation
# Members are weighted by their cross-validated selection score (R2 clipped at 0, or AUC) ** power.
INTERPRET = {"weight_power": 1, "pdp_grid": 20, "h_grid": 10, "h_sample": 300, "permutation_repeats": 5}

# ---------------------------------------------------------------- association rules (mining.py)
APRIORI = {
    "min_support": 0.03, "min_confidence": 0.2, "max_len": 2,
    "thresholds": {"MFE": [90, 95], "OVP": [0.4, 0.5, 0.6], "PCD": [5, 10, 15, 20], "logTOF": [1, 2, 3, 4]},
    "better": {"MFE": "high", "OVP": "low", "PCD": "high", "logTOF": "high"},
    # right-closed bins (a, b]; values outside the first/last edge fall in the open-ended bins
    "bins": {
        "MT": [0.5, 2, 5, 10], "NC": [4, 8], "MNN": [2, 3, 4, 6], "PYRID": [25, 50, 75], "PYRRO": [25, 50, 75],
        "GRAPHN": [25, 50, 75], "OXIDN": [25, 50, 75], "RAMAN": [0.8, 1, 1.2], "BET": [500, 1000],
        "PTEMP": [700, 800, 900, 1000], "PTIME": [1, 2, 4], "RR": [4, 8], "CL": [0.5, 1], "AREA": [1], "EPH": [7, 8],
    },
    "categorical": ["metal", "ZIF", "TEMPLATE", "GRAPHENE", "POLY", "CTUBE", "CBLACK", "BIO", "ACID",
                    "FLOWCELL", "EC", "NMT", "CPGC"],
}

# ---------------------------------------------------------------- candidate screening (screen.py)
# Candidate = element x precursor x grid of composition/synthesis values, other features constant.
# GRAPHN = max(graphitic_total - PYRID - PYRRO, 0).
# models: the study screened with XGBoost for OVP and CatBoost for log10 TOF on the 32 features,
# with the hyper-parameters in PAPER_PARAMS[(task, "full")].
SCREEN = {
    "models": {"ovp": ("ovp", "full", "XGB"), "tof": ("tof", "full", "CAT")},
    "elements": ["Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Y", "Zr", "Nb", "Mo", "Tc",
                 "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
                 "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
                 "Pb", "Bi"],
    "precursors": ["ZIF", "TEMPLATE", "GRAPHENE", "POLY", "CTUBE", "CBLACK", "BIO"],
    "grid": {"MT": _r(0.1, 4.6, 0.5), "NC": _r(1, 7.5, 0.5), "MNN": [3, 4, 5], "PYRID": list(range(0, 80, 10)),
             "PYRRO": list(range(0, 25, 5)), "PTEMP": [800, 900, 1000]},
    "graphitic_total": 95,
    "constant": {"OXIDN": 5, "RAMAN": 1.2, "BET": 800, "ACID": 0, "PTIME": 2, "RR": 5, "FLOWCELL": 0, "EC": 0.1,
              "CL": 1, "NMT": 177.8, "CPGC": 1, "AREA": 1, "EPH": 6.8},
    "report": ["metal", "precursor", "MT", "NC", "MNN", "PYRID", "PYRRO", "GRAPHN", "PTEMP"],
    "imputer": "iterative",  # imputer of the screening models when screen() fits them
}
SCREEN_QUICK = {**SCREEN, "imputer": "median",
                "elements": ["Fe", "Co", "Ni", "Cu", "Zn", "Mn", "Ru", "Pb", "Bi", "Ag"],
                "grid": {"MT": [0.5, 1.5, 3.0], "NC": [2, 4, 6], "MNN": [4], "PYRID": [20, 40, 60],
                         "PYRRO": [10, 20], "PTEMP": [800, 900, 1000]}}
