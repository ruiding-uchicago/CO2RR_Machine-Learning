"""Screen virtual M-N-C catalysts with an OVP regressor and a log10-TOF regressor.

Each candidate is a metal (descriptors from features.element_table) x carbon precursor x grid of
composition / pyrolysis values, with the remaining features held constant (config.SCREEN). Both models are
fitted pipelines, so candidates pass through the same preprocessing as the training rows.
Default models: the study's screening models (config.SCREEN["models"], hyper-parameters in PAPER_PARAMS).

Hybrid indicators, all minimised, with TOF in h-1 (= 10 ** predicted log10 TOF):
    alpha = OVP**2 / TOF      beta = OVP / TOF      gamma = OVP / TOF**2
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config
from .features import ELEMENT_COLS, FEATURES, element_table

INDICATORS = {"alpha": lambda o, t: o ** 2 / t, "beta": lambda o, t: o / t, "gamma": lambda o, t: o / t ** 2}
RANKINGS = [*INDICATORS, "ovp", "tof"]  # "ovp": lowest OVP, "tof": highest TOF


def library(profile: str = "quick") -> dict:
    return config.SCREEN_QUICK if profile == "quick" else config.SCREEN


def candidates(profile: str = "quick", elements: list | None = None, df: pd.DataFrame | None = None):
    """Yield candidate batches (DataFrame with the 32 features plus `metal`, `precursor`)."""
    s = library(profile)
    el = element_table(df)
    keys = list(s["grid"])
    grid = pd.DataFrame(list(itertools.product(*s["grid"].values())), columns=keys)
    grid["GRAPHN"] = (s["graphitic_total"] - grid["PYRID"] - grid["PYRRO"]).clip(lower=0)
    for sym in elements or s["elements"]:
        for pre in s["precursors"]:
            b = grid.copy()
            for c, v in zip(ELEMENT_COLS, el.loc[sym]):
                b[c] = v
            for p in s["precursors"]:
                b[p] = int(p == pre)
            for c, v in s["constant"].items():
                b[c] = v
            b["metal"], b["precursor"] = sym, pre
            yield b[FEATURES + ["metal", "precursor"]]


def screening_models(profile: str = "quick", imputer: str | None = None, df: pd.DataFrame | None = None,
                     data=None):
    """(ovp_res, tof_res) fitted with the study's screening models and hyper-parameters."""
    from .train import fit_task
    imp = imputer or library(profile)["imputer"]
    out = []
    for key in ("ovp", "tof"):
        task, fs, alg = config.SCREEN["models"][key]
        out.append(fit_task(task, fs, [alg], profile="paper", df=df, data=data, imputer=imp))
    return tuple(out)


def screen(ovp_res=None, tof_res=None, n: int = 20, profile: str = "quick", elements: list | None = None,
           ovp_alg: str | None = None, tof_alg: str | None = None, imputer: str | None = None,
           df: pd.DataFrame | None = None, data=None) -> pd.DataFrame:
    """Top-n candidates per ranking (alpha, beta, gamma, lowest OVP, highest TOF) in one long table.

    ovp_res / tof_res: Results of the `ovp` and `tof` regression tasks (default: screening_models()).
    ovp_alg / tof_alg: member to use (default: best by CV). Columns: rank_by, rank, candidate settings,
    OVP, TOF, the three indicators, the members used and n_candidates.
    """
    from .data import load
    df = load(data) if df is None else df
    if ovp_res is None or tof_res is None:
        fit_ovp, fit_tof = screening_models(profile, imputer, df)
        ovp_res, tof_res = ovp_res or fit_ovp, tof_res or fit_tof
    if ovp_res.task != "ovp" or tof_res.task != "tof":
        raise ValueError("expects Results of the 'ovp' and 'tof' regression tasks")
    ovp_alg, tof_alg = ovp_alg or ovp_res.best, tof_alg or tof_res.best
    keep = library(profile)["report"]
    top = {k: None for k in RANKINGS}
    total = 0
    for b in candidates(profile, elements, df):
        total += len(b)
        d = b[keep].copy()
        d["OVP"] = ovp_res.predict(b, ovp_alg)
        d["TOF"] = 10 ** np.asarray(tof_res.predict(b, tof_alg), float)
        for k, f in INDICATORS.items():
            d[k] = f(d["OVP"], d["TOF"])
        for k in top:
            col, asc = (k, True) if k in INDICATORS else (k.upper(), k == "ovp")
            cur = pd.concat([top[k], d]) if top[k] is not None else d
            top[k] = cur.sort_values(col, ascending=asc).head(n)
    out = pd.concat([v.assign(rank_by=k, rank=np.arange(1, len(v) + 1)) for k, v in top.items()],
                    ignore_index=True)
    out["ovp_model"], out["tof_model"], out["n_candidates"] = ovp_alg, tof_alg, total
    return out[["rank_by", "rank"] + [c for c in out.columns if c not in ("rank_by", "rank")]]
