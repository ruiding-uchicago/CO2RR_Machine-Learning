"""Load the M-N-C CO2RR database and build task tables.

data/co2rr_mnc_database.csv   669 literature records (203 articles), 79 columns: metadata, 32 model features,
reference-only descriptors and the CO2-to-CO metrics. Column meanings and units: references/data.md.
Any table with the same column headers can be passed as `path` (or as a loaded `df`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .features import FEATURES, columns

_PKG = Path(__file__).resolve().parent
DATA_DIR = _PKG / "data" if (_PKG / "data").is_dir() else _PKG.parent / "data"  # installed | source tree
DATABASE = DATA_DIR / "co2rr_mnc_database.csv"

POTENTIALS = ["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0", "1.1", "1.2"]  # -E vs RHE (V)

# CSV header -> canonical column name used by the code.
RENAME = {
    "Title": "title", "DOI": "doi", "Sample Name": "sample",
    "Main Transition Metal Type": "metal", "Relative Atomic Mass": "MASS", "Atomic Number": "ATN",
    "Ionization Potential (eV)": "IP", "Electronegativity": "ENEG", "Electron Affinity (kJ/mol)": "EA",
    "Number of d Electrons": "NDE", "Covalent Radius (pm)": "CRAD", "Second Transition Metal Type": "metal2",
    "Carbon Material Type": "carbon_type",
    "ZIF or MOF Derived": "ZIF", "Hard or Soft Templated": "TEMPLATE",
    "Graphene/Carbon Nanosheets or other 2D Structures": "GRAPHENE", "Polymer Derived": "POLY",
    "Carbon Nanofiber/Nanotubes": "CTUBE", "Carbon Black Derived": "CBLACK",
    "Biomass or other Organic Derived": "BIO",
    "Main Transition Metal Content (wt.%)": "MT", "Second Transition Metal Content (wt.%)": "MT2",
    "Nitrogen Content (wt.%)": "NC", "Metal-N Coordination Number (XAS)": "MNN", "O Content (wt.%)": "OC",
    "C Content (wt.%)": "CC", "Pyridinic N Ratio (%)": "PYRID", "Pyrrolic N Ratio (%)": "PYRRO",
    "Graphitic N Ratio (%)": "GRAPHN", "Oxidized N Ratio (%)": "OXIDN", "Raman ID/IG Ratio": "RAMAN",
    "BET Surface Area (m2/g)": "BET", "Acid Wash": "ACID", "Pyrolysis Temperature (C)": "PTEMP",
    "Pyrolysis Time (h)": "PTIME", "Heating Rate (C/min)": "RR",
    "Product": "product", "Electrolyte": "electrolyte", "Flow Cell/H-type Cell": "FLOWCELL",
    "Electrolyte Concentration (M)": "EC", "Catalyst Loading (mg/cm2)": "CL", "Nafion Membrane": "membrane",
    "Nafion Membrane Thickness (um)": "NMT", "Electrode Substrate Type": "substrate",
    "Carbon Paper/Glassy Carbon": "CPGC", "Electrode Area (cm2)": "AREA", "LSV Scan Rate (mV/s)": "LSV",
    "Electrolyte pH": "EPH",
    **{f"CO FE at -{v} V vs RHE (%)": "FE_" + v.replace(".", "") for v in POTENTIALS},
    **{f"CO Partial Current Density at -{v} V vs RHE (mA/cm2)": "PCD_" + v.replace(".", "") for v in POTENTIALS},
    "Potential of Maximum CO FE (V vs RHE)": "E_MFE", "Signed Overpotential E - E0 (V)": "OVP_SIGNED",
    "Overpotential (V)": "OVP", "Maximum CO FE (%)": "MFE",
    "CO Partial Current Density at Maximum FE (mA/cm2)": "PCD_MFE",
    "Long-term Durability Test Time (h)": "DUR_TIME", "Long-term Durability FE Decrease Rate (%/h)": "DUR_RATE",
    "Reported TOF (h-1)": "TOF_REPORTED", "Tafel Slope (mV/dec)": "TAFEL",
}


def load(path=None) -> pd.DataFrame:
    """Database with canonical column names, a row `id` and the derived targets PCD, TOF (h-1) and logTOF.

    path: CSV with the same headers as data/co2rr_mnc_database.csv (default: that file).
    TOF at the MFE potential = PCD * MASS * 3600 * 100 / (2 * F * MT * CL), with PCD in mA cm-2,
    MT in wt.% and CL in mg cm-2. It is defined for metal-containing records with a reported loading.
    """
    df = pd.read_csv(path or DATABASE, keep_default_na=False, na_values=[""]).rename(columns=RENAME)
    df.insert(0, "id", np.arange(len(df)))
    df["PCD"] = df["PCD_MFE"]
    ok = (df["metal"] != "none") & (df["MT"] > 0) & (df["CL"] > 0)
    tof = df["PCD"] * df["MASS"] * 3600 * 100 / (2 * config.FARADAY * df["MT"] * df["CL"])
    df["TOF"] = tof.where(ok)
    df["logTOF"] = np.log10(df["TOF"])
    return df


def _frame(df=None, path=None) -> pd.DataFrame:
    return load(path) if df is None else df


def labels(y: pd.Series, task: str) -> pd.Series:
    """Class labels for a classification task (0 = lowest band)."""
    t = config.TASKS[task]
    return pd.Series(np.digitize(y.to_numpy(float), t["edges"], right=t["right"]), index=y.index, name=task)


def task_table(task: str, feature_set: str = "full", df: pd.DataFrame | None = None, path=None):
    """(X, y) for one task. X keeps missing values; imputation is a step of the model pipeline.

    Row index = record `id`. Classification targets are returned as class labels.
    """
    t = config.TASKS[task]
    df = _frame(df, path)
    target = t["target"]
    rows = df[target].notna().all(axis=1) if isinstance(target, list) else df[target].notna()
    d = df[rows].set_index("id")
    X = d[columns(task, feature_set)]
    y = d[target]
    if t["kind"] != "regression":
        y = labels(y, task)
    return X, y


def column_values(column: str, ids, df: pd.DataFrame | None = None, path=None) -> pd.Series:
    """Values of a database column for the record ids `ids` (index = id)."""
    df = _frame(df, path)
    if column not in df.columns:
        raise ValueError(f"unknown column {column!r}; choose one of the database columns")
    return df.set_index("id")[column].reindex(list(ids))


def summary(df: pd.DataFrame | None = None, path=None) -> dict:
    """Records, articles, metals, missing feature values and rows / classes per task."""
    df = _frame(df, path)
    out = {"records": len(df), "articles": int(df["doi"].nunique()), "columns": len(RENAME),
           "metals": df["metal"].value_counts().to_dict(),
           "missing_pct": (df[FEATURES].isna().mean() * 100).round(2)[lambda s: s > 0].to_dict(), "tasks": {}}
    for task, t in config.TASKS.items():
        _, y = task_table(task, df=df)
        info = {"rows": len(y), "articles": int(column_values("doi", y.index, df).nunique()), "kind": t["kind"]}
        if t["kind"] != "regression":
            info["classes"] = y.value_counts().sort_index().to_dict()
        out["tasks"][task] = info
    return out
