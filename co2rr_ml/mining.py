"""Unsupervised views of the database: feature correlations, association rules, 2-D/3-D embeddings.

These use reported values only (no model): correlations use pairwise complete values, and a missing entry
adds no item to an association-rule transaction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import load, task_table
from .features import FEATURES


def correlations(method: str = "pearson", columns: list | None = None, df: pd.DataFrame | None = None,
                 data=None) -> pd.DataFrame:
    """Pairwise feature correlation (pearson | spearman | kendall) on reported values."""
    df = load(data) if df is None else df
    return df[columns or FEATURES].corr(method=method)


def transactions(df: pd.DataFrame | None = None, data=None) -> list[list[str]]:
    """One item list per record: categorical values as `col=value`, binned numerics as `col=(a,b]`."""
    df = load(data) if df is None else df
    a = config.APRIORI
    items = []
    for _, r in df.iterrows():
        row = []
        for c in a["categorical"]:
            if pd.notna(r[c]):
                v = r[c]
                row.append(f"{c}={int(v) if isinstance(v, float) and v.is_integer() else v}")
        for c, edges in a["bins"].items():
            v = r[c]
            if pd.isna(v) or (c == "MT" and r["metal"] == "none"):
                continue
            k = int(np.digitize(v, edges, right=True))
            lo = "-inf" if k == 0 else edges[k - 1]
            hi = "inf" if k == len(edges) else edges[k]
            row.append(f"{c}=({lo},{hi}]")
        items.append(row)
    return items


def association_rules(target: str = "MFE", threshold: float = 90, min_support: float | None = None,
                      min_confidence: float | None = None, max_len: int | None = None,
                      df: pd.DataFrame | None = None, data=None) -> pd.DataFrame:
    """Apriori rules `antecedent -> qualified/disqualified`, sorted by lift.

    qualified: target >= threshold (target <= threshold for OVP). Rows without the target are skipped.
    """
    from mlxtend.frequent_patterns import apriori, association_rules as rules_fn
    from mlxtend.preprocessing import TransactionEncoder
    a = config.APRIORI
    df = load(data) if df is None else df
    df = df[df[target].notna()]
    good = df[target] <= threshold if a["better"][target] == "low" else df[target] >= threshold
    tx = [row + ["qualified" if q else "disqualified"] for row, q in zip(transactions(df), good)]
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit(tx).transform(tx), columns=te.columns_)
    freq = apriori(onehot, min_support=min_support or a["min_support"], use_colnames=True,
                   max_len=max_len or a["max_len"])
    rules = rules_fn(freq, metric="confidence", min_threshold=min_confidence or a["min_confidence"])
    keep = rules["consequents"].apply(lambda s: s <= {"qualified", "disqualified"})
    rules = rules[keep].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda s: " & ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: next(iter(s)))
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    return rules[cols].sort_values("lift", ascending=False).reset_index(drop=True)


def embed(task: str = "mfe90", method: str = "pca", dims: int = 2, df: pd.DataFrame | None = None,
          data=None) -> pd.DataFrame:
    """2-D/3-D PCA or t-SNE of the standardised, median-imputed 32 features with the task label, for plots."""
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    X, y = task_table(task, df=df, path=data)
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    if method == "pca":
        E = PCA(n_components=dims).fit_transform(Z)
    else:
        s = config.TSNE["quick"]
        E = TSNE(n_components=dims, perplexity=s["perplexity"], learning_rate=s["learning_rate"],
                 init=s["init"], max_iter=s["max_iter"]).fit_transform(Z)
    out = pd.DataFrame(E, index=X.index, columns=[f"{method}{i + 1}" for i in range(dims)])
    out["label"] = y if isinstance(y, pd.Series) else y.mean(axis=1)
    return out
