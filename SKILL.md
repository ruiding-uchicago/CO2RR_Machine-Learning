---
name: co2rr-ml
description: Data-driven design-rule mining for metal-nitrogen-carbon (M-N-C) catalysts in electrochemical CO2-to-CO reduction, built on a 669-record literature database. It covers classification and regression of Faradaic efficiency, overpotential, CO partial current density and turnover frequency with nine algorithms and the hyper-parameters selected in the study, score-weighted interpretation (importance, SHAP, PDP, Friedman H, tree split pairs), association rules, the design rules found in the study, and virtual screening of new M-N-C candidates. Use it to query the database, train or interrogate models, mine design rules, rank candidate catalysts, or adapt the workflow to new CO2RR data.
license: MIT
---

# M-N-C CO2RR: agent-ready design-rule mining

This repository is self-contained and is the preferred starting point: the data table and the code for every stage are here.

Read this file first. Open a `references/` page only when the task needs it.

## What is here

- `data/co2rr_mnc_database.csv` (~0.35 MB): 669 M-N-C catalyst records from 203 articles, 79 columns. Each record has 32 model features (metal descriptors, carbon precursor, composition, N species, structure, pyrolysis, test conditions), further reported descriptors kept for reference, and its CO2-to-CO metrics: maximum FE, overpotential, CO partial current density, and FE and partial current density at −0.2 … −1.2 V vs RHE.
- `co2rr_ml/`: the method as a small package. Every setting (tasks and class edges, feature sets, profiles, imputation, the search grids and selected hyper-parameters of the study, interpretation, rules, screening) is in `co2rr_ml/config.py`.

## Setup

```bash
pip install -e .            # core: pandas, scikit-learn, xgboost, lightgbm, catboost
pip install -e '.[ann]'     # + PyTorch MLP (algorithm ANN)
pip install -e '.[mining]'  # + SHAP, Apriori (mlxtend)
```

## Fast paths (CLI prints JSON/CSV)

```bash
python -m co2rr_ml info                                         # records, missing values, rows/classes per task
python -m co2rr_ml params --task ovp --features full            # hyper-parameters selected in the study
python -m co2rr_ml train --task ovp --out ovp.pkl               # CV grid search over 9 algorithms
python -m co2rr_ml train --task tof --algs XGB CAT RF --out tof.pkl
python -m co2rr_ml train --task mfe90 --features selected       # also: pca2 pca3 tsne2 tsne3
python -m co2rr_ml train --task tof --profile paper --imputer median --out tof_paper.pkl
python -m co2rr_ml importance --model ovp.pkl                   # CV-score-weighted importance
python -m co2rr_ml interactions --model ovp.pkl --features ENEG NDE MT PTEMP CL
python -m co2rr_ml tree-pairs --model ovp.pkl --alg XGB         # parent -> child split pairs
python -m co2rr_ml rules --target OVP --threshold 0.5           # Apriori rules for qualified records
python -m co2rr_ml correlations --method spearman
python -m co2rr_ml screen --n 10                                # rank virtual candidates with the study's screening models
python -m co2rr_ml screen --ovp ovp.pkl --tof tof.pkl --n 10    # rank them with your own Results
python -m co2rr_ml info --data data/co2rr_mnc_database.csv      # --data: any CSV with the same columns
```

Tasks: `mfe90 mfe95 ovp_cls ovp pcd_cls pcd tof_cls tof fe_curve`.

Profiles: `quick` (default) runs small grids with median imputation; `full` searches the study's grids (`config.GRIDS`, large, so pass `--algs`) with iterative CatBoost imputation; `paper` fits each algorithm with the hyper-parameters selected in the study (`config.PAPER_PARAMS`), with the study's iterative imputation unless `--imputer median` is given.

`train --groups COLUMN` keeps records that share a value of a database column (e.g. `doi`) together.

## Python entry points

```python
from co2rr_ml import data, train, interpret, mining, screen
df = data.load()                                     # database + id, PCD, TOF (h-1), logTOF; data.load("my.csv")
X, y = data.task_table("ovp_cls", "selected", df)    # X keeps NaN; y = class labels
res = train.fit_task("ovp", "full", ["RF", "XGB", "ANN"], profile="quick", df=df)
paper = train.fit_task("tof", "full", profile="paper", imputer="median")   # hyper-parameters of the study
res.report(); res.predict(df.head(3))                # CV mean/SD per member; prediction of the best-by-CV member
interpret.importance(res); interpret.pdp2d(res, "MT", "PTEMP"); interpret.shap_values(res)
mining.association_rules("MFE", 90); mining.embed("mfe90", "tsne", 2)
ovp_res = train.fit_task("ovp", "full", ["XGB"], profile="paper", imputer="median")
tof_res = train.fit_task("tof", "full", ["CAT"], profile="paper", imputer="median")
screen.screen(ovp_res, tof_res, n=20)                # one table: top candidates by alpha/beta/gamma, OVP, TOF
```

## Invariants

- One record is one catalyst reported in one article (`doi`).
- Product is CO. Potentials are vs RHE. OVP (V) is lower-is-better; FE (%), PCD (mA cm⁻²) and TOF are higher-is-better.
- TOF (h⁻¹) is derived at the MFE potential: PCD·MASS·3600·100 / (2F·MT·CL). TOF tasks use log10 TOF and only records with a metal and a reported loading.
- Metal-free records have `metal = none` and all five metal descriptors set to 0.
- Models use the 32 features in `features.FEATURES`; the other columns are kept for reference.
- The table keeps missing values as NaN. Imputation and PCA/t-SNE are steps of the model pipeline.

## Where to look

| task | read |
|---|---|
| column meanings, units, codings, task definitions and class edges, TOF, core feature sets, own data | `references/data.md` |
| pipelines, CV grid search, algorithms, profiles, search grids and hyper-parameters of the study, ANN | `references/modelling.md` |
| weighted importance, SHAP, PDP, Friedman H, tree split pairs, Apriori rules, correlations, embeddings, design rules found in the study | `references/interpretation.md` |
| virtual candidate grid, element descriptors for new metals, alpha/beta/gamma indicators, screening results of the study | `references/screening.md` |
