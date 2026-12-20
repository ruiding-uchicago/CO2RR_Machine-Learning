# Modelling: pipelines, algorithms, hyper-parameters

Entry point: `train.fit_task(task, feature_set, algorithms, profile, n_jobs, groups=None, df=None, data=None,
imputer=None)` → `Result` (CLI: `python -m co2rr_ml train --task --features --algs --profile --imputer --jobs
--groups --data --out`).

For each algorithm, `GridSearchCV` searches the profile's hyper-parameters over the pipeline below with 5-fold CV.
The configuration with the best mean CV score (R² for regression, ROC AUC for binary, one-vs-rest macro AUC for
3-class; `config.SCORERS`) is refitted and stored in the `Result` with its CV metrics (mean, SD, per fold), which
weight the members in `interpretation.md`.

## Profiles (`config.PROFILES`)

| profile | hyper-parameters | imputer | t-SNE |
|---|---|---|---|
| `quick` (default) | `config.QUICK_GRIDS`, 1–2 points per algorithm | median | Barnes-Hut, 1000 iterations |
| `full` | `config.GRIDS`, the search space of the study | iterative CatBoost | exact, 10 000 iterations |
| `paper` | `config.PAPER_PARAMS`, the hyper-parameters selected in the study | iterative CatBoost | exact, 10 000 iterations |

`--imputer median|iterative` replaces the profile's imputer. Full grids are large; pass `--algs`.

## Pipeline (`models.pipeline`)

```
impute  ->  [PCA | t-SNE]  ->  [scale_nn]  ->  model
```

- **impute**: `median`, or `iterative` = the study's `IterativeImputer` around a CatBoost regressor (800 trees,
  median start, ≤ 500 iterations, tol 1e-3) on the input features (`config.IMPUTER`).
- **pca2 / pca3**: PCA of the imputed 32 features to 2 or 3 components, as in the study
  (`config.REDUCE["standardize"] = True` puts a scaler in front).
- **tsne2 / tsne3**: t-SNE of the imputed features of the rows passed to `fit` (perplexity 30, learning rate 500,
  random init). Other rows, such as screening candidates, are placed on that map by distance-weighted 5-NN regression
  (`models.TSNEReducer`).
- **scale_nn**: standardization in front of the ANN.

## Algorithms (`config.ALGORITHMS`)

| key | estimator |
|---|---|
| LGBM | `LGBMRegressor/Classifier` |
| XGB | `XGBRegressor/Classifier` |
| CAT | `CatBoostRegressor/Classifier` |
| GB | `GradientBoosting*` (`loss="exponential"` for binary tasks) |
| RF | `RandomForest*` |
| ET | single `ExtraTree*` |
| DT | `DecisionTree*` |
| ADA | `AdaBoost*` |
| ANN | PyTorch MLP (`models.TorchMLPRegressor/Classifier`), extra `[ann]` |

Base estimator settings (logging, threads) are in `config.ESTIMATOR_BASE`. An algorithm whose package is missing is
skipped with a warning and listed under `skipped` in the report; so is an algorithm without an entry in the profile.
`fit_task` raises `RuntimeError` if no algorithm was fitted. `fe_curve` (5 outputs) fits one model per potential
with `MultiOutputRegressor` (grid keys `model__estimator__*`); the ANN predicts the five outputs together
(`config.NATIVE_MULTIOUTPUT`).

### ANN

Two hidden layers (`config.ANN["layers"]`) of `hidden` units with the chosen activation, dropout and L2 weight decay,
trained with mini-batches for `epochs` epochs. As in the study, binary tasks use RMSprop and the other tasks Adam;
regression uses early stopping (patience 20, monitored on a random 20 % of the rows given to `fit`, best weights
kept) and standardized targets.

## Hyper-parameters of the study

- `config.PAPER_PARAMS[(task, feature_set)][alg]` (CLI `params`): the settings selected in the study for the eight
  tasks × six feature sets × nine algorithms, from the model tables of the Supplementary Information (Tables S4–S51).
  `fe_curve` has no entry.
- `config.GRIDS[alg][family]`: the search space of the study. `config.grid_family(task, feature_set)` names the family
  (`mfe`, `cls`, `reg`, `tof`, `fe_curve`, `reduced_cls`, `reduced_reg`); a `"task/feature_set"` key replaces it for
  that combination.
- Screening models (`config.SCREEN["models"]`):

| target | model | hyper-parameters |
|---|---|---|
| OVP | XGBoost, 32 features | gbtree, learning_rate 0.05, n_estimators 100, max_depth 11, subsample 0.55, reg_alpha 0.01, reg_lambda 1e-5 |
| log10 TOF | CatBoost, 32 features | Plain, learning_rate 0.1, n_estimators 400, max_depth 5, subsample 1, reg_lambda 0 |

## Feature sets

`full` (32), `selected` (task core set, `config.SELECTED`), `pca2`, `pca3`, `tsne2`, `tsne3`. The reduced sets start
from all 32 features.

## Using a Result

```python
from co2rr_ml import data, train
res = train.fit_task("tof", "full", profile="quick")
X_new = data.load().head(3)
res.scores            # mean CV selection score per algorithm
res.best              # algorithm with the highest CV score
res.predict(X_new)    # best member; X_new needs res.columns, NaN allowed
res.predict(X_new, "XGB")
res.save("tof.pkl"); train.Result.load("tof.pkl")
```

TOF models predict log10 TOF (h⁻¹). Use `10 ** res.predict(X)` for TOF itself.
