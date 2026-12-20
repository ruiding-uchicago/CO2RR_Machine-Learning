# Interpretation and data mining

Model-based views (`co2rr_ml.interpret`) take a trained `Result` and average over its members. Each member is
weighted by its CV selection score: `Result.weights(power)` = (R² clipped at 0, or AUC) ** `power`, normalised
(`config.INTERPRET["weight_power"]` = 1). Members are equally weighted if no score is positive. All functions use
the rows the Result was fitted on (`Result.X_train`) and pass them through each member's fitted preprocessing. With
`pca*` / `tsne*` inputs, features are named `pc1…` / `tsne1…`.

## Feature importance

`interpret.importance(res, power=None)` (CLI `importance --model`) returns one column per member, each normalised to
sum 1, plus `weighted` (score-weighted mean) and `weighted_rank` (score-weighted mean rank, 1 = most important),
sorted by `weighted`.
- Tree models use `feature_importances_`, averaged over outputs for `fe_curve`.
- The ANN uses permutation importance (`config.INTERPRET["permutation_repeats"]` = 5, negative values set to 0).

Use the ranking to define or revise core feature sets (`config.SELECTED`) for new data.

## SHAP

`interpret.shap_values(res, alg=None, max_rows=None)` returns a `shap.Explanation` for one member (default: best by
CV) on the preprocessed rows. Tree members use `TreeExplainer`; the ANN, `fe_curve` members and models outside
`TreeExplainer` use the model-agnostic `shap.Explainer`. Classification values are per class. Plot with `shap.plots.beeswarm(ex)`,
or with `ex[..., k]` for class k. Needs the `[mining]` extra.

## Partial dependence and Friedman H

- `interpret.pdp2d(res, f1, f2, grid=20, target_class=None)` → `(grid1, grid2, Z)`. Z is the score-weighted mean
  prediction with `f1` and `f2` set to the grid values (percentiles of the rows) and all other features at
  their observed values.
  - Binary tasks: probability of class 1.
  - 3-class tasks: expected class index, or the probability of `target_class`.
  - `fe_curve`: mean over the five outputs.
  Plot with `plt.contourf(grid2, grid1, Z)`.
- `interpret.h_statistic(res, features=None, grid=10, sample=300, target_class=None)` (CLI `interactions`) returns
  the symmetric matrix of pairwise Friedman H, score-weighted over members. With centred partial dependences on the
  percentile grid, H²_jk = Σ(PD_jk − PD_j − PD_k)² / Σ PD_jk². H = 0 means additive and 1 means pure interaction.
  The cost is about pairs × grid² × sample predictions per member; 5–10 `features` and a smaller `sample` give a
  matrix in seconds to minutes.

## Tree split pairs (EIX / TBRFA-style)

`interpret.tree_interactions(res, alg)` (CLI `tree-pairs --model --alg`) counts how often a split on feature A is
directly followed by a split on a different feature B, across all trees of RF, ET, DT, GB, ADA, XGB or LGBM members.
It returns `pairs` (parent, child, occurrences) and per-feature totals (parent + child). Frequent pairs flag feature
combinations the ensemble uses jointly. Read them together with H, which measures the strength of the interaction.

## Association rules

`mining.association_rules(target, threshold)` (CLI `rules --target --threshold`) runs Apriori (mlxtend) on one
transaction per record that reports the target.
- Items: the categorical columns as `col=value` (`config.APRIORI["categorical"]`: metal, precursor flags, ACID,
  FLOWCELL, EC, NMT, CPGC), plus numeric columns binned into right-closed intervals `col=(a,b]`
  (`APRIORI["bins"]`). A missing value contributes no item, and MT is skipped for metal-free records.
- Class item: `qualified` if target ≥ threshold (MFE, PCD, logTOF) or ≤ threshold (OVP), else `disqualified`.
- Rules: min support 0.03, min confidence 0.2, at most one antecedent item (`max_len` 2). Only rules whose consequent
  is the class item are kept, sorted by lift.
- Suggested thresholds (`APRIORI["thresholds"]`): MFE 90 / 95 %, OVP 0.4 / 0.5 / 0.6 V, PCD 5 / 10 / 15 / 20 mA cm⁻²,
  logTOF 1–4.
- Lift > 1 means the item raises the share of qualified records above the base rate.
- Raise `max_len` for item pairs.

## Correlations and embeddings

- `mining.correlations(method)` (CLI `correlations --method pearson|spearman|kendall`) gives the 32 × 32 feature
  correlation matrix on reported values (pairwise complete).
- `mining.embed(task, "pca"|"tsne", dims)` gives 2-D/3-D coordinates of the median-imputed, standardized features
  with the task label (mean FE for `fe_curve`), for plots of class separation. Models with reduced inputs use the
  pipeline steps in `modelling.md`.

## Takeaways used downstream

Design rules found in the study from importance, SHAP / PDP, Friedman H, EIX / TBRFA split pairs and Apriori rules
over the nine algorithms.

**Most important features per target**
- MFE: the metal descriptors IP, ENEG and NDE rank highest; ZIF, CTUBE, MT, MNN, PYRID and PYRRO follow.
- OVP: the metal type dominates both importance and interaction strength; MT and NC come next.
- PCD: as for MFE, with test conditions such as catalyst loading (CL) gaining weight.
- TOF: MT and CL rank highest (both enter the TOF definition), followed by the metal type.

**Feature settings that favour each target (SHAP / PDP)**
- MFE: NDE 6–10, with Ni (8) > Co (7) > Fe (6); metal-free (NDE = 0) lowers MFE. ZIF/MOF-derived and carbon
  nanofiber/nanotube precursors both help, most when combined. MT < 4 wt.%. MNN ≈ 4 (3–5 positive). PYRID > 60 %,
  with PYRRO ≈ 15 % also positive for MFE ≥ 90 %.
- OVP: NDE = 6 (Fe) lowers OVP. MT < 2 wt.%, MNN ≈ 4, NC ≈ 6 wt.%. Split pairs and Apriori rules also favour Fe.
- PCD: Ni over Fe; precursor, morphology and metal / N preferences as for MFE.
- TOF: very low MT (single-atom sites) and NDE = 8 (Ni).

**Apriori rules for MFE ≥ 90 %** (top three): `4 ≤ MNN < 6`; `metal = Ni`; `2 ≤ MT < 5 wt.%`.

**Strong interaction pairs (Friedman H, MFE models)**: the three metal descriptors among themselves (ENEG–IP
strongest); ZIF–CTUBE; MT–NC–MNN; PYRID–PYRRO; PTEMP–RAMAN. For OVP, MT–NC–MNN.

**General design rules**
1. Fe-N-C and Ni-N-C are the most promising: Ni-N-C for CO selectivity, Fe-N-C for low overpotential.
2. Atomically dispersed metal sites benefit all metrics (lower OVP; higher MFE, PCD and TOF).
3. Pyridinic / pyrrolic N at about 60 % / 15 % favour selectivity and low overpotential.
4. ZIF/MOF-derived and nanotube precursors are preferred.
5. Metal content below about 2 wt.% with N content about 6 wt.%.
6. BET surface area above 1000 m² g⁻¹.
7. Pyrolysis at 900–1000 °C (association rules).
