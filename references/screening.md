# Virtual screening of M-N-C candidates

`screen.screen(ovp_res=None, tof_res=None, n=20, profile="quick", elements=None, ovp_alg=None, tof_alg=None,
imputer=None, df=None, data=None)` (CLI `screen --n --profile --elements --imputer --data [--ovp ovp.pkl --tof tof.pkl]`).

- Default models: the study's screening models (`config.SCREEN["models"]`), XGBoost for OVP and CatBoost for log10
  TOF on the 32 features, fitted with their hyper-parameters in `config.PAPER_PARAMS` (`screen.screening_models`).
  They use the library's imputer (`quick`: median, `full`: the study's iterative CatBoost imputation) unless
  `imputer` is given.
- With your own Results of tasks `ovp` and `tof`, each candidate is scored by one member of each (default: best by
  CV; `ovp_alg` / `tof_alg` choose another).

## Candidate library (`config.SCREEN`)

A candidate is one metal × one carbon precursor × one point of the composition / synthesis grid. All other features
are held at the constant values below.

| part | values (`full`) |
|---|---|
| metal (50) | Sc–Ga, Y–Sn, La–Lu, Hf–Bi |
| precursor (7) | one of ZIF, TEMPLATE, GRAPHENE, POLY, CTUBE, CBLACK, BIO set to 1, the rest 0 |
| MT | 0.1–4.6 wt.% in steps of 0.5 (10 values) |
| NC | 1–7.5 wt.% in steps of 0.5 (14) |
| MNN | 3, 4, 5 |
| PYRID | 0–70 % in steps of 10 (8) |
| PYRRO | 0–20 % in steps of 5 (5) |
| GRAPHN | max(95 − PYRID − PYRRO, 0) |
| PTEMP | 800, 900, 1000 °C |
| constant | OXIDN 5, RAMAN 1.2, BET 800, ACID 0, PTIME 2, RR 5, FLOWCELL 0, EC 0.1, CL 1, NMT 177.8, CPGC 1, AREA 1, EPH 6.8 |

That is 50 × 7 × 50 400 = 17.64 million candidates, processed in one batch per metal and precursor. The `quick`
library (`config.SCREEN_QUICK`) has 10 metals and 162 grid points (11 340 candidates, seconds). `--elements Fe Co Ni`
restricts either library. Candidates pass through the fitted pipelines (imputation, reduction).

## Element descriptors (`features.element_table`)

The five metal descriptors are MASS, ATN, IP (first ionization energy, eV), ENEG (Pauling) and NDE (electrons in the
outermost occupied d subshell, e.g. Sn = 10, La = 1).
- Metals present in the database take their database values.
- Other metals take `features.REFERENCE_ELEMENTS`: IUPAC standard atomic weights, NIST first ionization energies and
  Pauling electronegativities, with the same NDE convention.

## Indicators

The OVP model predicts OVP (V). The TOF model predicts log10 TOF, which is converted back to TOF in h⁻¹ before
ranking. Three hybrid indicators of the study are minimised:

| indicator | formula | emphasis |
|---|---|---|
| alpha | OVP² / TOF | low overpotential |
| beta | OVP / TOF | balanced |
| gamma | OVP / TOF² | high turnover |

The output is one table: the top-n candidates for each ranking (`rank_by` = alpha, beta, gamma, ovp for the lowest
OVP, tof for the highest TOF) with `rank`, metal, precursor, the grid features, OVP, TOF, the three indicators, the
members used and `n_candidates` (the number of screened candidates).

## Screening results of the study

The study screened about 10 million combinations with the two models above and listed the top 20 per indicator
(Supplementary Tables S52–S54).
- Metals: Pb, Ru, Bi and Ag have the most potential; Pb and Ru make up 85 % of the optimal set, and neither is in the
  database. Ru leads alpha (low overpotential); Pb leads beta and gamma, followed by Ru, Bi and Ag (beta) and Bi
  (gamma).
- Precursors: ZIF/MOF-derived and hard / soft templated carbons dominate the top lists, followed by graphene / 2D
  supports and biomass-derived carbons.
- Composition and synthesis of the top candidates: metal content at the lowest grid value (0.1 wt.%), N content
  6–7.5 wt.%, M-N coordination 3–4, pyridinic N 20–30 % with pyrrolic N 0–10 %, pyrolysis at 1000 °C (some 900 °C).

## Adapting

- Add metals: extend `SCREEN["elements"]` and, if absent, `REFERENCE_ELEMENTS` (same units and NDE convention).
- Change the grid or the constant conditions (e.g. flow cell: `FLOWCELL 1`, `EC 1`, `EPH 14`) in `config.SCREEN`.
- Other objectives: score `screen.candidates(profile)` batches with any Result (`res.predict(batch)`), e.g. the
  `mfe90` classifier's probability through `res.models[alg].predict_proba(batch[res.columns])`.
