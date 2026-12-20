# Data: `data/co2rr_mnc_database.csv`

669 rows × 79 columns, UTF-8, one row per catalyst as reported in one article (203 articles). Empty cells are
unreported values. Read it with `co2rr_ml.data.load()`, which renames the CSV headers to the canonical names below
(`data.RENAME`) and adds `id` and the derived columns `PCD`, `TOF` and `logTOF`. The 32 model features are
`co2rr_ml.features.FEATURES`; the other columns are kept for reference and are not model features.

To use your own records, give a CSV with the same headers to `data.load(path)`, to the `df=` / `data=` arguments of
the Python functions, or to `--data PATH` on the CLI.

## Identifiers and metadata (kept for reference; not model features)

| CSV column | canonical | meaning | values | missing |
|---|---|---|---|---|
| – | `id` | row position 0–668, added by `load()`; index of task tables and of `Result.X_train` | | 0 |
| Title | `title` | article title | text | 0 |
| DOI | `doi` | source article | 203 distinct | 0 |
| Sample Name | `sample` | catalyst name used in the article | text | 0 |
| Main Transition Metal Type | `metal` | main metal: Ni 222, Fe 168, none 158 (metal-free N-doped carbon), Co 43, Cu 28, Zn 21, Mn 9, Sn 6, Cd 3, Bi/Cr/Ag 2, Sb/Y/Sc/Pd/Se 1. The five metal descriptors encode it | 17 distinct | 0 |
| Second Transition Metal Type | `metal2` | second metal: none 658, Fe 4, Zn 4, Cu/Co/Ni 1 | 6 distinct | 0 |
| Carbon Material Type | `carbon_type` | carbon source as described in the article | 75 distinct | 0 |

## The 32 model features (`features.FEATURES`)

| CSV column | canonical | meaning | unit / coding | range | missing |
|---|---|---|---|---|---|
| Relative Atomic Mass | `MASS` | relative atomic mass of the metal | – | 0–208.98 | 0 |
| Atomic Number | `ATN` | atomic number | – | 0–83 | 0 |
| Ionization Potential (eV) | `IP` | first ionization potential | eV | 0–9.5 | 0 |
| Electronegativity | `ENEG` | Pauling electronegativity | – | 0–2.55 | 0 |
| Number of d Electrons | `NDE` | electrons in the outermost occupied d subshell | – | 0–10 | 0 |
| ZIF or MOF Derived | `ZIF` | ZIF / MOF derived | 0/1 | | 0 |
| Hard or Soft Templated | `TEMPLATE` | hard or soft templated | 0/1 | | 0 |
| Graphene/Carbon Nanosheets or other 2D Structures | `GRAPHENE` | graphene, carbon nanosheets or other 2D support | 0/1 | | 0 |
| Polymer Derived | `POLY` | polymer derived | 0/1 | | 0 |
| Carbon Nanofiber/Nanotubes | `CTUBE` | carbon nanofibers / nanotubes | 0/1 | | 0 |
| Carbon Black Derived | `CBLACK` | carbon black derived | 0/1 | | 0 |
| Biomass or other Organic Derived | `BIO` | biomass or other organic derived | 0/1 | | 0 |
| Main Transition Metal Content (wt.%) | `MT` | metal content | wt.% | 0–52.48 | 0 |
| Nitrogen Content (wt.%) | `NC` | nitrogen content | wt.% | 0.25–38.23 | 120 |
| Metal-N Coordination Number (XAS) | `MNN` | metal-N coordination number (XAS) | – | 0–12 | 0 |
| Pyridinic N Ratio (%) | `PYRID` | pyridinic N share of total N (XPS) | % | 0–88.5 | 38 |
| Pyrrolic N Ratio (%) | `PYRRO` | pyrrolic N share | % | 0–91.9 | 38 |
| Graphitic N Ratio (%) | `GRAPHN` | graphitic N share | % | 0–100 | 38 |
| Oxidized N Ratio (%) | `OXIDN` | oxidized N share | % | 0–66.7 | 38 |
| Raman ID/IG Ratio | `RAMAN` | Raman I_D/I_G ratio | – | 0.4–3.32 | 291 |
| BET Surface Area (m2/g) | `BET` | BET surface area | m² g⁻¹ | 15–2801 | 231 |
| Acid Wash | `ACID` | acid wash after pyrolysis | 0/1 | | 0 |
| Pyrolysis Temperature (C) | `PTEMP` | pyrolysis (heat-treatment) temperature | °C | 25–1200 | 0 |
| Pyrolysis Time (h) | `PTIME` | pyrolysis time | h | 0–24 | 26 |
| Heating Rate (C/min) | `RR` | heating rate | °C min⁻¹ | 0–60 | 211 |
| Flow Cell/H-type Cell | `FLOWCELL` | cell type | 1 = flow cell, 0 = H-type cell | | 0 |
| Electrolyte Concentration (M) | `EC` | electrolyte concentration | M | 0.1 / 0.2 / 0.5 / 1 | 0 |
| Catalyst Loading (mg/cm2) | `CL` | catalyst loading | mg cm⁻² | 0.029–5 | 57 |
| Nafion Membrane Thickness (um) | `NMT` | membrane thickness: Nafion 117 = 177.8, 115 = 127, 212 = 50, 112 = 50.8, 211 = 25 | µm | 25–177.8 | 187 |
| Carbon Paper/Glassy Carbon | `CPGC` | electrode substrate | 1 = carbon paper, 0 = glassy carbon or plate | | 0 |
| Electrode Area (cm2) | `AREA` | geometric electrode area | cm² | 0.031–12.5 | 87 |
| Electrolyte pH | `EPH` | electrolyte pH | – | 3.9–13.8 | 0 |

Metal-free records have `MASS = ATN = IP = ENEG = NDE = MT = 0`. Every record has at least one precursor flag;
42 records have two or three.

## Other reported descriptors (kept for reference; not model features)

| CSV column | canonical | meaning | unit | range | missing |
|---|---|---|---|---|---|
| Electron Affinity (kJ/mol) | `EA` | electron affinity of the metal | kJ mol⁻¹ | 0–195 | 24 |
| Covalent Radius (pm) | `CRAD` | covalent radius of the metal | pm | 0–195 | 2 |
| Second Transition Metal Content (wt.%) | `MT2` | second metal content | wt.% | 0–3.3 | 0 |
| O Content (wt.%) | `OC` | oxygen content | wt.% | 1.27–41.15 | 422 |
| C Content (wt.%) | `CC` | carbon content, text as reported | wt.% | | 364 |
| Product | `product` | reduction product (CO) | text | | 0 |
| Electrolyte | `electrolyte` | electrolyte salt: KHCO3 602, NaHCO3 45, phosphate buffer solution 8, KOH 8, kHCO3 2, Na2SO4, LiHCO3, CsHCO3 and NaClO4 1 each | text | | 0 |
| Nafion Membrane | `membrane` | membrane: nafion 117 311, not mentioned 169, nafion 115 149, nafion 212 15, glass frit 5, nafion 211 5, nafion 112 2 | text | | 13 |
| Electrode Substrate Type | `substrate` | carbon paper 503, glassy carbon 162, Pt plate 4 | text | | 0 |
| LSV Scan Rate (mV/s) | `LSV` | LSV scan rate | mV s⁻¹ | 1–50 | 392 |

## Targets and electrochemical metrics (CO2 → CO)

| CSV column | canonical | meaning | unit | missing |
|---|---|---|---|---|
| Potential of Maximum CO FE (V vs RHE) | `E_MFE` | potential of maximum CO Faradaic efficiency, −1.2 … −0.3 | V vs RHE | 0 |
| Overpotential (V) | `OVP` | target. Overpotential at `E_MFE` = −0.11 − `E_MFE` (E°(CO2/CO) = −0.11 V vs RHE) | V | 0 |
| Signed Overpotential E - E0 (V) | `OVP_SIGNED` | `E_MFE` + 0.11 = −`OVP`; kept for reference | V | 0 |
| Maximum CO FE (%) | `MFE` | target. Maximum CO Faradaic efficiency | % | 0 |
| CO Partial Current Density at Maximum FE (mA/cm2) | `PCD_MFE` | target (as `PCD`). CO partial current density at `E_MFE` | mA cm⁻² | 40 |
| CO FE at -0.2 … -1.2 V vs RHE (%) | `FE_02` … `FE_12` | CO Faradaic efficiency at −0.2, −0.3, …, −1.2 V vs RHE. `FE_05` … `FE_09` are the `fe_curve` targets; the others are kept for reference | % | see below |
| CO Partial Current Density at -0.2 … -1.2 V vs RHE (mA/cm2) | `PCD_02` … `PCD_12` | CO partial current density at the same potentials; kept for reference | mA cm⁻² | see below |
| Long-term Durability Test Time (h) | `DUR_TIME` | duration of the stability test; kept for reference | h | 611 |
| Long-term Durability FE Decrease Rate (%/h) | `DUR_RATE` | FE decay rate in the stability test; kept for reference | % h⁻¹ | 614 |
| Reported TOF (h-1) | `TOF_REPORTED` | TOF stated in the article; kept for reference | h⁻¹ | 533 |
| Tafel Slope (mV/dec) | `TAFEL` | Tafel slope, text as reported; kept for reference | mV dec⁻¹ | 346 |

Missing values per potential (−0.2 … −1.2 V):

| | −0.2 | −0.3 | −0.4 | −0.5 | −0.6 | −0.7 | −0.8 | −0.9 | −1.0 | −1.1 | −1.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `FE_*` | 647 | 530 | 286 | 132 | 27 | 28 | 73 | 195 | 325 | 517 | 593 |
| `PCD_*` | 629 | 542 | 303 | 165 | 73 | 72 | 126 | 242 | 383 | 545 | 609 |

Derived in `data.load()`:

- `PCD` = `PCD_MFE`.
- `TOF` (h⁻¹) = PCD · MASS · 3600 · 100 / (2 · F · MT · CL), with PCD in mA cm⁻², MT in wt.%, CL in mg cm⁻²,
  F = 96485 C mol⁻¹ (two electrons per CO). It is defined for records with a metal, MT > 0, a reported CL and a
  reported PCD (440 records); `logTOF` = log10 TOF.

## Tasks (`config.TASKS`)

A task uses every record whose target is present. Class labels are 0 = lowest band.

| task | target | kind | bands | rows (articles) | class counts |
|---|---|---|---|---|---|
| `mfe90` | MFE | binary | 1 if MFE ≥ 90 % | 669 (203) | 419 / 250 |
| `mfe95` | MFE | binary | 1 if MFE ≥ 95 % | 669 (203) | 527 / 142 |
| `ovp_cls` | OVP | 3-class | ≤ 0.5, (0.5, 0.8], > 0.8 V | 669 (203) | 310 / 328 / 31 |
| `ovp` | OVP | regression | | 669 (203) | |
| `pcd_cls` | PCD | 3-class | < 8, [8, 20), ≥ 20 mA cm⁻² | 629 (197) | 470 / 91 / 68 |
| `pcd` | PCD | regression | | 629 (197) | |
| `tof_cls` | logTOF | 3-class | < 2, [2, 4), ≥ 4 (TOF < 10², 10²–10⁴, ≥ 10⁴ h⁻¹) | 440 (148) | 93 / 329 / 18 |
| `tof` | logTOF | regression | | 440 (148) | |
| `fe_curve` | FE_05 … FE_09 | 5-output regression | records with all five values | 359 (125) | |

## Core feature sets (`config.SELECTED`, `--features selected`)

| set | used by | features |
|---|---|---|
| MFE (20) | `mfe90`, `mfe95`, `fe_curve` | IP ENEG NDE ZIF CTUBE CBLACK BIO MT NC MNN PYRID PYRRO RAMAN BET PTEMP PTIME RR EC CL EPH |
| OVP (22) | `ovp_cls`, `ovp` | IP ENEG NDE ZIF POLY CTUBE BIO MT NC MNN PYRID PYRRO RAMAN BET PTEMP PTIME RR EC CL NMT CPGC EPH |
| PCD (19) | `pcd_cls`, `pcd` | IP ENEG NDE ZIF CTUBE BIO MT NC MNN PYRID PYRRO RAMAN BET PTEMP RR FLOWCELL EC CL EPH |
| TOF (21) | `tof_cls`, `tof` | IP ENEG NDE GRAPHENE CTUBE BIO MT NC MNN PYRID PYRRO RAMAN BET PTEMP PTIME RR FLOWCELL EC CL CPGC EPH |

The study kept the features with relatively high importance (impurity-based and SHAP) in the full-feature models,
screened with domain knowledge (electrode area, for example, is left out). To define core sets for new data, rank
features with `interpret.importance` (see `interpretation.md`) and edit `config.SELECTED`.

## Adding records

Append rows with the same columns. Leave unreported values empty. Give metal-free rows
`Main Transition Metal Type = none` and zero descriptors. For a metal already in the table, reuse its descriptors;
for a new metal, take them from `features.REFERENCE_ELEMENTS`.
