"""The 32 input features, feature-set resolution and element descriptors for new metals.

Meanings and units: references/data.md.
"""
from __future__ import annotations

import pandas as pd

from . import config

FEATURES = [
    "MASS", "ATN", "IP", "ENEG", "NDE",                                   # metal descriptors (0 = metal-free)
    "ZIF", "TEMPLATE", "GRAPHENE", "POLY", "CTUBE", "CBLACK", "BIO",      # carbon precursor / morphology flags
    "MT", "NC", "MNN", "PYRID", "PYRRO", "GRAPHN", "OXIDN", "RAMAN", "BET",  # composition and structure
    "ACID", "PTEMP", "PTIME", "RR",                                       # post-treatment and pyrolysis
    "FLOWCELL", "EC", "CL", "NMT", "CPGC", "AREA", "EPH",                 # test conditions
]
ELEMENT_COLS = ["MASS", "ATN", "IP", "ENEG", "NDE"]

# Reference descriptors (IUPAC atomic weights, NIST first ionisation energies, Pauling electronegativities):
# atomic mass, Z, first ionisation energy (eV), Pauling electronegativity, electrons in the outermost occupied
# d subshell (e.g. Sn = 10, Pr = 10, La = 1). element_table() uses them for metals absent from the database.
REFERENCE_ELEMENTS = {
    "Sc": (44.956, 21, 6.561, 1.36, 1), "Ti": (47.867, 22, 6.828, 1.54, 2), "V": (50.942, 23, 6.746, 1.63, 3),
    "Cr": (51.996, 24, 6.767, 1.66, 5), "Mn": (54.938, 25, 7.434, 1.55, 5), "Fe": (55.845, 26, 7.902, 1.83, 6),
    "Co": (58.933, 27, 7.881, 1.88, 7), "Ni": (58.693, 28, 7.640, 1.91, 8), "Cu": (63.546, 29, 7.726, 1.90, 10),
    "Zn": (65.38, 30, 9.394, 1.65, 10), "Ga": (69.723, 31, 5.999, 1.81, 10), "Y": (88.906, 39, 6.217, 1.22, 1),
    "Zr": (91.224, 40, 6.634, 1.33, 2), "Nb": (92.906, 41, 6.759, 1.60, 4), "Mo": (95.95, 42, 7.092, 2.16, 5),
    "Tc": (98.906, 43, 7.28, 1.90, 5), "Ru": (101.07, 44, 7.361, 2.20, 7), "Rh": (102.906, 45, 7.459, 2.28, 8),
    "Pd": (106.42, 46, 8.337, 2.20, 10), "Ag": (107.868, 47, 7.576, 1.93, 10), "Cd": (112.414, 48, 8.994, 1.69, 10),
    "In": (114.818, 49, 5.786, 1.78, 10), "Sn": (118.71, 50, 7.344, 1.96, 10), "La": (138.905, 57, 5.577, 1.10, 1),
    "Ce": (140.116, 58, 5.539, 1.12, 1), "Pr": (140.908, 59, 5.473, 1.13, 10), "Nd": (144.242, 60, 5.525, 1.14, 10),
    "Pm": (144.913, 61, 5.582, 1.13, 10), "Sm": (150.36, 62, 5.644, 1.17, 10), "Eu": (151.964, 63, 5.670, 1.20, 10),
    "Gd": (157.25, 64, 6.150, 1.20, 1), "Tb": (158.925, 65, 5.864, 1.20, 10), "Dy": (162.500, 66, 5.939, 1.22, 10),
    "Ho": (164.930, 67, 6.022, 1.23, 10), "Er": (167.259, 68, 6.108, 1.24, 10), "Tm": (168.934, 69, 6.184, 1.25, 10),
    "Yb": (173.045, 70, 6.254, 1.10, 10), "Lu": (174.967, 71, 5.426, 1.27, 1), "Hf": (178.49, 72, 6.825, 1.30, 2),
    "Ta": (180.948, 73, 7.550, 1.50, 3), "W": (183.84, 74, 7.864, 2.36, 4), "Re": (186.207, 75, 7.834, 1.90, 5),
    "Os": (190.23, 76, 8.438, 2.20, 6), "Ir": (192.217, 77, 8.967, 2.20, 7), "Pt": (195.084, 78, 8.959, 2.28, 9),
    "Au": (196.967, 79, 9.226, 2.54, 10), "Hg": (200.592, 80, 10.438, 2.00, 10), "Tl": (204.38, 81, 6.108, 1.62, 10),
    "Pb": (207.2, 82, 7.417, 2.33, 10), "Bi": (208.980, 83, 7.286, 2.02, 10),
}


def columns(task: str, feature_set: str = "full") -> list[str]:
    """Input columns fed to the pipeline (reduced sets start from all 32 features)."""
    if feature_set == "selected":
        return list(config.SELECTED[config.TASKS[task]["selected"]])
    if feature_set in config.FEATURE_SETS:
        return list(FEATURES)
    raise ValueError(f"feature_set must be one of {config.FEATURE_SETS}")


def element_table(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Element descriptors (index = symbol, columns = ELEMENT_COLS): database values where available."""
    ref = pd.DataFrame.from_dict(REFERENCE_ELEMENTS, orient="index", columns=ELEMENT_COLS)
    if df is None:
        from .data import load
        df = load()
    seen = df[df["metal"] != "none"].groupby("metal")[ELEMENT_COLS].first()
    return pd.concat([seen, ref[~ref.index.isin(seen.index)]])
