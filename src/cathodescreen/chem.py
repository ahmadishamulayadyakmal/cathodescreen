"""Composition chemistry: families, nominal redox bookkeeping, capacity, vectorised features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib.resources import files

import numpy as np
import pandas as pd

# F / 3.6, in mAh per mole of electrons.
MAH_PER_MOL = 96485.33212 / 3.6

WORKING_IONS = {  # charge, Shannon radius (CN=6, angstrom), M/M(z+) potential vs SHE in V
    "Li": (1, 0.76, -3.04),
    "Na": (1, 1.02, -2.71),
    "K": (1, 1.38, -2.93),
    "Rb": (1, 1.52, -2.98),
    "Cs": (1, 1.67, -3.03),
    "Mg": (2, 0.72, -2.37),
    "Ca": (2, 1.00, -2.87),
    "Zn": (2, 0.74, -0.76),
    "Al": (3, 0.535, -1.66),
    "Y": (3, 0.90, -2.37),
}

# Metals that plausibly change oxidation state in an insertion cathode.
REDOX_METALS = frozenset(["Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Nb", "Mo", "Ru", "Rh", "Pd", "Ag", "W", "Re", "Os", "Ir", "Pt", "Ta"])
# Highest oxidation states that insertion cathodes reach in practice. They cap how many ions a
# candidate can give up. Oxygen redox is ignored.
MAX_OXIDATION = {
    "Ti": 4, "V": 5, "Cr": 4, "Mn": 4, "Fe": 4, "Co": 4, "Ni": 4, "Cu": 3, "Nb": 5, "Mo": 6,
    "Ru": 6, "Rh": 4, "Pd": 4, "Ag": 2, "W": 6, "Re": 7, "Os": 6, "Ir": 5, "Pt": 4, "Ta": 5,
}
# Outside plain oxides these late metals stop one step earlier: Fe4+ or Ni4+ in a fluoride or
# phosphate needs a voltage no electrolyte survives, and sulfides oxidise their anion first.
MAX_OXIDATION_NON_OXIDE = MAX_OXIDATION | {"Cr": 3, "Fe": 3, "Co": 3, "Ni": 3, "Cu": 2}
MIN_REDOX_STATE = 1.0
ANIONS = frozenset(["O", "F", "S", "Se", "Te", "Cl", "Br", "I", "N", "P", "As"])

_POLYANIONS = (("P", "phosphate"), ("S", "sulfate"), ("Si", "silicate"), ("B", "borate"),
               ("C", "carbonate"), ("As", "arsenate"), ("N", "nitrate"), ("Se", "selenate"))
_SIMPLE = (("O", "oxide"), ("F", "fluoride"), ("S", "sulfide"), ("Se", "selenide"),
           ("Te", "telluride"), ("Cl", "chloride"), ("Br", "bromide"), ("I", "iodide"),
           ("N", "nitride"), ("P", "phosphide"), ("As", "arsenide"))

# Oxidation states assumed for elements that are not treated as the redox centre.
_FIXED = {
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1, "H": 1, "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2,
    "Ba": 2, "Zn": 2, "Cd": 2, "Hg": 2, "Al": 3, "Ga": 3, "In": 3, "Sc": 3, "Y": 3, "La": 3,
    "Ce": 3, "Pr": 3, "Nd": 3, "Pm": 3, "Sm": 3, "Eu": 3, "Gd": 3, "Tb": 3, "Dy": 3, "Ho": 3,
    "Er": 3, "Tm": 3, "Yb": 3, "Lu": 3, "B": 3, "Bi": 3, "Tl": 1, "Pb": 2, "Si": 4, "Ge": 4,
    "Sn": 4, "Zr": 4, "Hf": 4, "Th": 4, "U": 6, "Sb": 5, "O": -2, "F": -1, "Cl": -1, "Br": -1,
    "I": -1,
}
_WITH_OXYGEN = {"P": 5, "S": 6, "Se": 4, "Te": 4, "As": 5, "N": 5, "C": 4}
_WITHOUT_OXYGEN = {"P": -3, "S": -2, "Se": -2, "Te": -2, "As": -3, "N": -3, "C": -4}


def anion_family(elements: Sequence[str]) -> str:
    e = set(elements)
    if "O" in e:
        for symbol, name in _POLYANIONS:
            if symbol in e:
                return name
        return "oxyfluoride" if "F" in e else "oxide"
    for symbol, name in _SIMPLE:
        if symbol in e:
            return name
    return "intermetallic"


def nominal_redox_state(comp: Mapping[str, float]) -> float:
    """Average nominal oxidation state of the redox metals from charge balance; NaN without one."""
    fixed = _FIXED | (_WITH_OXYGEN if "O" in comp else _WITHOUT_OXYGEN)
    redox = sum(n for el, n in comp.items() if el in REDOX_METALS)
    if redox <= 0:
        return float("nan")
    return -sum(n * fixed.get(el, 0) for el, n in comp.items() if el not in REDOX_METALS) / redox


def within_redox_limits(charged: Mapping[str, float]) -> bool:
    """Whether the charged phase keeps its metals at oxidation states seen in practice."""
    metals = {el: n for el, n in charged.items() if el in REDOX_METALS}
    limits = MAX_OXIDATION if anion_family(list(charged)) == "oxide" else MAX_OXIDATION_NON_OXIDE
    highest = sum(n * limits[el] for el, n in metals.items()) / max(sum(metals.values()), 1e-9)
    return bool(MIN_REDOX_STATE <= nominal_redox_state(charged) <= highest + 0.05)


def removable_ions(comp: Mapping[str, float], ion: str) -> float:
    """Ions per formula unit that can leave before the redox metals hit their upper states.

    Zero when charge balance fails (metal state below 1+), for example Na5CuSO2, where sulfur is a
    sulfide next to oxygen and the fixed-valence bookkeeping does not apply.
    """
    state = nominal_redox_state(comp)
    if not state >= MIN_REDOX_STATE:
        return 0.0
    metals = {el: n for el, n in comp.items() if el in REDOX_METALS}
    limits = MAX_OXIDATION if anion_family(list(comp)) == "oxide" else MAX_OXIDATION_NON_OXIDE
    electrons = sum(n * limits[el] for el, n in metals.items()) - state * sum(metals.values())
    return float(np.clip(electrons / WORKING_IONS[ion][0], 0.0, comp.get(ion, 0.0)))


@lru_cache(1)
def element_table() -> pd.DataFrame:
    table = pd.read_csv(files("cathodescreen") / "resources" / "magpie_elements.csv",
                        index_col="element", keep_default_na=False, na_values=[""])
    return table.fillna(table.median())


def fraction_matrix(comps: Sequence[Mapping[str, float]]) -> np.ndarray:
    index = {el: i for i, el in enumerate(element_table().index)}
    out = np.zeros((len(comps), len(index)))
    for row, comp in enumerate(comps):
        for el, amount in comp.items():
            if el not in index:
                raise ValueError(f"unsupported element: {el}")
            out[row, index[el]] = amount
    return out / out.sum(axis=1, keepdims=True)


def composition_features(comps: Sequence[Mapping[str, float]], prefix: str = "") -> pd.DataFrame:
    """Magpie-style statistics (mean, avg deviation, min, max, range) plus element fractions."""
    table = element_table()
    frac = fraction_matrix(comps)
    present = frac > 0
    cols: dict[str, np.ndarray] = {}
    for name in table.columns:
        prop = table[name].to_numpy()
        mean = frac @ prop
        low = np.where(present, prop, np.inf).min(axis=1)
        high = np.where(present, prop, -np.inf).max(axis=1)
        cols[f"{name}_mean"] = mean
        cols[f"{name}_dev"] = (frac * np.abs(prop[None, :] - mean[:, None])).sum(axis=1)
        cols[f"{name}_min"], cols[f"{name}_max"], cols[f"{name}_range"] = low, high, high - low
    for i, el in enumerate(table.index):
        cols[f"frac_{el}"] = frac[:, i]
    out = pd.DataFrame(cols).astype("float32")
    return out.add_prefix(prefix) if prefix else out


def gravimetric_capacity(comp: Mapping[str, float], ion: str, n_removed: float) -> float:
    """mAh/g relative to the discharged mass, which is the Materials Project convention."""
    weight = element_table()["AtomicWeight"]
    mass = sum(weight[el] * n for el, n in comp.items())
    return n_removed * WORKING_IONS[ion][0] * MAH_PER_MOL / mass
