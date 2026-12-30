"""Voltage prediction from a formula alone (composition model, no structure or DFT needed)."""

from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from pymatgen.core import Composition

from .chem import (
    MIN_REDOX_STATE,
    REDOX_METALS,
    anion_family,
    element_table,
    gravimetric_capacity,
    nominal_redox_state,
    removable_ions,
)
from .clean import V1_IONS
from .features import voltage_features
from .uncertainty import ARTIFACTS


@lru_cache(1)
def _model():
    return joblib.load(ARTIFACTS / "voltage_composition.joblib")


def predict_formula(formula: str, ion: str) -> dict:
    """Predict the average voltage of a discharged (ion-containing) formula.

    Raises ValueError with a readable message for input the model cannot handle.
    """
    if ion not in V1_IONS:
        raise ValueError(f"working ion must be one of {', '.join(V1_IONS)}")
    try:
        comp = {str(k): float(v) for k, v in Composition(formula).get_el_amt_dict().items()}
    except Exception as exc:
        raise ValueError(f"could not parse formula {formula!r}") from exc
    unsupported = set(comp) - set(element_table().index)
    if not comp or unsupported:
        raise ValueError(f"unsupported elements: {', '.join(sorted(unsupported)) or 'none given'}")
    if ion not in comp:
        raise ValueError(f"give the discharged formula: it must contain {ion}")
    if not set(comp) & REDOX_METALS:
        raise ValueError("no redox-active transition metal: outside the model's scope")
    if not nominal_redox_state(comp) >= MIN_REDOX_STATE:
        raise ValueError("simple charge balance fails for this formula (mixed-valence anions, "
                         "organic groups or a typo), so its capacity cannot be assessed")
    removed = removable_ions(comp, ion)
    if removed <= 0.05:
        raise ValueError(
            f"by charge balance the metals are already at their highest oxidation state, so no "
            f"{ion} can be removed without anion redox, which this model does not cover")
    framework = {e: n for e, n in comp.items() if e != ion}
    atoms = sum(framework.values())
    row = pd.DataFrame([{
        "framework_formula": Composition(framework).formula.replace(" ", ""), "working_ion": ion,
        "ion_ratio_charge": (comp[ion] - removed) / atoms, "ion_ratio_discharge": comp[ion] / atoms,
        "redox_state_charge": nominal_redox_state(comp | {ion: comp[ion] - removed}),
        "redox_state_discharge": nominal_redox_state(comp)}])
    p = _model().predict(voltage_features(row, "composition")).iloc[0]
    capacity = gravimetric_capacity(comp, ion, removed)
    return {
        "formula": formula.strip(), "working_ion": ion,
        "anion_family": anion_family(list(framework)),
        "voltage_pred": float(p.voltage_pred), "voltage_low": float(p.voltage_low),
        "voltage_high": float(p.voltage_high), "interval": 0.9, "ood_tier": str(p.ood_tier),
        "ions_total": comp[ion], "ions_removable": float(np.round(removed, 4)),
        "capacity_grav_upper_bound": float(capacity),
        "energy_grav_upper_bound": float(capacity * p.voltage_pred),
        "note": "Composition-only prediction. Stability is not assessed: a formula is not proof "
                "that the material can be made.",
    }
