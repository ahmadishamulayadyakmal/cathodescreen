import numpy as np
import pytest
from pymatgen.core import Composition

from cathodescreen.chem import (
    anion_family,
    composition_features,
    gravimetric_capacity,
    nominal_redox_state,
    removable_ions,
    within_redox_limits,
)
from cathodescreen.pareto import pareto_mask
from cathodescreen.splits import assert_no_leakage, connected_groups, grouped_folds


def test_connected_groups_links_transitively():
    groups = connected_groups([["FePO4", "mp-1"], ["CoO2", "mp-2"], ["LiFePO4", "mp-1"], ["CoO2"]])
    assert groups[0] == groups[2]
    assert groups[1] == groups[3]
    assert groups[0] != groups[1]


def test_connected_groups_merges_late_bridge():
    groups = connected_groups([["a"], ["b"], ["a", "b"]])
    assert len(set(groups)) == 1


def test_grouped_folds_cover_everything_once_without_leakage():
    groups = np.random.default_rng(1).integers(0, 40, 300)
    seen = []
    for train, test in grouped_folds(groups, 5, seed=3):
        assert not set(groups[train]) & set(groups[test])
        seen.extend(test)
    assert sorted(seen) == list(range(300))


def test_leakage_is_detected():
    with pytest.raises(AssertionError):
        assert_no_leakage(["a", "b", "a"], np.array([0, 1]), np.array([2]))


def test_pareto_simple():
    values = np.array([[4.0, 0.00], [3.0, 0.01], [3.5, 0.00], [4.5, 0.05], [np.nan, 0.0]])
    assert pareto_mask(values, [True, False]).tolist() == [True, False, False, True, False]


def test_pareto_keeps_ties():
    assert pareto_mask(np.array([[1.0, 1.0], [1.0, 1.0]]), [True, True]).all()


def test_pareto_matches_brute_force():
    rng = np.random.default_rng(0)
    values = rng.integers(0, 12, (250, 3)).astype(float)
    maximize = [True, False, True]
    signed = np.where(maximize, values, -values)
    brute = [
        not any((o >= row).all() and (o > row).any() for o in signed) for row in signed
    ]
    assert pareto_mask(values, maximize).tolist() == brute


@pytest.mark.parametrize(("formula", "ion", "expected"), [
    ("LiFePO4", "Li", 1.0),
    ("LiCoO2", "Li", 1.0),
    ("Li4Ti5O12", "Li", 0.0),  # Ti is already 4+: an anode, not a cathode
    ("Li2MnO3", "Li", 0.0),  # Mn is already 4+; its real capacity is oxygen redox
    ("Na3V2(PO4)3", "Na", 3.0),
    ("Li2FeF4", "Li", 1.0),  # Fe stops at 3+ in a fluoride
    ("Li2FeSiO4", "Li", 1.0),
    ("LiNiO2", "Li", 1.0),  # but reaches 4+ in an oxide
    ("Li3Cr2(PO4)3", "Li", 0.0),
    ("Na5CuSO2", "Na", 0.0),  # charge balance fails: sulfide next to oxide
])
def test_removable_ions(formula, ion, expected):
    comp = {str(k): float(v) for k, v in Composition(formula).items()}
    assert removable_ions(comp, ion) == pytest.approx(expected)


@pytest.mark.parametrize(("charged", "expected"), [
    ("FePO4", True), ("NiO2", True), ("VF5", True), ("FeF4", False), ("VF6", False), ("CoPO4", True)])
def test_within_redox_limits(charged, expected):
    comp = {str(k): float(v) for k, v in Composition(charged).items()}
    assert within_redox_limits(comp) is expected


def test_known_chemistry():
    lfp = {"Li": 1, "Fe": 1, "P": 1, "O": 4}
    assert nominal_redox_state(lfp) == pytest.approx(2)
    assert gravimetric_capacity(lfp, "Li", 1) == pytest.approx(169.9, abs=0.1)
    assert anion_family(lfp) == "phosphate"
    assert anion_family(["Co", "O"]) == "oxide"


def test_composition_features_are_scale_invariant():
    x = composition_features([{"Fe": 1, "O": 2}, {"Fe": 2, "O": 4}])
    assert np.allclose(x.iloc[0], x.iloc[1])
    assert np.isfinite(x.to_numpy()).all()


def test_figure_formulas_are_readable():
    from cathodescreen.figures import pretty

    assert pretty("Na2VNiF7") == "Na₂NiVF₇"
    assert pretty("Li4V3OF11") == "Li₄V₃OF₁₁"
