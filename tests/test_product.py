"""Screening engine on a synthetic table, plus the API on the real one when it has been built."""

import numpy as np
import pandas as pd
import pytest

from cathodescreen.clean import GNOME, OUT
from cathodescreen.screen import Query, screen


@pytest.fixture
def table():
    rows = [
        # id, origin, ion, elements, V, low, high, half, cap, energy, ehull, ehull_c, dV, gap, ood
        ("a", "dft_electrode", "Li", ["Co", "Li", "O"], 3.9, 3.5, 4.2, 0.4, 270, 1053, 0.00, 0.04, 0.02, 1, "in"),
        ("b", "dft_electrode", "Li", ["Fe", "Li", "O", "P"], 3.5, 3.1, 3.7, 0.3, 170, 595, 0.00, 0.01, 0.05, 3, "in"),
        ("c", "ml_candidate", "Li", ["Li", "Mn", "O"], 3.8, 3.0, 4.6, 0.8, 200, 760, 0.02, np.nan, np.nan, 1, "in"),
        ("d", "ml_candidate", "Na", ["F", "Fe", "Na"], 3.3, 3.1, 3.5, 0.2, 130, 429, 0.06, np.nan, np.nan, 2, "out"),
    ]
    return pd.DataFrame(rows, columns=[
        "id", "origin", "working_ion", "elements", "voltage", "voltage_low", "voltage_high",
        "voltage_halfwidth", "capacity_grav", "energy_grav", "ehull", "ehull_charge",
        "delta_volume", "band_gap", "ood_tier"]).assign(anion_family="oxide", source=["MP", "MP", "MP", GNOME],
                                       redox_realistic=True)


@pytest.mark.parametrize(("query", "expected"), [
    ({}, "abcd"),
    ({"exclude": ["Co"]}, "bcd"),
    ({"require_all": ["Fe"]}, "bd"),
    ({"require_any": ["Mn", "Co"]}, "ac"),
    ({"require_all": ["Fe"], "exclude": ["F"]}, "b"),
    ({"working_ions": ["Na"]}, "d"),
    ({"voltage_min": 3.4}, "abc"),
    ({"voltage_min": 3.4, "robust_voltage": True}, "ab"),  # c could be 3.0 V
    ({"ehull_max": 0.03}, "bc"),  # a fails on its charged phase
    ({"uncertainty_max": 0.5}, "abd"),
    ({"allow_ood": False}, "abc"),
    ({"delta_volume_max": 0.03}, "acd"),  # unknown volume change is kept
    ({"include_gnome": False}, "abc"),
    ({"voltage_min": 9}, ""),
])
def test_constraints(table, query, expected):
    assert "".join(sorted(screen(table, Query(**query)).id)) == expected


def test_pareto_and_order(table):
    hits = screen(table, Query(objectives=("voltage", "ehull")))
    assert hits[hits.pareto].id.tolist() == ["a"]
    assert hits.iloc[0].id == "a"


def test_unrealistic_oxidation_is_hidden_by_default(table):
    table.loc[0, "redox_realistic"] = False
    assert "a" not in set(screen(table, Query()).id)
    assert "a" in set(screen(table, Query(realistic_redox=False)).id)


def test_dft_voltage_counts_as_certain(table):
    hits = screen(table, Query(objectives=("energy_grav", "voltage_halfwidth")))
    assert hits[hits.pareto].id.tolist() == ["a"]
    assert hits.set_index("id").voltage_halfwidth["a"] == 0.4  # reported value is untouched


def test_unknown_objective_is_rejected(table):
    with pytest.raises(ValueError):
        screen(table, Query(objectives=("cycle_life",)))


built = pytest.mark.skipif(not (OUT / "screening.parquet").exists(), reason="pipeline not run")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from cathodescreen.api import app

    return TestClient(app)


@built
def test_search_respects_constraints(client):
    body = {"working_ions": ["Li"], "exclude": ["Co"], "voltage_min": 3.2, "voltage_max": 4.5,
            "capacity_min": 120, "ehull_max": 0.05, "limit": 15000}
    result = client.post("/api/search", json=body).json()
    assert result["total"] == result["returned"] > 0
    assert 0 < result["pareto_total"] < result["total"]
    for r in result["rows"]:
        assert r["working_ion"] == "Li" and "Co" not in r["elements"]
        assert 3.2 <= r["voltage"] <= 4.5 and r["capacity_grav"] >= 120 and r["ehull"] <= 0.05
        assert r["material_id"] and r["source_version"] and r["license"] in {"BY-C", "BY-NC"}
    without = client.post("/api/search", json=body | {"include_gnome": False}).json()
    assert 0 < without["total"] < result["total"]
    assert GNOME not in {r["source"] for r in without["rows"]}


@built
def test_points_cover_every_match(client):
    body = {"limit": 1, "points": True, "objectives": ["capacity_grav", "delta_volume"]}
    r = client.post("/api/search", json=body).json()
    p = r["points"]
    assert len(p["id"]) == len(p["values"][0]) == len(p["values"][1])
    assert len(p["id"]) + p["missing"] == r["total"]
    assert sum(p["pareto"]) == r["pareto_total"]


@built
def test_candidate_detail_and_404(client):
    row = client.post("/api/search", json={"limit": 1}).json()["rows"][0]
    assert client.get(f"/api/candidate/{row['id']}").json()["id"] == row["id"]
    assert client.get("/api/candidate/nope").status_code == 404


@built
def test_export(client):
    r = client.post("/api/export?format=csv", json={"pareto_only": True})
    assert r.status_code == 200 and r.text.startswith("id,origin,")
    r = client.post("/api/export?format=json", json={"pareto_only": True})
    assert r.json()["mp_version"]


@built
@pytest.mark.parametrize("body", [{"exclude": ["Xx"]}, {"limit": 0}, {"objectives": ["nope"]},
                                  {"typo": 1}])
def test_bad_search_is_422(client, body):
    assert client.post("/api/search", json=body).status_code == 422


@built
def test_predict(client):
    r = client.get("/api/predict", params={"formula": "LiFePO4", "working_ion": "Li"}).json()
    assert r["voltage_low"] < r["voltage_pred"] < r["voltage_high"]
    assert 3.0 < r["voltage_pred"] < 3.9


@built
@pytest.mark.parametrize(("formula", "ion"), [
    ("Li4Ti5O12", "Li"), ("FePO4", "Li"), ("hello", "Li"), ("LiAlO2", "Li"), ("((", "Na"), ("Na5CuSO2", "Na")])
def test_predict_rejects_out_of_scope(client, formula, ion):
    r = client.get("/api/predict", params={"formula": formula, "working_ion": ion})
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_voltage_steps_follow_the_convex_hull():
    from cathodescreen.atomistic import voltage_steps

    assert voltage_steps([0, 1, 2], [0, 3, 7], 1) == [(1, 4.0), (2, 5.0)]
    # The middle arrangement lies above the hull, so it splits up and shows no step.
    assert voltage_steps([0, 1, 2], [0, 5, 7], 1) == [(2, 4.5)]
    # Voltage never falls while charging, whatever the energies are.
    energies = np.random.default_rng(0).normal(size=9)
    volts = [v for _, v in voltage_steps(list(range(9)), list(energies), 1.9)]
    assert volts == sorted(volts)


def test_usable_capacity_stops_at_the_cutoff():
    from cathodescreen.shortlist import usable

    share, voltage = usable([[0.25, 3.0], [0.5, 4.0], [1.0, 4.8]], 4.5)
    assert share == 0.5 and voltage == pytest.approx(3.5)
    share, voltage = usable([[1.0, 4.8]], 4.5)
    assert share == 0 and np.isnan(voltage)


def test_literature_entries_are_complete():
    from cathodescreen.shortlist import LITERATURE, STATUS

    rows = pd.read_csv(LITERATURE)
    assert rows.formula.is_unique and rows.note.notna().all()
    assert set(rows.status) <= set(STATUS) and set(rows.verdict) <= {"first", "reference", "out"}
    evidence = rows.status.isin(["tested", "made", "computed", "similar_tested"])
    assert rows.links[evidence].notna().all()
