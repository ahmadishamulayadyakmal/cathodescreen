"""Stage 7: HTTP API, also serving the built web explorer when web/dist exists.

Usage: uvicorn cathodescreen.api:app --port 8000
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi import Query as Q
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .chem import element_table
from .ingest import MP_VERSION, ROOT, SOURCES
from .predict import predict_formula
from .screen import OBJECTIVES, PRESETS, Query, load_table, screen

app = FastAPI(title="CathodeScreen", version=__version__,
              description="Screen cathode materials by voltage, stability, and uncertainty.")
app.add_middleware(GZipMiddleware, minimum_size=2000)

Element = Annotated[str, Field(pattern="^[A-Z][a-z]?$")]
Objective = Literal[tuple(OBJECTIVES)]  # type: ignore[valid-type]


class SearchRequest(BaseModel):
    model_config = {"extra": "forbid"}
    working_ions: list[Literal["Li", "Na"]] = ["Li", "Na"]
    origins: list[Literal["dft_electrode", "ml_candidate"]] = ["dft_electrode", "ml_candidate"]
    require_all: list[Element] = []
    require_any: list[Element] = []
    exclude: list[Element] = []
    families: list[str] = []
    voltage_min: float | None = None
    voltage_max: float | None = None
    capacity_min: float | None = Field(None, ge=0)
    ehull_max: float | None = Field(None, ge=0)
    band_gap_max: float | None = Field(None, ge=0)
    uncertainty_max: float | None = Field(None, ge=0)
    delta_volume_max: float | None = Field(None, ge=0)
    allow_ood: bool = True
    include_gnome: bool = True
    realistic_redox: bool = True
    robust_voltage: bool = False
    objectives: list[Objective] = Field(list(PRESETS["voltage_stability"]), min_length=1,
                                        max_length=4)
    pareto_only: bool = False
    points: bool = False  # also return every match as compact columns for plotting
    limit: int = Field(200, ge=1, le=15000)
    offset: int = Field(0, ge=0)


@lru_cache(1)
def table() -> pd.DataFrame:
    return load_table()


def _run(request: SearchRequest) -> pd.DataFrame:
    known = set(element_table().index)
    bad = {*request.require_all, *request.require_any, *request.exclude} - known
    if bad:
        raise HTTPException(422, f"unknown elements: {', '.join(sorted(bad))}")
    params = request.model_dump(exclude={"pareto_only", "points", "limit", "offset"})
    params["objectives"] = tuple(params["objectives"])
    return screen(table(), Query(**params))


def _json(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", double_precision=5))


@app.get("/api/meta")
def meta() -> dict:
    t = table()
    return {
        "version": __version__, "mp_version": MP_VERSION,
        "sources": {k: v["version"] for k, v in SOURCES.items()},
        "objectives": {k: "max" if up else "min" for k, up in OBJECTIVES.items()},
        "presets": PRESETS,
        "families": t.anion_family.value_counts().to_dict(),
        "elements": sorted({e for row in t.elements for e in row}),
        "counts": {f"{o}|{i}": int(n) for (o, i), n in
                   t.groupby(["origin", "working_ion"]).size().items()},
    }


@app.post("/api/search")
def search(request: SearchRequest) -> dict:
    hits = _run(request)
    n_pareto = int(hits.pareto.sum())
    rows = hits[hits.pareto] if request.pareto_only else hits
    page = rows.iloc[request.offset:request.offset + request.limit]
    out = {"total": len(hits), "pareto_total": n_pareto, "returned": len(page),
           "rows": _json(page)}
    if request.points:
        out["points"] = _points(hits, request.objectives[:2])
    return out


def _points(hits: pd.DataFrame, axes: list[str]) -> dict:
    values = {a: hits[a] for a in axes}
    if "voltage_halfwidth" in values:  # as in the engine: a DFT voltage has no model uncertainty
        values["voltage_halfwidth"] = hits.voltage_halfwidth.where(hits.origin == "ml_candidate", 0)
    shown = pd.concat(list(values.values()), axis=1).notna().all(axis=1)
    part = hits[shown]
    return {
        "axes": axes, "missing": int((~shown).sum()), "id": part.id.tolist(),
        "formula": part.formula.tolist(), "ml": (part.origin == "ml_candidate").tolist(),
        "pareto": part.pareto.tolist(),
        "values": [v[shown].round(4).tolist() for v in values.values()]}


@app.post("/api/export")
def export(request: SearchRequest, format: Literal["csv", "json"] = "csv") -> Response:
    hits = _run(request)
    if request.pareto_only:
        hits = hits[hits.pareto]
    if format == "json":
        body = json.dumps({"query": request.model_dump(), "mp_version": MP_VERSION,
                           "rows": _json(hits)})
        kind = "application/json"
    else:
        body = hits.assign(elements=hits.elements.map("-".join)).to_csv(index=False)
        kind = "text/csv"
    name = f"cathodescreen_{MP_VERSION}.{format}"
    return Response(body, media_type=kind,
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/candidate/{candidate_id}")
def candidate(candidate_id: str) -> dict:
    t = table()
    row = t[t.id == candidate_id]
    if row.empty:
        raise HTTPException(404, "candidate not found")
    record = _json(row)[0]
    record["links"] = {
        name: f"https://materialsproject.org/materials/{record[key]}"
        for name, key in (("discharged", "material_id"), ("charged", "material_id_charge"))
        if record[key]}
    siblings = t[(t.framework == record["framework"]) & (t.id != candidate_id)]
    record["same_framework"] = _json(
        siblings[["id", "formula", "working_ion", "origin", "voltage", "ehull"]].head(30))
    return record


@app.get("/api/predict")
def predict(formula: Annotated[str, Q(min_length=1, max_length=80)],
            working_ion: Literal["Li", "Na"] = "Li") -> dict:
    try:
        return predict_formula(formula, working_ion)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


_DIST = ROOT / "web" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="web")
