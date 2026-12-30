import { api, type Candidate, type Meta, type Points, type SearchBody, type SearchResult } from "./api";
import { el, fmt } from "./dom";
import { periodicTable, type ElementState } from "./periodic";
import { Scatter } from "./scatter";

const AXES: Record<string, string> = {
  voltage: "Average voltage (V)", capacity_grav: "Capacity (mAh/g)", energy_grav: "Energy (Wh/kg)",
  ehull: "Energy above hull (eV/atom)", voltage_halfwidth: "Voltage uncertainty (± V, 90%)",
  delta_volume: "Volume change (fraction)", band_gap: "Band gap (eV)",
};
const PRESET_NAMES: Record<string, string> = {
  energy_stability: "Energy vs stability", voltage_stability: "Voltage vs stability",
  energy_uncertainty: "Energy vs uncertainty", capacity_volume: "Capacity vs volume change",
  gap_stability: "Band gap vs stability",
};
const PAGE = 50;
const MAX_COMPARE = 4;

const app = document.querySelector<HTMLDivElement>("#app")!;
const elements: ElementState = new Map([["Co", "ban"]]);
const compare = new Map<string, Candidate>();
let meta: Meta;
let offset = 0;
let selected: string | null = null;
let request = 0;

const number = (label: string, value: string, step: string, hint = "") => {
  const input = el("input", { type: "number", step, value, inputMode: "decimal" });
  return { input, field: el("label", { className: "field", title: hint }, el("span", {}, label), input) };
};
const select = (label: string, options: [string, string][]) => {
  const input = el("select", {}, ...options.map(([value, text]) => el("option", { value }, text)));
  return { input, field: el("label", { className: "field" }, el("span", {}, label), input) };
};
const check = (label: string, hint: string, on = false) => {
  const input = el("input", { type: "checkbox", checked: on });
  return { input, field: el("label", { className: "check", title: hint }, input, label) };
};

const ion = select("Working ion", [["Li", "Li"], ["Na", "Na"], ["", "Li and Na"]]);
const origin = select("Data", [["", "DFT + ML predictions"], ["dft_electrode", "DFT electrodes only"], ["ml_candidate", "ML predictions only"]]);
const preset = select("Trade-off", []);
const vmin = number("Voltage min (V)", "3.2", "0.1");
const vmax = number("Voltage max (V)", "4.5", "0.1");
const cmin = number("Capacity min", "120", "10", "mAh/g");
const hull = number("Ehull max", "0.05", "0.01", "eV/atom; both charged and discharged phases when both are known");
const gap = number("Band gap max", "", "0.5", "eV. An electronic proxy only, not a conductivity");
const umax = number("Uncertainty max", "", "0.1", "Half-width of the 90% interval in V; applies to ML predictions");
const robust = check("Whole interval in range", "The full 90% interval must satisfy the voltage limits");
const ood = check("Include unfamiliar chemistry", "Candidates far from all training data", true);

const nc = check("Include GNoME", "Predicted-stable materials from Google DeepMind. Nearly all are listed at 0 eV/atom above hull, from a different DFT method, so stability rankings favour them", true);

const redox = check("Realistic oxidation states", "Leaves out DFT electrodes whose capacity needs states such as Fe4+ in a fluoride or V6+", true);
const status = el("p", { className: "muted" });
status.setAttribute("role", "status");
const plotCard = el("section", { className: "card" });
const detail = el("aside", { className: "card" });
const tableCard = el("section", { className: "card" });
const compareCard = el("section", { className: "card", hidden: true });
const scatter = new Scatter((id) => void open(id));

function body(): SearchBody {
  const value = (f: { input: HTMLInputElement }) =>
    f.input.value === "" || Number.isNaN(f.input.valueAsNumber) ? null : f.input.valueAsNumber;
  const pick = (state: string) => [...elements].filter(([, s]) => s === state).map(([e]) => e);
  return {
    working_ions: ion.input.value ? [ion.input.value] : ["Li", "Na"],
    origins: origin.input.value ? [origin.input.value] : ["dft_electrode", "ml_candidate"],
    require_all: pick("need"), exclude: pick("ban"),
    voltage_min: value(vmin), voltage_max: value(vmax), capacity_min: value(cmin),
    ehull_max: value(hull), band_gap_max: value(gap), uncertainty_max: value(umax),
    robust_voltage: robust.input.checked, allow_ood: ood.input.checked,
    include_gnome: nc.input.checked, realistic_redox: redox.input.checked,
    objectives: meta.presets[preset.input.value],
  };
}

async function refresh(): Promise<void> {
  const mine = ++request;
  plotCard.classList.add("loading");
  try {
    const result = await api.search({ ...body(), points: true, limit: PAGE, offset });
    if (mine !== request) return; // a newer filter change already superseded this answer
    status.className = "muted";
    status.textContent = result.total
      ? `${result.total.toLocaleString()} matches, ${result.pareto_total} on the Pareto front`
      : "No material meets every constraint. Loosen one of the limits above.";
    drawPlot(result.points!);
    drawTable(result);
  } catch (error) {
    if (mine !== request) return;
    status.className = "error";
    status.textContent = `Search failed: ${(error as Error).message}`;
  } finally {
    if (mine === request) plotCard.classList.remove("loading");
  }
}

let timer = 0;
function changed(): void {
  offset = 0;
  clearTimeout(timer);
  timer = window.setTimeout(() => void refresh(), 180);
}

const note = el("small");
function drawPlot(points: Points): void {
  const [x, y] = points.axes;
  scatter.draw(points, AXES[x], AXES[y], meta.objectives[x], meta.objectives[y], selected);
  note.textContent = points.missing
    ? `${points.missing.toLocaleString()} matches are not plotted because one of these values is unknown for them (volume change is only known for DFT electrodes).`
    : "";
}

function drawTable(result: SearchResult): void {
  const rows = result.rows.map((r) => {
    const name = el("button", { className: "link", type: "button" }, r.formula);
    name.setAttribute("aria-label", `Show details for ${r.formula}`);
    const row = el("tr", { className: r.id === selected ? "on" : "", onclick: () => void open(r.id) },
      el("td", {}, name), el("td", {}, r.working_ion),
      el("td", {}, r.origin === "dft_electrode" ? "DFT" : "ML"), el("td", {}, r.pareto ? "Yes" : ""),
      el("td", {}, fmt(r.voltage, 2)),
      el("td", {}, r.origin === "ml_candidate" ? `${fmt(r.voltage_low, 2)} to ${fmt(r.voltage_high, 2)}` : "–"),
      el("td", {}, fmt(r.capacity_grav, 0)), el("td", {}, fmt(r.energy_grav, 0)), el("td", {}, fmt(r.ehull, 3)),
      el("td", {}, fmt(r.band_gap, 2)));
    row.dataset.id = r.id;
    return row;
  });
  const page = (label: string, to: number, off: boolean) =>
    el("button", { type: "button", disabled: off, onclick: () => { offset = to; void refresh(); } }, label);
  const download = (format: "csv" | "json") => el("button", {
    type: "button", disabled: !result.total,
    onclick: () => void api.export(body(), format).catch((e: Error) => {
      status.className = "error";
      status.textContent = `Export failed: ${e.message}`;
    }),
  }, `Export ${format.toUpperCase()}`);
  tableCard.replaceChildren(
    el("div", { className: "row" }, el("h2", {}, "Shortlist"), download("csv"), download("json"),
      page("Previous", Math.max(0, offset - PAGE), offset === 0),
      page("Next", offset + PAGE, offset + PAGE >= result.total),
      el("small", {}, result.total ? `${offset + 1}–${offset + result.returned} of ${result.total.toLocaleString()}, Pareto front first` : "")),
    el("div", { className: "tablewrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ...["Formula", "Ion", "Source", "Pareto", "Voltage (V)", "90% interval", "mAh/g", "Wh/kg", "Ehull (eV/at)", "Gap (eV)"]
        .map((h) => el("th", { scope: "col" }, h)))),
      el("tbody", {}, ...rows))));
}

const facts = (r: Candidate): [string, string][] => {
  const ml = r.origin === "ml_candidate";
  return [
    ["Voltage", ml ? `${fmt(r.voltage_pred, 2)} V (predicted)` : `${fmt(r.voltage_dft, 2)} V (DFT)`],
    [ml ? "90% interval" : "Blind ML check", ml ? `${fmt(r.voltage_low, 2)} to ${fmt(r.voltage_high, 2)} V`
      : `${fmt(r.voltage_pred, 2)} V (${fmt(r.voltage_low, 2)} to ${fmt(r.voltage_high, 2)})`],
    ["Confidence", r.confidence_label],
    ["Distance to training data", { in: "familiar", edge: "edge of domain", out: "unfamiliar" }[r.ood_tier] ?? r.ood_tier],
    ["Capacity", `${fmt(r.capacity_grav, 0)} mAh/g${ml ? " (upper bound)" : ""}`],
    ["Energy", `${fmt(r.energy_grav, 0)} Wh/kg`],
    ["Ehull, discharged", `${fmt(r.ehull, 3)} eV/atom${r.license === "BY-NC" ? " (GNoME, other DFT method)" : ""}`],
    ["Ehull, charged", r.ehull_charge === null ? "unknown" : `${fmt(r.ehull_charge, 3)} eV/atom`],
    ["Volume change", r.delta_volume === null ? "unknown" : `${fmt(r.delta_volume * 100, 1)}%`],
    ["Band gap", `${fmt(r.band_gap, 2)} eV (not conductivity)`],
    ["Charged formula", r.formula_charge], ["Family", r.anion_family], ["Space group", fmt(r.spacegroup, 0)],
    ["Experimentally known", r.theoretical ? "no, computed structure" : "yes"],
    ["Source", `${r.source} ${r.source_version}`], ["Licence", r.license === "BY-NC" ? "CC BY-NC 4.0" : "CC BY 4.0"],
  ];
};

async function open(id: string): Promise<void> {
  selected = id;
  scatter.select(id);
  for (const row of tableCard.querySelectorAll<HTMLTableRowElement>("tbody tr"))
    row.classList.toggle("on", row.dataset.id === id);
  try {
    const r = await api.candidate(id);
    if (selected !== id) return;
    const links = Object.entries(r.links ?? {}).flatMap(([k, href]) =>
      [el("a", { href, target: "_blank", rel: "noopener" }, `${k} phase`), " "]);
    detail.replaceChildren(
      el("h2", {}, r.formula), el("span", { className: "badge" }, r.origin === "dft_electrode" ? "DFT electrode" : "ML prediction"),
      el("dl", { className: "kv" }, ...facts(r).flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])),
      el("p", {}, "Materials Project: ", ...links),
      el("button", {
        type: "button",
        onclick: () => {
          if (compare.size >= MAX_COMPARE && !compare.has(id)) compare.delete(compare.keys().next().value!);
          compare.set(id, r);
          drawCompare();
        },
      }, "Add to compare"),
      ...(r.same_framework?.length ? [el("h3", {}, "Same framework"), el("p", {}, ...r.same_framework.slice(0, 8).flatMap((s) =>
        [el("button", { type: "button", onclick: () => void open(s.id) }, `${s.formula} ${fmt(s.voltage, 2)} V`), " "]))] : []));
  } catch (error) {
    detail.replaceChildren(el("p", { className: "error" }, `Could not load details: ${(error as Error).message}`));
  }
}

function drawCompare(): void {
  compareCard.hidden = compare.size === 0;
  if (!compare.size) return;
  const items = [...compare.values()];
  const columns = items.map((r) => facts(r));
  const labels = ["Voltage", "Interval", ...columns[0].slice(2).map(([k]) => k)];
  compareCard.replaceChildren(
    el("h2", {}, "Compare"),
    el("div", { className: "tablewrap" }, el("table", { className: "compare" },
      el("thead", {}, el("tr", {}, el("th", {}, ""), ...items.map((r) => el("th", { scope: "col" }, `${r.formula} `,
        el("button", { type: "button", onclick: () => { compare.delete(r.id); drawCompare(); } }, "Remove"))))),
      el("tbody", {}, ...labels.map((label, i) => el("tr", {}, el("th", { scope: "row" }, label), ...columns.map((c) => el("td", {}, c[i][1]))))))));
}

function predictCard(): HTMLElement {
  const formula = el("input", { type: "text", placeholder: "LiFe0.5Mn0.5PO4", maxLength: 80, required: true });
  const which = select("Ion", [["Li", "Li"], ["Na", "Na"]]);
  const out = el("p");
  out.setAttribute("role", "status");
  const form = el("form", {
    className: "row",
    onsubmit: (event: Event) => {
      event.preventDefault();
      out.className = "muted";
      out.textContent = "Predicting…";
      api.predict(formula.value.trim(), which.input.value).then((p) => {
        out.className = "";
        out.textContent = `${p.formula}: ${fmt(p.voltage_pred, 2)} V (90% interval ${fmt(p.voltage_low, 2)} to ${fmt(p.voltage_high, 2)}), up to ${fmt(p.capacity_grav_upper_bound, 0)} mAh/g. ${p.note}`;
      }, (error: Error) => {
        out.className = "error";
        out.textContent = `No prediction: ${error.message}`;
      });
    },
  }, el("label", { className: "field" }, el("span", {}, "Discharged formula"), formula), which.field,
  el("button", { className: "primary" }, "Predict voltage"));
  formula.style.width = "220px";
  return el("section", { className: "card" }, el("h2", {}, "Predict from a formula"), form, out);
}

function toggleTheme(): void {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  scatter.repaint();
}

async function start(): Promise<void> {
  try {
    meta = await api.meta();
  } catch (error) {
    app.replaceChildren(el("p", { className: "error" }, `The CathodeScreen API is not reachable: ${(error as Error).message}`));
    return;
  }
  preset.input.append(...Object.keys(PRESET_NAMES).filter((k) => meta.presets[k]).map((value) => el("option", { value }, PRESET_NAMES[value])));
  const filters = el("section", { className: "card filters" },
    el("div", { className: "row" }, ion.field, origin.field, preset.field, vmin.field, vmax.field, cmin.field, hull.field, gap.field, umax.field, robust.field, ood.field, nc.field, redox.field),
    el("div", {}, el("p", { className: "muted" }, "Elements: click once to require, twice to exclude, three times to clear."),
      el("div", { className: "scrollx" }, periodicTable(elements, new Set(meta.elements), changed))));
  filters.addEventListener("input", changed);
  plotCard.append(el("h2", {}, "Trade-off"), scatter.legend(), scatter.root, note);
  detail.append(el("h2", {}, "Details"), el("p", { className: "muted" }, "Select a point or a table row."));
  app.replaceChildren(
    el("header", {}, el("h1", {}, "CathodeScreen"), el("p", { className: "muted" }, "Screen cathode materials by voltage, stability, and uncertainty."),
      el("button", { type: "button", onclick: toggleTheme }, "Light / dark")),
    filters, status, el("div", { className: "main" }, plotCard, detail), tableCard, compareCard, predictCard(),
    el("footer", {}, el("small", {}, `Data: Materials Project ${meta.mp_version} (CC BY 4.0; GNoME materials CC BY-NC 4.0). Voltages are DFT values or predictions of DFT values, not measurements. For non-commercial research and study only. A shortlist is a starting point for DFT or experiment, not a claim that a material can be made or will cycle.`)));
  await refresh();
}

void start();
