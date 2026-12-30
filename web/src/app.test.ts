// @vitest-environment happy-dom
import { beforeEach, expect, test, vi } from "vitest";

const row = (id: string, formula: string, ml: boolean) => ({
  id, formula, origin: ml ? "ml_candidate" : "dft_electrode", working_ion: "Li", pareto: !ml,
  formula_charge: "FePO4", framework: "FePO4", anion_family: "phosphate", voltage: 3.5,
  voltage_dft: ml ? null : 3.5, voltage_pred: 3.4, voltage_low: 3.1, voltage_high: 3.7,
  voltage_halfwidth: 0.3, ood_tier: "in", capacity_grav: 170, energy_grav: 595, ehull: 0.01,
  ehull_charge: ml ? null : 0, delta_volume: ml ? null : 0.06, band_gap: 3.1, spacegroup: 62,
  theoretical: ml, confidence_label: "in domain", source: "Materials Project",
  source_version: "x", license: "BY-C",
});
const rows = [row("a", "LiFePO4", false), row("b", "<img src=x>", true)];
const meta = {
  mp_version: "x", objectives: { energy_grav: "max", ehull: "min" },
  presets: { energy_stability: ["energy_grav", "ehull"] }, elements: ["Li", "Fe", "Co", "P", "O"],
};
let searches: Record<string, unknown>[] = [];

const respond = (data: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(data), { status }));

beforeEach(async () => {
  searches = [];
  document.body.innerHTML = '<div id="app"></div>';
  HTMLCanvasElement.prototype.getContext = () => null;
  vi.stubGlobal("fetch", (url: string, init?: RequestInit) => {
    if (url === "/api/meta") return respond(meta);
    if (url === "/api/search") {
      searches.push(JSON.parse(String(init?.body)));
      return respond({ total: 2, pareto_total: 1, returned: 2, rows, points: {
        axes: ["energy_grav", "ehull"], missing: 0, id: ["a", "b"], formula: ["x", "y"],
        ml: [false, true], pareto: [true, false], values: [[1, 2], [3, 4]] } });
    }
    if (url.startsWith("/api/candidate/")) return respond(rows.find((r) => url.endsWith(r.id)));
    return respond({ detail: "no lithium can be removed" }, 422);
  });
  vi.resetModules();
  await import("./main");
  await vi.waitFor(() => expect(document.querySelectorAll("tbody tr")).toHaveLength(2));
});

const button = (text: string) =>
  [...document.querySelectorAll("button")].find((b) => b.textContent === text)!;

test("first search excludes cobalt and uses the default limits", () => {
  expect(searches[0]).toMatchObject({ working_ions: ["Li"], exclude: ["Co"], require_all: [],
    voltage_min: 3.2, voltage_max: 4.5, ehull_max: 0.05, band_gap_max: null, include_gnome: true });
});

test("an element button cycles any, required, excluded and searches again", async () => {
  button("Fe").click();
  await vi.waitFor(() => expect(searches.at(-1)).toMatchObject({ require_all: ["Fe"] }));
  button("Fe").click();
  await vi.waitFor(() => expect(searches.at(-1)).toMatchObject({ require_all: [], exclude: ["Co", "Fe"] }));
  button("Fe").click();
  await vi.waitFor(() => expect(searches.at(-1)).toMatchObject({ exclude: ["Co"] }));
});

test("a click on a row opens details, which can be compared and removed", async () => {
  document.querySelector<HTMLButtonElement>("tbody .link")!.click();
  await vi.waitFor(() => expect(button("Add to compare")).toBeTruthy());
  expect(document.querySelector("aside")!.textContent).toContain("3.50 V (DFT)");
  button("Add to compare").click();
  expect(document.querySelectorAll(".compare thead th")).toHaveLength(2);
  button("Remove").click();
  expect(document.querySelector<HTMLElement>("section[hidden]")).toBeTruthy();
});

test("data is shown as text, never as markup", () => {
  expect(document.querySelector("img")).toBeNull();
  expect(document.querySelector("table")!.textContent).toContain("<img src=x>");
});

test("a rejected prediction shows the reason from the server", async () => {
  document.querySelector<HTMLInputElement>("form input")!.value = "Li4Ti5O12";
  document.querySelector("form")!.dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(document.querySelector("form + p")!.textContent)
    .toBe("No prediction: no lithium can be removed"));
});
