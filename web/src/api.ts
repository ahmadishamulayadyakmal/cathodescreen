export interface Candidate {
  id: string; origin: "dft_electrode" | "ml_candidate"; working_ion: string; formula: string;
  formula_charge: string; framework: string; anion_family: string; voltage: number;
  voltage_dft: number | null; voltage_pred: number; voltage_low: number; voltage_high: number;
  voltage_halfwidth: number; ood_tier: string; capacity_grav: number; energy_grav: number;
  ehull: number; ehull_charge: number | null; delta_volume: number | null; band_gap: number;
  spacegroup: number; theoretical: boolean; confidence_label: string; source: string;
  source_version: string; license: string; pareto?: boolean; links?: Record<string, string>;
  same_framework?: { id: string; formula: string; voltage: number }[];
}
export interface Points {
  axes: string[]; missing: number; id: string[]; formula: string[]; ml: boolean[];
  pareto: boolean[]; values: [number[], number[]];
}
export interface SearchResult {
  total: number; pareto_total: number; returned: number; rows: Candidate[]; points?: Points;
}
export interface Meta {
  mp_version: string; objectives: Record<string, "max" | "min">; presets: Record<string, string[]>;
  elements: string[];
}
export interface Prediction {
  formula: string; voltage_pred: number; voltage_low: number; voltage_high: number;
  capacity_grav_upper_bound: number; note: string;
}
export type SearchBody = Record<string, unknown>;

async function call(url: string, body?: SearchBody): Promise<Response> {
  const response = await fetch(url, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (response.ok) return response;
  const detail: unknown = await response.json().then((d) => d.detail, () => null);
  throw new Error(typeof detail === "string" ? detail : `the server answered ${response.status}`);
}
const json = async <T>(url: string, body?: SearchBody): Promise<T> => (await call(url, body)).json();

export const api = {
  meta: () => json<Meta>("/api/meta"),
  search: (body: SearchBody) => json<SearchResult>("/api/search", body),
  candidate: (id: string) => json<Candidate>(`/api/candidate/${encodeURIComponent(id)}`),
  predict: (formula: string, ion: string) =>
    json<Prediction>(`/api/predict?${new URLSearchParams({ formula, working_ion: ion })}`),
  async export(body: SearchBody, format: "csv" | "json"): Promise<void> {
    const blob = await (await call(`/api/export?format=${format}`, body)).blob();
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `cathodescreen.${format}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
  },
};
