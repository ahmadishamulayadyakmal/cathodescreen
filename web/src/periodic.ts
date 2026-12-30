import { el } from "./dom";

export type ElementState = Map<string, "need" | "ban">;

const ROWS: [number, number, string][] = [
  [1, 1, "H"], [1, 18, "He"], [2, 1, "Li Be"], [2, 13, "B C N O F Ne"], [3, 1, "Na Mg"],
  [3, 13, "Al Si P S Cl Ar"], [4, 1, "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr"],
  [5, 1, "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe"], [6, 1, "Cs Ba"],
  [6, 4, "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn"],
  [8, 4, "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu"], [9, 4, "Ac Th Pa U Np Pu"],
];

export function periodicTable(state: ElementState, available: Set<string>, onChange: () => void): HTMLElement {
  const root = el("div", { className: "ptable" });
  root.setAttribute("role", "group");
  root.setAttribute("aria-label", "Element filter");
  for (const [row, start, symbols] of ROWS)
    symbols.split(" ").forEach((symbol, i) => {
      const button = el("button", { type: "button", disabled: !available.has(symbol) }, symbol);
      const paint = () => {
        const s = state.get(symbol);
        button.className = s ?? "";
        button.setAttribute("aria-label", `${symbol}: ${s === "need" ? "required" : s === "ban" ? "excluded" : "any"}`);
      };
      button.style.gridArea = `${row} / ${start + i}`;
      button.onclick = () => {
        const s = state.get(symbol);
        if (!s) state.set(symbol, "need");
        else if (s === "need") state.set(symbol, "ban");
        else state.delete(symbol);
        paint();
        onChange();
      };
      paint();
      root.append(button);
    });
  return root;
}
