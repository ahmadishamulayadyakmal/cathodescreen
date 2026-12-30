import type { Points } from "./api";
import { el, fmt } from "./dom";

const PAD = { left: 56, right: 16, top: 14, bottom: 44 };
const HIT_RADIUS = 24;

function ticks(low: number, high: number, count: number): number[] {
  const raw = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw)!;
  const out = [];
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k++) out.push(k * step || 0); // `|| 0` turns -0 into 0
  return out;
}

/** Canvas scatter with nearest-point hover. Every value is also in the table below it. */
export class Scatter {
  readonly root = el("div", { className: "plot" });
  private canvas = el("canvas");
  private tip = el("div", { className: "tip", hidden: true });
  private data: Points | null = null;
  private labels = ["", ""];
  private better = ["max", "max"];
  private selected: string | null = null;
  private px = new Float32Array(0);
  private py = new Float32Array(0);
  private hover = -1;

  constructor(private onPick: (id: string) => void) {
    this.canvas.setAttribute("role", "img");
    this.root.append(this.canvas, this.tip);
    new ResizeObserver(() => this.repaint()).observe(this.root);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.repaint());
    this.root.addEventListener("pointermove", (e) => this.move(e));
    this.root.addEventListener("pointerleave", () => this.setHover(-1));
    this.root.addEventListener("click", (e) => {
      this.move(e);
      if (this.hover >= 0) this.onPick(this.data!.id[this.hover]);
    });
  }

  legend(): HTMLElement {
    const key = (color: string, text: string) => {
      const dot = el("i");
      dot.style.background = `var(${color})`;
      return el("span", {}, dot, text);
    };
    return el("div", { className: "legend" }, key("--dft", "DFT electrode"), key("--ml", "ML prediction"),
      el("span", {}, el("i", { className: "ring" }), "Pareto front"));
  }

  draw(data: Points, x: string, y: string, bx: string, by: string, selected: string | null): void {
    this.data = data;
    this.labels = [x, y];
    this.better = [bx, by];
    this.selected = selected;
    this.setHover(-1);
    this.canvas.setAttribute("aria-label", `${y} against ${x} for ${data.id.length} materials. The table below lists the values.`);
    this.repaint();
  }

  select(id: string): void {
    this.selected = id;
    this.repaint();
  }

  repaint(): void {
    const { width, height } = this.root.getBoundingClientRect();
    if (!this.data || !width) return;
    const ratio = devicePixelRatio || 1;
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(height * ratio);
    const c = this.canvas.getContext("2d")!;
    c.scale(ratio, ratio);
    const css = getComputedStyle(document.documentElement);
    const color = (name: string) => css.getPropertyValue(name).trim();
    const { values, ml, pareto, id } = this.data;
    const n = id.length;
    const range = (v: number[]): [number, number] => {
      let low = Infinity, high = -Infinity;
      for (const value of v) { if (value < low) low = value; if (value > high) high = value; }
      if (!n) return [0, 1];
      const pad = (high - low || Math.abs(high) || 1) * 0.04;
      return [low >= 0 ? Math.max(0, low - pad) : low - pad, high + pad];
    };
    const [x0, x1] = range(values[0]), [y0, y1] = range(values[1]);
    const sx = (v: number) => PAD.left + ((v - x0) / (x1 - x0)) * (width - PAD.left - PAD.right);
    const sy = (v: number) => height - PAD.bottom - ((v - y0) / (y1 - y0)) * (height - PAD.top - PAD.bottom);

    c.font = "12px system-ui, sans-serif";
    c.lineWidth = 1;
    const xt = ticks(x0, x1, Math.max(3, width / 110)), yt = ticks(y0, y1, 6);
    const digits = (t: number[]) => (t.length > 1 ? Math.max(0, -Math.floor(Math.log10(t[1] - t[0]) + 1e-9)) : 0);
    c.strokeStyle = color("--grid");
    c.fillStyle = color("--ink-2");
    c.textAlign = "right";
    c.textBaseline = "middle";
    for (const t of yt) {
      c.beginPath(); c.moveTo(PAD.left, sy(t)); c.lineTo(width - PAD.right, sy(t)); c.stroke();
      c.fillText(fmt(t, digits(yt)), PAD.left - 8, sy(t));
    }
    c.textAlign = "center";
    c.textBaseline = "top";
    for (const t of xt) c.fillText(fmt(t, digits(xt)), sx(t), height - PAD.bottom + 8);
    c.strokeStyle = color("--axis");
    c.beginPath(); c.moveTo(PAD.left, height - PAD.bottom); c.lineTo(width - PAD.right, height - PAD.bottom); c.stroke();
    const goal = (i: number) => `${this.labels[i]}, ${this.better[i] === "max" ? "higher" : "lower"} is better`;
    c.fillText(goal(0), (PAD.left + width - PAD.right) / 2, height - 18);
    c.save();
    c.translate(12, (PAD.top + height - PAD.bottom) / 2);
    c.rotate(-Math.PI / 2);
    c.fillText(goal(1), 0, -6);
    c.restore();

    this.px = Float32Array.from(values[0], sx);
    this.py = Float32Array.from(values[1], sy);
    const dot = (i: number, r: number) => { c.beginPath(); c.arc(this.px[i], this.py[i], r, 0, 2 * Math.PI); };
    c.globalAlpha = n > 3000 ? 0.35 : n > 600 ? 0.5 : 0.75;
    for (const [flag, name] of [[true, "--ml"], [false, "--dft"]] as const) {
      c.fillStyle = color(name);
      for (let i = 0; i < n; i++) if (ml[i] === flag && !pareto[i]) { dot(i, 3); c.fill(); }
    }
    c.globalAlpha = 1;
    for (let i = 0; i < n; i++) if (pareto[i]) {
      dot(i, 5); c.fillStyle = color(ml[i] ? "--ml" : "--dft"); c.fill();
      dot(i, 6.5); c.strokeStyle = color("--ink"); c.lineWidth = 1.75; c.stroke();
    }
    const mark = this.hover >= 0 ? this.hover : this.selected ? id.indexOf(this.selected) : -1;
    if (mark >= 0) {
      dot(mark, 6); c.fillStyle = color(ml[mark] ? "--ml" : "--dft"); c.fill();
      dot(mark, 10); c.strokeStyle = color("--accent"); c.lineWidth = 2.5; c.stroke();
    }
  }

  private move(e: MouseEvent): void {
    const box = this.root.getBoundingClientRect();
    const x = e.clientX - box.left, y = e.clientY - box.top;
    let best = -1, distance = HIT_RADIUS ** 2;
    for (let i = 0; i < this.px.length; i++) {
      // Front members win over the cloud when both are close to the pointer.
      const d = ((this.px[i] - x) ** 2 + (this.py[i] - y) ** 2) * (this.data!.pareto[i] ? 0.4 : 1);
      if (d < distance) { distance = d; best = i; }
    }
    this.setHover(best);
  }

  private setHover(i: number): void {
    if (i === this.hover) return;
    this.hover = i;
    this.tip.hidden = i < 0;
    this.root.style.cursor = i < 0 ? "" : "pointer";
    if (i >= 0) {
      const d = this.data!;
      const line = (axis: 0 | 1) => el("div", {}, `${this.labels[axis]}: ${fmt(d.values[axis][i], 3)}`);
      this.tip.replaceChildren(el("b", {}, d.formula[i]), line(0), line(1),
        el("small", {}, `${d.ml[i] ? "ML prediction" : "DFT electrode"}${d.pareto[i] ? ", Pareto front" : ""}`));
      const wide = this.root.clientWidth;
      this.tip.style.left = `${Math.max(0, Math.min(this.px[i] + 14, wide - this.tip.offsetWidth - 4))}px`;
      this.tip.style.top = `${Math.max(0, this.py[i] - this.tip.offsetHeight - 12)}px`;
    }
    this.repaint();
  }
}
