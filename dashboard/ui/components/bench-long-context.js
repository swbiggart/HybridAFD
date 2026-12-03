// Benchmarks Long-Context Scaling tile (2K -> 131K+ decode & cold prefill TTFT).

import {
  h, s, fmt, lin, niceMax, polyline,
  Tip, panel, frame, buildColorMap, renderPinnedLegend,
} from "./core.js";

export function render(props = {}) {
  const runs = props.runs || [];
  const colorById = buildColorMap(runs, props.colorById);
  const cls = props.cls ?? "c6";

  const lcRuns = runs.filter((r) => (r.metrics?.long_context || []).length > 0);
  const pan = panel(cls, "Long-Context Decode & Cold TTFT", "2K → 131K+ scaling across pinned runs", []);

  if (!lcRuns.length) {
    pan.append(h("div", { class: "note", text: "N/A — none of the pinned runs record long-context sweeps." }));
    return pan;
  }

  if (props.showLegend || props.exportMode) {
    pan.append(renderPinnedLegend(lcRuns, colorById));
  }

  const allT = [...new Set(lcRuns.flatMap((r) => r.metrics.long_context.map((x) => x.target_tokens)))].sort((a, b) => a - b);
  const minT = Math.min(2048, ...allT);
  const maxT = Math.max(131072, ...allT);
  const maxDec = niceMax(Math.max(20, ...lcRuns.flatMap((r) => r.metrics.long_context.map((x) => Math.max(x.cold_decode_tok_s || 0, x.warm_decode_tok_s || 0)))) * 1.12);

  const W = 740, H = 300;
  const f = frame(W, H, { l: 84, r: 92, t: 28, b: 42 });
  const { svg, box } = f;
  const Y = f.yAxis(maxDec, "DECODE TOK/S");
  const X = (t) => lin(Math.log2(minT), Math.log2(maxT), box.x0 + 20, box.x1 - 20)(Math.log2(Math.max(1024, t)));

  allT.forEach((tv) =>
    svg.append(
      s("path", { d: `M${X(tv)} ${box.y1}v5`, stroke: "var(--grat-2)" }),
      f.M(X(tv), box.y1 + 19, Math.round(tv / 1024) + "K", { "text-anchor": "middle", fill: "var(--ink-3)" })
    )
  );

  const endLabels = [];
  lcRuns.forEach((r) => {
    const pts = r.metrics.long_context
      .filter((x) => x.cold_decode_tok_s != null || x.warm_decode_tok_s != null)
      .sort((a, b) => a.target_tokens - b.target_tokens);
    const col = colorById[r.id];
    const getVal = (p) => p.cold_decode_tok_s ?? p.warm_decode_tok_s;
    if (pts.length > 1) {
      svg.append(s("path", { d: polyline(pts.map((p) => [X(p.target_tokens), Y(getVal(p))])), fill: "none", stroke: col, "stroke-width": 2.4 }));
    }
    pts.forEach((p) => {
      const d = s("circle", { cx: X(p.target_tokens), cy: Y(getVal(p)), r: 4.8, fill: col, stroke: "var(--screen)", "stroke-width": 1.8 });
      Tip.bind(d, () => ({
        title: `${r.title} · ${p.label}`,
        rows: [
          ["cold decode", p.cold_decode_tok_s != null ? fmt(p.cold_decode_tok_s, 1) + " tok/s" : "—"],
          ["warm decode", p.warm_decode_tok_s != null ? fmt(p.warm_decode_tok_s, 1) + " tok/s" : "—"],
          ["cold TTFT", p.cold_ttft_s != null ? fmt(p.cold_ttft_s, 2) + " s" : "—"],
          ["warm TTFT", p.warm_ttft_s != null ? fmt(p.warm_ttft_s, 2) + " s" : "—"],
          ["cold prefill", p.cold_prefill_tok_s != null ? fmt(p.cold_prefill_tok_s, 0) + " tok/s" : "—"],
        ],
        src: r.source?.file,
      }));
      svg.append(d);
    });
    if (pts.length) {
      const last = pts[pts.length - 1];
      const ttftTxt = last.cold_ttft_s != null ? ` (${fmt(last.cold_ttft_s, 1)}s)` : "";
      endLabels.push({ x: X(last.target_tokens) + 9, y: Y(getVal(last)) + 4, text: `${fmt(getVal(last), 1)}${ttftTxt}`, col });
    }
  });
  endLabels.sort((a, b) => a.y - b.y);
  let lastPlacedY = -1e9;
  endLabels.forEach((lb) => {
    const py = Math.max(lb.y, lastPlacedY + 14);
    lastPlacedY = py;
    svg.append(f.F(lb.x, py, lb.text, { fill: lb.col, "font-size": 10.5 }));
  });

  const scr = h("div", { class: "screen" });
  scr.append(svg);
  pan.append(scr);

  const pfNotes = lcRuns.map((r) => {
    const pts = [...r.metrics.long_context].sort((a, b) => a.target_tokens - b.target_tokens);
    const hi = pts[pts.length - 1];
    if (!hi || hi.cold_ttft_s == null) return null;
    return `${r.topology?.model?.name || r.title} @ ${hi.label}: ${fmt(hi.cold_ttft_s, 2)}s TTFT${hi.cold_prefill_tok_s ? ` (${fmt(hi.cold_prefill_tok_s, 0)} tok/s)` : ""}`;
  }).filter(Boolean);
  if (pfNotes.length) {
    pan.append(h("div", { class: "note", style: "margin-top:8px", text: "Cold prefill: " + pfNotes.join(" · ") }));
  }
  return pan;
}
