// Live Console Step Anatomy (WALL vs WORK waterfall + worker RPC fallback).

import {
  h, s, fmt, fint, pct, lin, niceMax,
  Tip, panel, activeNodes, coordNode,
} from "./core.js";

export function render(props = {}) {
  const topo = props.topology || props.snapshot?.topology || null;
  const S = props.sample || null;
  const stepData = props.stepData || S?.step || null;
  const coord = coordNode(topo);
  const drafter = topo?.model?.drafter || null;
  const m = stepData?.ms || null;
  const cls = props.cls ?? "c8";

  const right = [];
  if (m) {
    right.push(h("span", { class: "chip", text: `${fmt(m.wall, 1)} ms wall · ${pct(stepData.hidden_ratio)} RTT hidden` }));
  }
  const pan = panel(cls, "Step anatomy", "what the token waited for vs what the silicon did", right);
  const scr = h("div", { class: "screen" });
  pan.append(scr);
  const W = 920, H = 264, x0 = 98, x1 = 874;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}` });
  scr.append(svg);

  const T = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-3)", "font-family": "var(--f-lab)", "font-weight": 700, "font-size": 11.5, "letter-spacing": "1.2" }, o), text);
  const M = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-2)", "font-family": "var(--f-mono)", "font-size": 10.5 }, o), text);

  if (!m) {
    const wList = Object.entries(S?.workers || {}).filter(([, w]) => w && (w.rtt_us_per_rpc || w.gpu_us_per_rpc));
    if (wList.length) {
      const maxUs = niceMax(Math.max(...wList.map(([, w]) => w.rtt_us_per_rpc || w.wall_us_per_rpc || w.gpu_us_per_rpc || 100)) * 1.1, 5);
      const X = lin(0, maxUs, 150, x1);
      for (let i = 0; i <= 5; i++) {
        const v = maxUs * i / 5, x = X(v);
        svg.append(
          s("path", { d: `M${x} 24V${H - 30}`, stroke: i ? "var(--grat)" : "var(--grat-2)" }),
          M(x, H - 12, fint(v) + (i === 5 ? " µs" : ""), { "text-anchor": "middle", fill: "var(--ink-3)", "font-size": 10 })
        );
      }
      wList.forEach(([wid, w], idx) => {
        const nd = activeNodes(topo).find((n) => n.id === wid);
        const y = 46 + idx * 62;
        const gpu = w.gpu_us_per_rpc || 0;
        const wall = w.wall_us_per_rpc || gpu;
        const rtt = w.rtt_us_per_rpc || wall;
        const ovh = Math.max(0, wall - gpu);
        const wire = Math.max(0, rtt - wall);
        svg.append(T(14, y + 16, (nd ? nd.label : wid).toUpperCase(), { fill: "var(--ink-1)" }));
        let acc = 0;
        [["wire", wire, "var(--wire)", 1], ["worker ovh", ovh, "var(--node-1)", 0.55], ["GPU", gpu, "var(--node-1)", 1]].forEach(([lbl, val, col, op]) => {
          if (!(val > 0)) return;
          const xa = X(acc), xb = X(acc + val);
          const r = s("rect", { x: xa + 1, y, width: Math.max(2, xb - xa - 2), height: 24, fill: col, "fill-opacity": op });
          svg.append(r);
          Tip.bind(r, () => ({ title: `${nd ? nd.label : wid} · ${lbl}`, rows: [["per RPC", fint(val) + " µs"], ["total RTT", fint(rtt) + " µs"]], src: "live /afd_stats worker counters" }));
          acc += val;
        });
        svg.append(M(X(acc) + 8, y + 16, `${fint(rtt)} µs RTT (${fint(gpu)} µs GPU)`, { fill: "var(--ink-1)" }));
      });
      return pan;
    }
    svg.append(M(W / 2, H / 2, S?.state === "prefill" ? "prefill in progress — decode step anatomy resumes on the next decode window" : "standby — send a live inference request to populate step anatomy", { "text-anchor": "middle", fill: "var(--ink-3)", "font-size": 12 }));
    return pan;
  }

  const rawMax = niceMax(Math.max(m.work, m.wall) * 1.08, 5);
  const max = Math.max(rawMax, props.wfAxisMax || 0);
  const X = lin(0, max, x0, x1);
  for (let i = 0; i <= 5; i++) {
    const v = max * i / 5, x = X(v);
    svg.append(
      s("path", { d: `M${x} 22V${H - 30}`, stroke: i ? "var(--grat)" : "var(--grat-2)" }),
      M(x, H - 14, fmt(v, v < 10 ? 1 : 0) + (i === 5 ? " ms" : ""), { "text-anchor": "middle", fill: "var(--ink-3)", "font-size": 10 })
    );
  }

  function bar(y, hh, segs, name, total) {
    let x = 0;
    svg.append(T(12, y + hh / 2 + 4, name, { fill: "var(--ink-1)" }));
    for (const seg of segs) {
      if (!(seg.v > 0)) continue;
      const xa = X(x), xb = X(x + seg.v), w = Math.max(1.5, xb - xa - 2);
      const r = s("rect", {
        x: xa + 1, y, width: w, height: hh,
        fill: seg.hollow ? "none" : seg.c,
        "fill-opacity": seg.o || 1,
        stroke: seg.hollow ? "var(--ink-3)" : "none",
        "stroke-width": 1.25,
      });
      svg.append(r);
      Tip.bind(r, () => ({ title: seg.n, rows: [["per step", fmt(seg.v, 3) + " ms"], ["share", pct(seg.v / total, 1)]], src: "live /afd_stats" }));
      if (w > 44 && seg.l !== false) {
        svg.append(s("text", { x: xa + 6, y: y + hh / 2 + 4, fill: seg.hollow ? "var(--ink-2)" : "#fff", "font-family": "var(--f-mono)", "font-size": 10.5 }, fmt(seg.v, 1)));
      }
      x += seg.v;
    }
    svg.append(s("text", { x: X(x) + 7, y: y + hh / 2 + 5, fill: "var(--ink-1)", "font-family": "var(--f-fig)", "font-weight": 700, "font-size": 15 }, fmt(total, 1)));
  }

  const G = "var(--node-0)", Wc = "var(--wire)", Mc = "var(--node-1)", Tk = "var(--tok)";
  const dName = drafter ? `${drafter.name} propose` : "drafter";
  bar(42, 26, [
    { n: `Local layers on ${coord.label}`, v: m.l0_to_k, c: G },
    { n: `${coord.label} upper attention + router`, v: m.coord_upper_only, c: G, o: 0.72 },
    { n: "Exposed wait on fabric + workers", v: m.exposed_wait, hollow: true },
    { n: "LM head", v: m.lm_head, c: G, o: 0.5, l: false },
    { n: dName, v: m.drafter, c: Tk, l: false },
  ], "WALL", m.wall);

  bar(84, 26, [
    { n: `Local layers on ${coord.label}`, v: m.l0_to_k, c: G },
    { n: `${coord.label} upper attention + router`, v: m.coord_upper_only, c: G, o: 0.72 },
    { n: "Bytes on wire (Σ)", v: m.wire_only, c: Wc },
    { n: "Worker overhead (Σ)", v: m.worker_overhead, c: Mc, o: 0.55 },
    { n: "Worker compute (Σ)", v: m.worker_gpu, c: Mc },
    { n: "LM head", v: m.lm_head, c: G, o: 0.5, l: false },
    { n: dName, v: m.drafter, c: Tk, l: false },
  ], "WORK", m.work);

  const xa = X(m.wall), xb = X(m.work);
  svg.append(
    s("path", { d: `M${xa} 72V122 M${xb} 114V122 M${xa} 122H${xb}`, fill: "none", stroke: "var(--ink-1)", "stroke-width": 1.25 }),
    s("text", { x: (xa + xb) / 2, y: 142, "text-anchor": "middle", fill: "var(--ink-1)", "font-family": "var(--f-fig)", "font-weight": 700, "font-size": 15 }, `${fmt(m.hidden, 1)} ms hidden`),
    M((xa + xb) / 2, 160, `${pct(stepData.hidden_ratio)} of wire RTT overlaps compute (overlap ×${fmt(stepData.overlap, 2)})`, { "text-anchor": "middle", fill: "var(--ink-3)", "font-size": 10.5 })
  );

  pan.append(
    h("div", { class: "legend", style: "margin-top:10px" },
      h("span", {}, h("i", { style: "background:var(--node-0)" }), `${coord.label} compute`),
      h("span", {}, h("i", { style: "background:var(--wire)" }), "bytes on wire"),
      h("span", {}, h("i", { style: "background:var(--node-1)" }), "worker compute"),
      drafter ? h("span", {}, h("i", { style: "background:var(--tok)" }), drafter.name) : null,
      h("span", {}, h("i", { class: "hol" }), "exposed wait")
    )
  );
  return pan;
}
