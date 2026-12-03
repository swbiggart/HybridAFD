// Live Console 5-Channel Oscilloscope.

import {
  h, css, clamp, fmt, fint, pct, lin, niceMax,
  panel, coordNode, workerNodes,
} from "./core.js";

export function render(props = {}) {
  const topo = props.topology || props.snapshot?.topology || null;
  const coord = coordNode(topo);
  const drafter = topo?.model?.drafter || null;
  const scopeSec = props.scopeSec || 60;
  const scopeHold = Boolean(props.scopeHold);
  const hist = props.samples || [];
  const cls = props.cls ?? "c9";

  const right = [];
  if (props.exportMode) {
    right.push(h("span", { class: "chip", text: `${scopeSec} s window · ${hist.length} samples` }));
  } else {
    right.push(
      h("div", { class: "seg" }, ...[[10, "10 s"], [60, "60 s"], [300, "5 min"]].map(([sec, lbl]) =>
        h("button", {
          "aria-pressed": scopeSec === sec,
          text: lbl,
          onclick: () => props.onScopeSec && props.onScopeSec(sec),
        })
      )),
      h("button", {
        class: "tbtn",
        "aria-pressed": scopeHold,
        text: "Hold",
        onclick: () => props.onScopeHold && props.onScopeHold(),
      })
    );
  }

  const pan = panel(cls, "Scope", "5 channels · live time base", right);
  const scr = h("div", { class: "screen" });
  pan.append(scr);

  const CH = 5, chH = 74, axH = 24, gutL = 172, gutR = 112, Hh = CH * chH + axH;
  const cv = h("canvas", { style: `height:${Hh}px;cursor:crosshair` });
  scr.append(cv);

  const nowMs = hist.length ? hist[hist.length - 1].t_ms : Date.now();
  const t0 = nowMs - scopeSec * 1000;
  const t1 = nowMs;
  const win = hist.filter((x) => x.t_ms >= t0 - 2000);
  const act = win.filter((x) => x.state === "active");
  const wFirstId = workerNodes(topo)[0]?.id;
  const getWUs = (x) => {
    const ws = x?.workers || {};
    const w = (wFirstId && ws[wFirstId]) || Object.values(ws)[0];
    if (w && (w.gpu_us_per_rpc != null || w.rtt_us_per_rpc != null)) {
      return w.gpu_us_per_rpc ?? w.rtt_us_per_rpc;
    }
    const mg = x?.step?.ms?.worker_gpu;
    const rpcs = x?.step?.rpcs_per_window;
    return (mg != null && rpcs > 0) ? (mg * 1000 / rpcs) : null;
  };

  const chans = [
    {
      id: "TOK/S",
      sub: "decode throughput",
      color: "--tok-t",
      max: niceMax(Math.max(40, ...act.map((x) => x.tok_s || 0))),
      get: (x) => x.tok_s,
      unit: "tok/s",
      read: (x) => (x && x.tok_s != null && x.state === "active") ? fmt(x.tok_s, 1) : "0",
    },
    {
      id: "WIRE",
      sub: "Gbps / direction",
      color: "--wire-t",
      mirror: true,
      max: [1, 2.5, 5, 10, 50, 200].find((v) => v >= Math.max(0.1, ...win.map((x) => x.step?.wire?.tx_gbps || 0)) * 1.2) || 10,
      get: (x) => x.step?.wire?.tx_gbps ?? (x.state === "idle" ? 0 : null),
      get2: (x) => x.step?.wire?.rx_gbps ?? (x.state === "idle" ? 0 : null),
      unit: "Gbps avg",
      read: (x) => fmt(x?.step?.wire?.tx_gbps ?? 0, 2),
    },
    {
      id: drafter ? drafter.name.toUpperCase() : "ROWS",
      sub: drafter ? "rows → tokens / win" : "rows / window",
      color: "--tok-t",
      max: niceMax(Math.max(8, ...win.map((x) => x.step?.rows_per_window || 0))),
      get: (x) => x.step?.toks_per_window ?? x.step?.rows_per_window ?? null,
      over: (x) => x.step?.rows_per_window ?? null,
      unit: drafter ? "kept / rows" : "rows",
      read: (x) => x?.step
        ? (x.step.toks_per_window != null ? `${fmt(x.step.toks_per_window, 1)} / ${fmt(x.step.rows_per_window, 1)}` : fmt(x.step.rows_per_window, 1))
        : "—",
    },
    {
      id: "BOUND BY",
      sub: `${coord.label} share`,
      color: "--node-0-t",
      share: true,
      max: 1,
      get: (x) => x.step?.bound_coord ?? null,
      unit: "of wall",
      read: (x) => x?.step?.bound_coord != null ? pct(x.step.bound_coord) : "—",
    },
    {
      id: "WORKER / RPC",
      sub: "µs compute",
      color: "--node-1-t",
      max: niceMax(Math.max(800, ...win.map((x) => getWUs(x) || 0))),
      get: getWUs,
      unit: "µs",
      read: (x) => getWUs(x) != null ? fint(getWUs(x)) : "—",
    },
  ];

  const draw = () => {
    const dpr = window.devicePixelRatio || 1;
    const Wc = scr.clientWidth || props.width || 960;
    cv.width = Math.round(Wc * dpr);
    cv.height = Math.round(Hh * dpr);
    const c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ink1 = css("--ink-1"), ink3 = css("--ink-3"), grat = css("--grat"), grat2 = css("--grat-2");
    const fLab = css("--f-lab"), fMono = css("--f-mono"), fFig = css("--f-fig"), cyan = css("--cyan");
    const X = lin(t0, t1, gutL, Wc - gutR);

    for (let k = 0; k <= 6; k++) {
      const x = Math.round(X(t0 + (t1 - t0) * k / 6)) + 0.5;
      c.strokeStyle = k % 3 === 0 ? grat2 : grat;
      c.beginPath();
      c.moveTo(x, 0);
      c.lineTo(x, CH * chH);
      c.stroke();
      c.fillStyle = ink3;
      c.font = "10px " + fMono;
      c.textAlign = "center";
      c.fillText(k === 6 ? "now" : `−${Math.round(scopeSec * (1 - k / 6))} s`, x, CH * chH + 16);
    }

    const last = win.length ? win[win.length - 1] : null;
    chans.forEach((ch, ci) => {
      const y0 = ci * chH, yb = y0 + chH - 8, yt = y0 + 12, col = css(ch.color), mid = (yb + yt) / 2;
      const Y = ch.mirror
        ? (v) => mid - v / ch.max * (yb - yt) / 2
        : (v) => yb - clamp(v / ch.max, 0, 1.04) * (yb - yt);

      c.strokeStyle = grat2;
      c.beginPath();
      c.moveTo(0, y0 + chH + 0.5);
      c.lineTo(Wc, y0 + chH + 0.5);
      c.stroke();

      c.textAlign = "left";
      c.fillStyle = col;
      c.fillRect(12, y0 + 14, 3, chH - 28);
      c.fillStyle = ink1;
      c.font = "700 11.5px " + fLab;
      c.fillText(`CH${ci + 1} ${ch.id}`, 22, y0 + 25);
      c.fillStyle = ink3;
      c.font = "10px " + fMono;
      c.fillText(ch.sub, 22, y0 + 40);

      c.textAlign = "right";
      c.fillText(ch.share ? "100%" : fmt(ch.max, ch.max < 10 ? 1 : 0), gutL - 7, yt + 4);
      c.fillText("0", gutL - 7, (ch.mirror ? mid : yb) + 3);

      c.save();
      c.beginPath();
      c.rect(gutL, y0, Wc - gutL - gutR, chH);
      c.clip();

      // Optional mirrored RX trace for wire channel
      if (ch.mirror && ch.get2) {
        const Y2 = (v) => mid + v / ch.max * (yb - yt) / 2;
        let open2 = false;
        c.beginPath();
        c.strokeStyle = col;
        c.globalAlpha = 0.5;
        c.lineWidth = 1.4;
        win.forEach((pt) => {
          const v = ch.get2(pt);
          if (v == null) { open2 = false; return; }
          const x = X(pt.t_ms), y = Y2(v);
          if (!open2) { c.moveTo(x, y); open2 = true; } else c.lineTo(x, y);
        });
        c.stroke();
        c.globalAlpha = 1;
      }

      // Optional upper envelope (e.g. proposed rows vs kept tokens)
      if (ch.over) {
        let openO = false;
        c.beginPath();
        c.strokeStyle = col;
        c.globalAlpha = 0.35;
        c.lineWidth = 1.25;
        win.forEach((pt) => {
          const v = ch.over(pt);
          if (v == null) { openO = false; return; }
          const x = X(pt.t_ms), y = Y(v);
          if (!openO) { c.moveTo(x, y); openO = true; } else c.lineTo(x, y);
        });
        c.stroke();
        c.globalAlpha = 1;
      }

      let open = false;
      c.beginPath();
      c.strokeStyle = col;
      c.lineWidth = 1.85;
      win.forEach((pt) => {
        const v = ch.get(pt);
        if (v == null) { open = false; return; }
        const x = X(pt.t_ms), y = Y(v);
        if (!open) { c.moveTo(x, y); open = true; } else c.lineTo(x, y);
      });
      c.stroke();
      c.restore();

      c.textAlign = "right";
      c.fillStyle = ink1;
      c.font = "700 18px " + fFig;
      c.fillText(ch.read(last), Wc - 12, y0 + chH / 2 + 2);
      c.fillStyle = ink3;
      c.font = "10px " + fMono;
      c.fillText(ch.unit, Wc - 12, y0 + chH / 2 + 16);
    });

    if (!act.length) {
      c.fillStyle = ink3;
      c.font = "11px " + fMono;
      c.textAlign = "center";
      c.fillText("live scope armed · waiting for active inference", (gutL + Wc - gutR) / 2, CH * chH / 2 - 4);
    }
    c.strokeStyle = cyan;
    c.beginPath();
    c.moveTo(Math.round(X(t1)) + 0.5, 0);
    c.lineTo(Math.round(X(t1)) + 0.5, CH * chH);
    c.stroke();
  };

  pan._postMount = draw;
  if (!props.exportMode) requestAnimationFrame(draw);
  return pan;
}
