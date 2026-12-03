// Self-describing tile registry shared by HybridAFD Dashboard (index.html) and Batch Exporter (export.html).
// Adding any future tile here automatically wires it into both Studio and headless CDP batch publishing.

import { render as renderLiveFabric } from "./fabric.js";
import { render as renderStepAnatomy } from "./step-anatomy.js";
import { render as renderScope } from "./scope.js";
import { render as renderCeilings } from "./ceilings.js";
import { render as renderBenchTopology } from "./bench-topology.js";
import { render as renderBenchC1Suite } from "./bench-c1-suite.js";
import { render as renderBenchConcurrency } from "./bench-concurrency.js";
import { render as renderBenchLongContext } from "./bench-long-context.js";
import { render as renderBenchMemory } from "./bench-memory.js";
import { render as renderBenchStepRpc } from "./bench-step-rpc.js";
import { render as renderBenchRoofline } from "./bench-roofline.js";
import { render as renderBenchLeaderboard } from "./bench-leaderboard.js";

export const TILES = [
  // Featured 5 Benchmark Tiles
  {
    id: "bench_topology",
    tab: "bench",
    title: "Universal Fabric Topology",
    caption: "N-layer placement, interconnect links, and worker residency meters",
    exportWidth: 1440,
    featured: true,
    supportsSvg: true,
    render: renderBenchTopology,
  },
  {
    id: "bench_c1_suite",
    tab: "bench",
    title: "C=1 Suite & Rewrites",
    caption: "Grouped C=1 code, math, prose, pooled, and rewrite decode tok/s",
    exportWidth: 1440,
    featured: true,
    supportsSvg: true,
    render: renderBenchC1Suite,
  },
  {
    id: "bench_concurrency",
    tab: "bench",
    title: "Concurrency Scaling",
    caption: "Aggregate decode tok/s scaling vs concurrent streams",
    exportWidth: 960,
    featured: true,
    supportsSvg: true,
    render: renderBenchConcurrency,
  },
  {
    id: "bench_long_context",
    tab: "bench",
    title: "Long-Context TTFT",
    caption: "2K to 131K+ context decode speed and cold prefill TTFT",
    exportWidth: 960,
    featured: true,
    supportsSvg: true,
    render: renderBenchLongContext,
  },
  {
    id: "bench_memory",
    tab: "bench",
    title: "Per-Node Memory & Swap",
    caption: "Per-node VRAM / Metal footprint vs hardware ceilings and swap floor",
    exportWidth: 960,
    featured: true,
    supportsSvg: false,
    render: renderBenchMemory,
  },
  // Secondary Benchmark Tiles (2)
  {
    id: "bench_step_rpc",
    tab: "bench",
    title: "Step Anatomy / RPC",
    caption: "Per-step ms WALL vs WORK and per-worker RPC microsecond breakdown",
    exportWidth: 960,
    featured: false,
    supportsSvg: true,
    render: renderBenchStepRpc,
  },
  {
    id: "bench_roofline",
    tab: "bench",
    title: "Gate 5 Roofline & Parity",
    caption: "4-bucket silicon decomposition, T_mem_copy vs T_relaxed vs T_exact, and pathology waivers",
    exportWidth: 1120,
    featured: false,
    supportsSvg: true,
    render: renderBenchRoofline,
  },
  {
    id: "bench_leaderboard",
    tab: "bench",
    title: "Overview Leaderboard",
    caption: "Cross-model, cross-rig verified benchmark matrix",
    exportWidth: 1580,
    featured: false,
    supportsSvg: false,
    render: renderBenchLeaderboard,
  },
  // Live Console Burst Tiles (4)
  {
    id: "live_fabric",
    tab: "console",
    title: "Live Fabric",
    caption: "Real-time layer placement & active wire/worker burst state",
    exportWidth: 1440,
    featured: false,
    supportsSvg: true,
    render: renderLiveFabric,
  },
  {
    id: "live_step_anatomy",
    tab: "console",
    title: "Step Anatomy Waterfall",
    caption: "Live WALL vs WORK step waterfall showing hidden wire overlap",
    exportWidth: 1000,
    featured: false,
    supportsSvg: true,
    render: renderStepAnatomy,
  },
  {
    id: "live_scope",
    tab: "console",
    title: "5-Ch Scope",
    caption: "5-channel oscilloscope: tok/s, wire Gbps, drafter rows, bound share, worker µs",
    exportWidth: 1080,
    featured: false,
    supportsSvg: false,
    render: renderScope,
  },
  {
    id: "live_ceilings",
    tab: "console",
    title: "Node Ceilings",
    caption: "Per-node live VRAM / unified memory ceilings and 0 MB swap seal",
    exportWidth: 640,
    featured: false,
    supportsSvg: false,
    render: renderCeilings,
  },
];

export const TILE_BY_ID = Object.fromEntries(TILES.map((t) => [t.id, t]));

export function tileMetadataList() {
  return TILES.map(({ id, tab, title, caption, exportWidth, featured, supportsSvg }) => ({
    id, tab, title, caption, exportWidth, featured, supportsSvg,
  }));
}
