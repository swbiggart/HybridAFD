# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim re-exporting unified planner helpers from `cli.afd_adapter`.

All HybridAFD placement, memory headroom (`MAC_SCRATCH_GIB = 1.5`), offload
policies, and solver physics now live in `cli/afd_adapter.py` atop FabricTune.
"""
from __future__ import annotations

from cli.afd_adapter import (
    ALLOWED_ENGRAM_OFFLOADS,
    ENGRAM_MAC_SPARE_MIN_GIB,
    MAC_512GB_THRESHOLD_GIB,
    MAC_SCRATCH_GIB,
    VRAM_MARGIN_PER_GPU_GIB,
    ProbeBackend,
    _kv_reserve_gib,
    _layer_costs,
    _placement_spec,
    _select_local_layers,
    build_plan,
    evaluate_model,
    inspect_local_weights,
    inspect_remote_weights,
)

__all__ = [
    "ALLOWED_ENGRAM_OFFLOADS",
    "ENGRAM_MAC_SPARE_MIN_GIB",
    "MAC_512GB_THRESHOLD_GIB",
    "MAC_SCRATCH_GIB",
    "VRAM_MARGIN_PER_GPU_GIB",
    "ProbeBackend",
    "_kv_reserve_gib",
    "_layer_costs",
    "_placement_spec",
    "_select_local_layers",
    "build_plan",
    "evaluate_model",
    "inspect_local_weights",
    "inspect_remote_weights",
]
