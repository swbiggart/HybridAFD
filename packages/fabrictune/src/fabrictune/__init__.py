# SPDX-License-Identifier: Apache-2.0
"""FabricTune (`fabrictune`): engine-agnostic hardware silicon receipts, gut-check, introspection,
deterministic placement/benchmark prediction, BYO-eval Pareto ranking, and ABBA tournament referee.
"""
from __future__ import annotations

from .pareto import load_intelligence_registry
from .schemas import (
    ALL_SCHEMAS,
    HARDWARE_RECEIPT_SCHEMA,
    LINK_BASELINE_SCHEMA,
    MODEL_INTELLIGENCE_SCHEMA,
    PLACEMENT_PLAN_SCHEMA,
    PREDICTED_BENCHMARK_SCHEMA,
    TUNING_TABLE_SCHEMA,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ALL_SCHEMAS",
    "HARDWARE_RECEIPT_SCHEMA",
    "LINK_BASELINE_SCHEMA",
    "TUNING_TABLE_SCHEMA",
    "PLACEMENT_PLAN_SCHEMA",
    "PREDICTED_BENCHMARK_SCHEMA",
    "MODEL_INTELLIGENCE_SCHEMA",
    "load_intelligence_registry",
]
