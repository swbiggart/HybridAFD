# SPDX-License-Identifier: Apache-2.0
"""Standard typing.Protocol interfaces decoupling FabricTune (`fabrictune`) from inference engines."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable
from collections.abc import Mapping, Sequence


@runtime_checkable
class FabricTransport(Protocol):
    """Pluggable network transport probe between two cluster nodes."""

    def probe_link(
        self,
        host: str,
        port: int,
        *,
        rtt_iters: int = 30,
        bulk_rounds: int = 8,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        """Measure RTT distribution, pipelined bulk bandwidth, and NIC metadata."""
        ...


@runtime_checkable
class TopologyAdapter(Protocol):
    """Pluggable 7-method adapter owning all engine-specific placement & physics."""

    name: str

    def enumerate(
        self,
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        constraints: Mapping[str, Any],
    ) -> Sequence[dict[str, Any]]:
        """Enumerate candidate placement configurations for a model graph."""
        ...

    def is_feasible(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        constraints: Mapping[str, Any],
    ) -> tuple[bool, str | None]:
        """Return (True, None) if feasible, else (False, reason_code_or_msg)."""
        ...

    def evaluate(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        tuning_digests: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate engine physics and return structured metrics for scoring & prediction."""
        ...

    def tie_break_key(
        self,
        candidate: Mapping[str, Any],
        metrics: Mapping[str, Any],
    ) -> tuple[Any, ...]:
        """Return a deterministic lexicographic tie-break tuple (smaller wins)."""
        ...

    def to_assignments(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        graph: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Map a winning candidate to generic placement_plan.v1 `assignments[]`."""
        ...

    def to_adapter_config(
        self,
        candidate: Mapping[str, Any],
        metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return the opaque engine-specific `adapter_config` dictionary."""
        ...

    def emit_cli(
        self,
        plan: Mapping[str, Any],
    ) -> list[str]:
        """Render engine-specific CLI launch command(s) from a placement_plan.v1 doc."""
        ...


@runtime_checkable
class KernelRunner(Protocol):
    """Pluggable micro-kernel benchmark runner for Layer 4 tournament tuning."""

    def run_candidate(
        self,
        op: str,
        shape_key: str,
        batch: int,
        cfg: Mapping[str, Any],
        *,
        rounds: int = 15,
    ) -> dict[str, Any]:
        """Execute a candidate config and return `{'round_us': [...], 'parity_ok': bool}`."""
        ...


@runtime_checkable
class LiveVerifier(Protocol):
    """Optional live hardware shootout verifier for near-tied solver candidates."""

    def verify_candidates(
        self,
        candidates: Sequence[Mapping[str, Any]],
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run an interleaved live verification over top candidates and return measured results."""
        ...
