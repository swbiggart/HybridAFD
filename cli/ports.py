# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for HybridAFD network port defaults (`0x0AFD` block).

Pure Python 3.9+ stdlib. All CLI commands, benchmark harnesses, Docker manifests,
and coordinator defaults stay in lockstep with these constants:

  - `DEFAULT_API_PORT   = 28130` (`0x0AFD` = 2813 * 10; IANA-unassigned, < Linux ephemeral 32768)
  - `DEFAULT_STATS_PORT = 28131` (auto-derived as `api_port + 1` when `--port` is customized)
  - `DEFAULT_WORKER_PORT = 29950` (Apple Silicon Metal 4 AFD wire worker; unchanged)
  - `DEFAULT_RDMA_PORT   = 29960` (TB5 RDMA QP bootstrap TCP port; unchanged)
  - `DEFAULT_TP_PORT     = 29970` (Multi-host TP=2 control TCP port; unchanged)
"""
from __future__ import annotations

DEFAULT_API_PORT: int = 28130
DEFAULT_STATS_PORT: int = 28131
DEFAULT_WORKER_PORT: int = 29950
DEFAULT_RDMA_PORT: int = 29960
DEFAULT_TP_PORT: int = 29970


def default_stats_port(api_port: int = DEFAULT_API_PORT) -> int:
    """Return the default telemetry sidecar port (`api_port + 1`) for a given HTTP API port."""
    port = int(api_port)
    if not (1 <= port <= 65534):
        raise ValueError(
            f"api_port must be in 1..65534 so api_port + 1 fits in u16 (got {port})"
        )
    return port + 1
