#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Container entrypoint supporting:
#   - hybridafd-dsv41-server  (DeepSeek-V4.1-Flash; default in v0.1.0, or selected via
#                              HYBRIDAFD_COORDINATOR=dsv41 / explicit `dsv41` arg)
#   - hybridafd-server        (Optional multi-family CUDA coordinator when built)
#   - hybridafd CLI           (explicit first arg `hybridafd`)
set -euo pipefail

# Default HYBRIDAFD_TUNING_JSON to the shipped Blackwell tuning table for this container arch
# unless explicitly overridden by the user.
if [[ -z "${HYBRIDAFD_TUNING_JSON:-}" ]]; then
  case "$(uname -m)" in
    aarch64|arm64) _default_tuning="/opt/hybridafd/tuning/sm_121_mxfp4.json" ;;
    *)             _default_tuning="/opt/hybridafd/tuning/sm_120_mxfp4.json" ;;
  esac
  if [[ -f "${_default_tuning}" ]]; then
    export HYBRIDAFD_TUNING_JSON="${_default_tuning}"
  fi
fi

if [[ $# -gt 0 ]]; then
  case "$1" in
    hybridafd|/opt/hybridafd/hybridafd)
      shift
      exec /opt/hybridafd/hybridafd "$@"
      ;;
    dsv41|hybridafd-dsv41-server|/opt/hybridafd/bin/hybridafd-dsv41-server)
      shift
      exec /opt/hybridafd/bin/hybridafd-dsv41-server "$@"
      ;;
    rank1|hybridafd-dsv41-rank1|/opt/hybridafd/bin/hybridafd-dsv41-rank1)
      shift
      exec /opt/hybridafd/bin/hybridafd-dsv41-rank1 "$@"
      ;;
    hybridafd-server|/opt/hybridafd/bin/hybridafd-server)
      shift
      exec /opt/hybridafd/bin/hybridafd-server "$@"
      ;;
  esac
fi

if [[ "${HYBRIDAFD_COORDINATOR:-dsv41}" == "dsv41" || ! -x /opt/hybridafd/bin/hybridafd-server ]]; then
  exec /opt/hybridafd/bin/hybridafd-dsv41-server "$@"
fi

exec /opt/hybridafd/bin/hybridafd-server "$@"
