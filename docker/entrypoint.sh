#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Container entrypoint supporting:
#   - hybridafd-dsv41-server  (DeepSeek-V4.1-Flash; default in v0.1.0, or selected via
#                              HYBRIDAFD_COORDINATOR=dsv41 / explicit `dsv41` arg)
#   - hybridafd-server        (Optional multi-family CUDA coordinator when built)
#   - hybridafd CLI           (explicit first arg `hybridafd`)
set -euo pipefail

# Default HYBRIDAFD_TUNING_JSON to the shipped CUDA tuning table for the live GPU compute_cap
# (falling back to container architecture when nvidia-smi is unavailable) unless overridden.
if [[ -z "${HYBRIDAFD_TUNING_JSON:-}" ]]; then
  _sm_arch=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    _cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
    if [[ "${_cap}" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
      _sm_arch="sm_${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
    fi
  fi
  if [[ -z "${_sm_arch}" ]]; then
    case "$(uname -m)" in
      aarch64|arm64) _sm_arch="sm_121" ;;
      *)             _sm_arch="sm_120" ;;
    esac
  fi
  _quant_slug="${HYBRIDAFD_TUNING_QUANT:-mxfp4}"
  _default_tuning="/opt/hybridafd/tuning/${_sm_arch}_${_quant_slug}.json"
  if [[ ! -f "${_default_tuning}" ]]; then
    _default_tuning="/opt/hybridafd/tuning/${_sm_arch}_mxfp4.json"
  fi
  if [[ -f "${_default_tuning}" ]]; then
    export HYBRIDAFD_TUNING_JSON="${_default_tuning}"
  fi
fi

# Auto-derive AFD_STATS_PORT = api_port + 1 when unset (matching cli/ports.py & cli/serve_cmd.py).
if [[ -z "${AFD_STATS_PORT:-}" ]]; then
  _api_port=""
  _args=("$@")
  for (( _i=0; _i < ${#_args[@]}; _i++ )); do
    if [[ "${_args[$_i]}" == "--port" && $(( _i + 1 )) -lt ${#_args[@]} ]]; then
      _api_port="${_args[$((_i + 1))]}"
      break
    elif [[ "${_args[$_i]}" == --port=* ]]; then
      _api_port="${_args[$_i]#--port=}"
      break
    fi
  done
  if [[ -z "${_api_port}" && -n "${API_PORT:-}" ]]; then
    _api_port="${API_PORT}"
  fi
  if [[ "${_api_port}" =~ ^[0-9]+$ ]] && (( _api_port >= 1 && _api_port <= 65534 )); then
    export AFD_STATS_PORT="$(( _api_port + 1 ))"
  fi
fi

# Opt into LAN sidecar binding ONLY when --host/BIND_HOST is non-loopback AND HYBRIDAFD_API_KEY is set.
if [[ -z "${AFD_STATS_BIND_LAN:-}" ]]; then
  _api_host=""
  _args=("$@")
  for (( _i=0; _i < ${#_args[@]}; _i++ )); do
    if [[ "${_args[$_i]}" == "--host" && $(( _i + 1 )) -lt ${#_args[@]} ]]; then
      _api_host="${_args[$((_i + 1))]}"
      break
    elif [[ "${_args[$_i]}" == --host=* ]]; then
      _api_host="${_args[$_i]#--host=}"
      break
    fi
  done
  if [[ -z "${_api_host}" && -n "${BIND_HOST:-}" ]]; then
    _api_host="${BIND_HOST}"
  fi
  _h_norm="$(printf '%s' "${_api_host:-127.0.0.1}" | tr '[:upper:]' '[:lower:]')"
  _h_norm="${_h_norm#[}"
  _h_norm="${_h_norm%]}"
  _h_norm="${_h_norm%.}"
  case "${_h_norm}" in
    127.0.0.1|localhost|::1|127.*)
      export AFD_STATS_BIND_LAN="0"
      ;;
    *)
      if [[ -n "${HYBRIDAFD_API_KEY:-}" ]]; then
        export AFD_STATS_BIND_LAN="1"
      else
        export AFD_STATS_BIND_LAN="0"
      fi
      ;;
  esac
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
