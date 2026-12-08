# SPDX-License-Identifier: Apache-2.0
# HybridAFD Multi-Arch CUDA Coordinator Image (x86_64 RTX sm_120a & aarch64 DGX Spark sm_121a)
# Uses Zig 0.17.0 + CUDA 13.3 + pinned upstream TensorFold (fb00ac31e, v1.3.8) + surgical hook patch + in-tree coordinators.

ARG CUDA_DEVEL_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:4ff859525f99de5782aa73607ce24219b07dddd48d12b97c1c301d7e1cfb0a87
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:63da350831208559df18c7b8f3e0d5d1c984eaa815cdde690aacd6606cd0cb11

FROM ${CUDA_DEVEL_IMAGE} AS builder

ARG TARGETARCH
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256_X86_64=1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026
ARG ZIG_SHA256_AARCH64=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG CUDA_SM_ARCH=auto
ARG TENSORFOLD_SHA=""

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends --allow-change-held-packages \
    build-essential ca-certificates curl git libnccl2 libnccl-dev libzstd-dev pkg-config python3 xz-utils zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    ARCH="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    case "${ARCH}" in \
      amd64|x86_64) ZIG_ARCH="x86_64"; ZIG_SHA256="${ZIG_SHA256_X86_64}" ;; \
      arm64|aarch64) ZIG_ARCH="aarch64"; ZIG_SHA256="${ZIG_SHA256_AARCH64}" ;; \
      *) echo "Unsupported arch: ${ARCH}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_ARCH}-linux-${ZIG_VERSION}.tar.xz" -o /tmp/zig.tar.xz; \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; \
    mkdir -p /opt/zig; \
    tar -xf /tmp/zig.tar.xz --strip-components=1 -C /opt/zig; \
    rm -f /tmp/zig.tar.xz
ENV PATH="/opt/zig:${PATH}"

WORKDIR /src/hybridafd
# Explicit source-only COPY (never COPY . . so local weights/config/secrets are never baked into build context)
COPY VERSION ./VERSION
COPY build.zig ./build.zig
COPY build.zig.zon ./build.zig.zon
COPY proto/ ./proto/
COPY cuda/ ./cuda/
COPY coordinators/ ./coordinators/
COPY metal/ ./metal/
COPY patches/ ./patches/
COPY planner/ ./planner/
COPY scripts/ ./scripts/
COPY third_party/TENSORFOLD_PIN ./third_party/TENSORFOLD_PIN
COPY third_party/tensorfold/ ./third_party/tensorfold/

RUN set -eux; \
    EXPECTED_SHA="$(tr -d '[:space:]' < /src/hybridafd/third_party/TENSORFOLD_PIN)"; \
    if [ -z "${TENSORFOLD_SHA}" ] || [ "${TENSORFOLD_SHA}" != "${EXPECTED_SHA}" ]; then \
      echo "ERROR: build-arg TENSORFOLD_SHA ('${TENSORFOLD_SHA}') must equal third_party/TENSORFOLD_PIN (${EXPECTED_SHA})" >&2; \
      exit 1; \
    fi
ENV HYBRIDAFD_TENSORFOLD_SHA="${TENSORFOLD_SHA}"

RUN set -eux; \
    SM="${CUDA_SM_ARCH}"; \
    if [ "${SM}" = "auto" ]; then \
      case "$(uname -m)" in \
        aarch64|arm64) SM="sm_121a" ;; \
        *) SM="sm_120a" ;; \
      esac; \
    fi; \
    HYBRIDAFD_RELEASE_BUILD=1 bash /src/hybridafd/scripts/build_cuda.sh --arch "${SM}" --target all --cpu baseline --out /opt/hybridafd; \
    rm -rf /src/hybridafd/.build

FROM ${CUDA_RUNTIME_IMAGE} AS runtime
LABEL org.opencontainers.image.title="HybridAFD CUDA Coordinator" \
      org.opencontainers.image.description="Attention-FFN Disaggregation CUDA coordinator for NVIDIA Blackwell (sm_120 RTX & sm_121 DGX Spark)" \
      org.opencontainers.image.source="https://github.com/swbiggart/HybridAFD" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends --allow-change-held-packages \
    ca-certificates ethtool iproute2 libnccl2 libzstd1 numactl python3 zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/hybridafd /opt/hybridafd
COPY VERSION LICENSE NOTICE THIRD_PARTY_NOTICES.md /opt/hybridafd/
COPY third_party/tensorfold/THIRD_PARTY_NOTICES.md /opt/hybridafd/licenses/tensorfold/THIRD_PARTY_NOTICES.md
COPY third_party/tensorfold/LICENSES/ /opt/hybridafd/licenses/tensorfold/LICENSES/
COPY cli/ /opt/hybridafd/cli/
COPY packages/ /opt/hybridafd/packages/
COPY models/ /opt/hybridafd/models/
COPY tuning/ /opt/hybridafd/tuning/
COPY benchmarks/ /opt/hybridafd/benchmarks/
COPY slicer/ /opt/hybridafd/slicer/
COPY planner/ /opt/hybridafd/planner/
COPY tools/ /opt/hybridafd/tools/
COPY hybridafd /opt/hybridafd/hybridafd
COPY docker/entrypoint.sh /opt/hybridafd/entrypoint.sh
RUN chmod +x /opt/hybridafd/hybridafd /opt/hybridafd/entrypoint.sh

ENV LD_LIBRARY_PATH="/opt/hybridafd/lib:${LD_LIBRARY_PATH}"
ENV PATH="/opt/hybridafd/bin:${PATH}"

EXPOSE 28130
ENTRYPOINT ["/opt/hybridafd/entrypoint.sh"]
