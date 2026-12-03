// SPDX-License-Identifier: Apache-2.0
// Fast (<80ms) CUDA P2P & architecture probe for admission_planner_v1.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess) {
        printf("{\"error\":\"cudaGetDeviceCount_failed\"}\n");
        return 1;
    }
    printf("{\"gpu_count\":%d,\"gpus\":[", ndev);
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, i);
        cudaSetDevice(i);
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        printf("%s{\"index\":%d,\"name\":\"%s\",\"major\":%d,\"minor\":%d,\"total_bytes\":%zu,\"free_bytes\":%zu,\"pci_bus_id\":\"%04x:%02x:%02x.0\"}",
               i ? "," : "", i, p.name, p.major, p.minor, tot_b, free_b, p.pciDomainID, p.pciBusID, p.pciDeviceID);
    }
    bool p2p_ok = false;
    double p2p_gb_s = 0.0;
    if (ndev >= 2) {
        int c01 = 0, c10 = 0;
        cudaDeviceCanAccessPeer(&c01, 0, 1);
        cudaDeviceCanAccessPeer(&c10, 1, 0);
        p2p_ok = (c01 != 0 && c10 != 0);
        if (p2p_ok) {
            cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0); cudaGetLastError();
            cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0); cudaGetLastError();
            const size_t sz = 32ULL << 20; // 32 MiB
            void *d0 = nullptr, *d1 = nullptr;
            cudaSetDevice(0); cudaMalloc(&d0, sz);
            cudaSetDevice(1); cudaMalloc(&d1, sz);
            cudaSetDevice(0);
            cudaMemcpyPeer(d1, 1, d0, 0, sz);
            cudaDeviceSynchronize();
            auto t0 = std::chrono::steady_clock::now();
            const int iters = 6;
            for (int k = 0; k < iters; ++k) cudaMemcpyPeer(d1, 1, d0, 0, sz);
            cudaDeviceSynchronize();
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (dt > 0.0) p2p_gb_s = (double(sz) * iters) / dt / 1e9;
            cudaSetDevice(0); cudaFree(d0);
            cudaSetDevice(1); cudaFree(d1);
        }
    }
    printf("],\"p2p_supported\":%s,\"p2p_unidir_gb_s\":%.2f}\n", p2p_ok ? "true" : "false", p2p_gb_s);
    return 0;
}
