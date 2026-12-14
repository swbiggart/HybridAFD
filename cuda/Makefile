# SPDX-License-Identifier: Apache-2.0
# HybridAFD RTX CUDA Master (NVIDIA Blackwell sm_120a / sm_121a)
NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= sm_120a
CUDA_COMPUTE_ARCH ?= $(patsubst sm_%,compute_%,$(CUDA_ARCH))
BUILD_DIR ?= ../.build/cuda

CXXFLAGS := -O3 -std=c++17 -gencode=arch=$(CUDA_COMPUTE_ARCH),code=$(CUDA_ARCH) -I../proto -I.
LIBS := -lcudart -lcublas -lnccl -lpthread

.PHONY: all lib tune tune-bin test-tuning test-fp8-wire test-segment-graph clean

all: lib

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

../.build/bin:
	mkdir -p ../.build/bin

lib: $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) -Xcompiler -fPIC -shared hybrid_afd_engine.cu -o $(BUILD_DIR)/libdsv41_hybrid_afd.so $(LIBS)

tune-bin: ../.build/bin
	$(NVCC) $(CXXFLAGS) tune_kernels.cu -o ../.build/bin/hybridafd-tune-cuda -lcudart -lpthread

tune: tune-bin
	(cd .. && ./.build/bin/hybridafd-tune-cuda $(TUNE_ARGS))

test-tuning: $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -I. test_tuning_table.cpp -o $(BUILD_DIR)/test_tuning_table
	(cd .. && ./cuda/$(BUILD_DIR)/test_tuning_table)

test-fp8-wire: $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -I../proto -I. test_fp8_wire.cpp -o $(BUILD_DIR)/test_fp8_wire -lpthread
	$(BUILD_DIR)/test_fp8_wire

test-segment-graph: $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -I. test_segment_graph.cpp -o $(BUILD_DIR)/test_segment_graph
	$(BUILD_DIR)/test_segment_graph

ifneq ($(wildcard test_prefix_cache.cpp),)
.PHONY: test-prefix-cache
test-prefix-cache: $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -I. test_prefix_cache.cpp -o $(BUILD_DIR)/test_prefix_cache
	$(BUILD_DIR)/test_prefix_cache
endif

ifneq ($(wildcard test_engram_nvme.cpp),)
.PHONY: test-engram-nvme
test-engram-nvme: $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -I. test_engram_nvme.cpp -o $(BUILD_DIR)/test_engram_nvme -lpthread
	$(BUILD_DIR)/test_engram_nvme
endif

clean:
	rm -rf $(BUILD_DIR)
