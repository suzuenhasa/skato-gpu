CUDA_HOME ?= /usr/local/cuda-11.8
NVCC      := $(CUDA_HOME)/bin/nvcc
CXX       := g++

SM ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | tr -d ' ')
ifeq ($(SM),)
  SM := 75
endif

CXXFLAGS  := -O3 -std=c++17 -march=native -pthread -Wall -Wextra -Wno-unused-parameter
NVCCFLAGS := -O3 -std=c++17 -arch=sm_$(SM) --use_fast_math -Xcompiler "-O3 -pthread -Wall -Wno-unused-parameter"
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lz -lpthread

TARGET    := skato-gpu
BUILD     := build

OBJS := $(BUILD)/geno_io.o $(BUILD)/stats_math.o $(BUILD)/skato_gpu_engine.o $(BUILD)/main.o

.PHONY: all clean

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/geno_io.o: src/geno_io.cpp src/geno_io.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/stats_math.o: src/stats_math.cpp src/stats_math.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/skato_gpu_engine.o: src/skato_gpu_engine.cu src/skato_gpu_engine.cuh src/geno_io.hpp src/stats_math.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.cu src/geno_io.hpp src/stats_math.hpp src/skato_gpu_engine.cuh src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) -arch=sm_$(SM) $(OBJS) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD) $(TARGET)
