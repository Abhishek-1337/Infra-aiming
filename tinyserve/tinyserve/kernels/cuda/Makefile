# Build the module 09 CUDA examples. Needs nvcc (CUDA toolkit); on Colab/Kaggle it's preinstalled.
#   make            # build both
#   make run        # run both with default sizes
# Set ARCH for your GPU to skip JIT compilation, e.g. ARCH=sm_75 (T4), sm_80 (A100), sm_89 (L4/4090), sm_90 (H100).
NVCC ?= nvcc
ARCH ?=
FLAGS = -O3 $(if $(ARCH),-arch=$(ARCH),)

all: vector_add matmul

vector_add: vector_add.cu
	$(NVCC) $(FLAGS) -o $@ $<

matmul: matmul.cu
	$(NVCC) $(FLAGS) -o $@ $< -lcublas

run: all
	./vector_add
	./matmul 2048

clean:
	rm -f vector_add matmul
