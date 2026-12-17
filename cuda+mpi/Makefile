NVCC       ?= nvcc
MPICXX     ?= mpicxx
ARCH       ?= sm_86
NVCCFLAGS  := -O3 -arch=$(ARCH) -ccbin $(MPICXX)

ifeq ($(CUDA_AWARE),1)
NVCCFLAGS  += -DCUDA_AWARE_MPI
endif

poisson_mpi_cuda: poisson_approx_parallel_mpi_cuda.cpp
	$(NVCC) -x cu $(NVCCFLAGS) $< -o $@
clean:
	rm -f poisson_mpi_cuda
.PHONY: clean
