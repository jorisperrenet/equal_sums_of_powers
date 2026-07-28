NVCC ?= nvcc

CPPFLAGS ?=
NVCCFLAGS ?= -O3 -std=c++17
LDFLAGS ?=
LDLIBS ?=

OPENMP_FLAG ?= -fopenmp
SEARCH_744_CPPFLAGS ?= -DLARGE_B_OPT -DCHEAP_FINGERPRINT

TARGETS := search_514_radius search_744_radius search_8888_8884

.PHONY: all clean

all: $(TARGETS)

search_514_radius: search_514_radius.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -Xcompiler=$(OPENMP_FLAG) $(LDFLAGS) $< $(LDLIBS) -o $@

search_744_radius: search_744_radius.cu
	$(NVCC) $(CPPFLAGS) $(SEARCH_744_CPPFLAGS) $(NVCCFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

search_8888_8884: search_8888_8884.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=native $(LDFLAGS) $< $(LDLIBS) -o $@

clean:
	$(RM) $(TARGETS)
