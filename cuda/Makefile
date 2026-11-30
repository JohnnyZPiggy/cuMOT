NVCC ?= nvcc
GENCODE = -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89
libcumot.so: cumot.cu cumot.h
	$(NVCC) -O3 -shared -Xcompiler -fPIC $(GENCODE) cumot.cu -o $@
