# Mixed-Precision Inference with Row-Wise Scaling
# Complete single-file implementation

NVCC = nvcc
NVCC_FLAGS = -O3 -arch=sm_75
LIBS = -lcurand

# Build executable
simple_mixed_precision: simple_mixed_precision.cu
	$(NVCC) $(NVCC_FLAGS) -o simple_mixed_precision simple_mixed_precision.cu $(LIBS)

# Run benchmark
run: simple_mixed_precision
	./simple_mixed_precision

# Generate visualization
plot: run
	python plot_results.py

# Complete pipeline
all: plot

# Clean up
clean:
	rm -f simple_mixed_precision simple_mixed_precision.exe results.csv *.png *.pdf

.PHONY: run plot all clean