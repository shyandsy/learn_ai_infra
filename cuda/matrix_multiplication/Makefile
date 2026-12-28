NVCC    ?= nvcc
NVFLAGS ?= -O3 -std=c++17 -lineinfo -arch=sm_89  # -lineinfo: source lines in profiler; never -G for perf
KERNEL  ?= naive
SRC     := main.cu ../common/bench.cu kernels/$(KERNEL).cu
BIN     := build/$(KERNEL)

# nsys stats reports (override: make ... nsys REPORTS=cuda_gpu_kern_sum)
REPORTS ?= cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum

# ncu: profiler binary (use NCU="sudo ncu" if ERR_NVGPUCTRPERM) and sections to collect
NCU      ?= ncu
SECTIONS ?= --section SpeedOfLight --section WarpStateStats --section Occupancy

# Build the selected kernel -> build/<KERNEL>
$(BIN): $(SRC)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(SRC) -o $@ -lcublas

# Build + profile + print the selected stats tables (timeline / kernel time)
nsys: $(BIN)
	@nsys profile -o $(BIN) --force-overwrite true \
	   --capture-range=cudaProfilerApi ./$(BIN) 2>/dev/null
	@nsys stats --force-export=true --report $(REPORTS) $(BIN).nsys-rep 2>/dev/null \
	  | grep -vE '^Processing'

# Build + profile with Nsight Compute (per-kernel counters: find the bottleneck)
#   --profile-from-start off : only profile kernels inside cudaProfilerStart/Stop
#                              (= solve; cuBLAS reference runs after Stop, excluded)
#   -c 1                     : profile only the first launch (warmup+iters = 4 total)
# NOTE: ncu replays the kernel -> slow; use a small matrix (e.g. test(4096,...)) for ncu.
ncu: $(BIN)
	$(NCU) $(SECTIONS) --profile-from-start off -c 1 ./$(BIN)

# Full counter set -> saved report (open with: ncu --import build/<KERNEL>_ncu.ncu-rep)
ncu-report: $(BIN)
	$(NCU) --set full --profile-from-start off -c 1 -f -o $(BIN)_ncu ./$(BIN)

clean:
	rm -rf build

.PHONY: nsys ncu ncu-report clean