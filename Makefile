SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra
PY ?= /home/odeen/01-projects/zhike/.venv-ft/bin/python
DATA_DIR ?= /home/odeen/01-projects/prefix-cache-theory/data

export DATA_DIR

.PHONY: all verify milp bench ablation crn figures paper clean

all: verify milp bench ablation crn figures paper

verify: src/verify_theorems.cpp
	$(CXX) $(CXXFLAGS) src/verify_theorems.cpp -o verify_theorems
	./verify_theorems | tee results/theorems_verified.txt

milp: scripts/exact_milp_verify.py
	$(PY) scripts/exact_milp_verify.py | tee results/milp_verified.txt

bench: src/hybrid_full_benchmark.cpp
	$(CXX) $(CXXFLAGS) -fopenmp src/hybrid_full_benchmark.cpp -lzstd -o hybrid_full_benchmark
	./hybrid_full_benchmark selftest
	./hybrid_full_benchmark stride_sweep
	./hybrid_full_benchmark mooncake
	./hybrid_full_benchmark freeinference
	./hybrid_full_benchmark chutes

ablation: src/hybrid_full_benchmark.cpp
	$(CXX) $(CXXFLAGS) -fopenmp src/hybrid_full_benchmark.cpp -lzstd -o hybrid_full_benchmark
	./hybrid_full_benchmark sensitivity

crn: src/closed_loop_hybrid_crn.cpp scripts/verify_closed_loop_csv.py
	$(CXX) $(CXXFLAGS) src/closed_loop_hybrid_crn.cpp -o closed_loop_hybrid_crn
	./closed_loop_hybrid_crn | tee results/closed_loop_summary.txt
	$(PY) scripts/verify_closed_loop_csv.py

figures: scripts/make_figures.py
	$(PY) scripts/make_figures.py

paper: scripts/finalize_paper.py paper/main.tex
	$(PY) scripts/finalize_paper.py

clean:
	rm -f verify_theorems hybrid_full_benchmark stride_sweep closed_loop_hybrid_crn
