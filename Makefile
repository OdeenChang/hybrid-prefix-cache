CXX = g++
CXXFLAGS = -O3 -std=c++20 -Wall
PY = /home/odeen/01-projects/zhike/.venv-ft/bin/python

.PHONY: all verify milp bench crn figures paper clean

all: verify milp bench crn paper

verify: src/verify_theorems.cpp
	$(CXX) $(CXXFLAGS) src/verify_theorems.cpp -o verify_theorems
	./verify_theorems | tee results/theorems_verified.txt

milp: scripts/exact_milp_verify.py
	$(PY) scripts/exact_milp_verify.py | tee results/milp_verified.txt

bench: src/hybrid_full_benchmark.cpp src/stride_sweep.cpp
	$(CXX) $(CXXFLAGS) -fopenmp src/hybrid_full_benchmark.cpp -lzstd -o hybrid_full_benchmark
	$(CXX) $(CXXFLAGS) src/stride_sweep.cpp -lzstd -o stride_sweep
	./stride_sweep
	./hybrid_full_benchmark mooncake
	./hybrid_full_benchmark freeinference
	./hybrid_full_benchmark chutes

crn: src/closed_loop_hybrid_crn.cpp
	$(CXX) $(CXXFLAGS) src/closed_loop_hybrid_crn.cpp -o closed_loop_hybrid_crn
	./closed_loop_hybrid_crn | tee results/closed_loop_summary.txt

figures: scripts/make_figures.py
	$(PY) scripts/make_figures.py

paper: scripts/finalize_paper.py paper/main.tex
	$(PY) scripts/finalize_paper.py
