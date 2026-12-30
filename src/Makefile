CXX = /usr/bin/g++
CXXFLAGS = -O3 -std=c++17 -fopenmp -march=native -fno-math-errno -fno-trapping-math -funroll-loops -Wall -Wextra -Wno-unused-result -static-libstdc++ -static-libgcc

all: solver

solver: solver.cpp
	$(CXX) $(CXXFLAGS) -o solver solver.cpp -lm

clean:
	rm -f solver
