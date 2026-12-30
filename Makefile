UNAME_S := $(shell uname -s)
CXXFLAGS := -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-parameter -pthread

ifeq ($(UNAME_S),Darwin)
  CXX ?= clang++
  CXXFLAGS += -DACCELERATE_NEW_LAPACK -DUSE_ACCELERATE
  LDFLAGS += -framework Accelerate -pthread
else
  # Linux x86_64 (GCC + OpenBLAS/LAPACK or MKL)
  CXX ?= g++
  CXXFLAGS += -march=native
  BLAS_LIBS ?= -lopenblas -llapack -lm
  LDFLAGS += $(BLAS_LIBS) -pthread
endif

TARGET := magma-cache
SRCS := src/main.cpp
HDRS := $(wildcard src/*.hpp)

.PHONY: all clean test

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) -Isrc $(SRCS) -o $(TARGET) $(LDFLAGS)

test: tests/test_math
	./tests/test_math

tests/test_math: tests/test_math.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -Isrc tests/test_math.cpp -o tests/test_math $(LDFLAGS)

clean:
	rm -f $(TARGET) tests/test_math
