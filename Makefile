CC ?= gcc
BUILD_DIR := build
SRC := src/stream.c
BIN := $(BUILD_DIR)/stream

STREAM_ARRAY_SIZE ?= 100000000
NTIMES ?= 20
CFLAGS_BASE := -O3 -fopenmp -DSTREAM_ARRAY_SIZE=$(STREAM_ARRAY_SIZE) -DNTIMES=$(NTIMES)

ARCH := $(shell uname -m)

ifeq ($(ARCH),x86_64)
    CFLAGS_ARCH ?= -march=native
else
    CFLAGS_ARCH ?= -mcpu=native
endif

.PHONY: all clean info

all: $(BIN)

$(BIN): $(SRC)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS_BASE) $(CFLAGS_ARCH) $(SRC) -o $(BIN) -lm

info:
	@echo "ARCH=$(ARCH)"
	@echo "CC=$(CC)"
	@echo "STREAM_ARRAY_SIZE=$(STREAM_ARRAY_SIZE)"
	@echo "NTIMES=$(NTIMES)"
	@echo "CFLAGS=$(CFLAGS_BASE) $(CFLAGS_ARCH)"

clean:
	rm -rf $(BUILD_DIR)
