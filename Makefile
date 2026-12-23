CC      ?= gcc
CFLAGS  ?= -std=c11 -O3 -march=native -ffast-math -Wall -Wextra -Wno-unused-function -Iinclude
LDFLAGS ?= -lm

ifeq ($(OS),Windows_NT)
  TARGET := supraq.exe
else
  TARGET := supraq
  LDFLAGS += -lpthread
endif

SRCS := src/main.c \
        src/sq_math.c \
        src/sq_codebook.c \
        src/sq_quant.c \
        src/gguf.c \
        src/tokenizer.c \
        src/llm.c \
        src/selftest.c

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

test: $(TARGET)
	./$(TARGET) selftest

clean:
	rm -f $(TARGET) supraq supraq.exe *.o

.PHONY: all test clean
