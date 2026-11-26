.DEFAULT_GOAL := all
# Keep native arithmetic flags for compatibility with the original engine.
CC = gcc
CFLAGS = -Ofast -march=native -mtune=native -fopenmp -funroll-loops -flto
LDFLAGS = -lm
PYTHON ?= python3

ENGINE_HEADERS = engine_tokenizer.h engine_checks.h engine_generate.h engine_chat.h engine_cli.h

all: run runq

run runq: %: %.c $(ENGINE_HEADERS) Makefile
	@set -eu; tmp=$$(mktemp "$@.build.XXXXXX"); trap 'rm -f "$$tmp"' EXIT; \
		$(CC) $(CPPFLAGS) $(CFLAGS) -o "$$tmp" $< $(LDFLAGS); \
		chmod 755 "$$tmp"; mv -f "$$tmp" "$@"

work/test-run: tests/engine_unit.c run.c $(ENGINE_HEADERS)
	mkdir -p work
	$(CC) $(CPPFLAGS) $(CFLAGS) -DENGINE_SOURCE='"../run.c"' -o $@ $< $(LDFLAGS)

work/test-runq: tests/engine_unit.c runq.c $(ENGINE_HEADERS)
	mkdir -p work
	$(CC) $(CPPFLAGS) $(CFLAGS) -DQUANTIZED -DENGINE_SOURCE='"../runq.c"' -o $@ $< $(LDFLAGS)

test-c: work/test-run work/test-runq
	OMP_NUM_THREADS=2 ./work/test-run
	OMP_NUM_THREADS=2 ./work/test-runq

test-inference: all test-c
	PYTHONPATH=tests OMP_NUM_THREADS=2 $(PYTHON) -m unittest -q test_cli test_conversation test_http test_token_prompt test_webui

test: all test-c
	OMP_NUM_THREADS=2 $(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v

# Alternate binaries: do not replace the tuned executables.
portable:
	$(CC) -O3 -fopenmp -o run-portable run.c -lm
	$(CC) -O3 -fopenmp -o runq-portable runq.c -lm

sanitize:
	mkdir -p work
	$(CC) -O1 -g -march=native -fsanitize=address,undefined,float-cast-overflow -fno-omit-frame-pointer -DENGINE_SOURCE='"../run.c"' -o work/asan-run tests/engine_unit.c -lm
	$(CC) -O1 -g -march=native -fsanitize=address,undefined,float-cast-overflow -fno-omit-frame-pointer -DQUANTIZED -DENGINE_SOURCE='"../runq.c"' -o work/asan-runq tests/engine_unit.c -lm
	./work/asan-run
	./work/asan-runq

clean:
	rm -f run runq run-portable runq-portable work/test-run work/test-runq work/asan-run work/asan-runq

models:
	./scripts/baixar_modelos.sh

.PHONY: all clean test test-c test-inference portable sanitize models
