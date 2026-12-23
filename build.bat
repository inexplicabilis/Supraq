@echo off
echo [Supraq] Building supraq.exe with GCC (-O3 -march=native AVX2/FMA)...
gcc -std=c11 -O3 -march=native -ffast-math -Wall -Wextra -Wno-unused-function -Iinclude ^
    src/main.c src/sq_math.c src/sq_codebook.c src/sq_quant.c ^
    src/gguf.c src/tokenizer.c src/llm.c src/selftest.c ^
    -o supraq.exe -lm
if %ERRORLEVEL% NEQ 0 (
    echo [Supraq] Build failed!
    exit /b %ERRORLEVEL%
)
echo [Supraq] Build succeeded: supraq.exe
