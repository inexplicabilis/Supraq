# Supraq Build Script for Windows (GCC / MinGW-w64 UCRT64)
$ErrorActionPreference = "Stop"

$CC = "gcc"
$CFLAGS = @(
    "-std=c11",
    "-O3",
    "-march=native",
    "-ffast-math",
    "-Wall",
    "-Wextra",
    "-Wno-unused-function",
    "-Iinclude"
)

$SRCS = @(
    "src/main.c",
    "src/sq_math.c",
    "src/sq_codebook.c",
    "src/sq_quant.c",
    "src/gguf.c",
    "src/tokenizer.c",
    "src/llm.c",
    "src/selftest.c"
)

Write-Host "[Supraq] Building supraq.exe with GCC (-O3 -march=native AVX2/FMA)..." -ForegroundColor Cyan
& $CC @CFLAGS @SRCS -o supraq.exe -lm
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}
Write-Host "[Supraq] Build succeeded: .\supraq.exe" -ForegroundColor Green
