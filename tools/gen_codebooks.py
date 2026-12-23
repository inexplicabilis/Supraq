#!/usr/bin/env python3
"""
Supraq v2.5 Codebook Generator
------------------------------
Generates mathematically optimal vector quantization codebooks for i.i.d. N(0, I)
(post-FWHT-256 weight distribution):
  1. SQ4_CB16[16][4]  : 4D antipodal VQ (5 bits/4w = 1.250 bpw payload, SNR ~5.90 dB)
  2. SQ4_CB32[32][4]  : 4D antipodal VQ (6 bits/4w = 1.500 bpw payload, SNR ~7.35 dB)
  3. SQ4_CB64[64][4]  : 4D antipodal VQ (7 bits/4w = 1.750 bpw payload, SNR ~8.74 dB)
  4. SQ8_RVQ1[32][8] + SQ8_RVQ2[16][8] : Jointly trained 2-stage 8D Residual VQ
                        (11 bits/8w = 1.375 bpw payload, beam-4 SNR ~6.65 dB)
  5. SQ2_CENTROIDS[4] & SQ3_CENTROIDS[8] : Gaussian Lloyd-Max scalar centroids

Outputs:
  - include/sq_codebook.h
  - src/sq_codebook.c
"""

import math
import os
import numpy as np


def train_4d_antipodal(K, n_samples=250000, n_iters=45, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 4)).astype(np.float32)
    # K-means++ like initialization from Gaussian samples
    C = rng.standard_normal((K, 4)).astype(np.float32) * 0.90
    for i in range(K):
        if C[i, np.argmax(np.abs(C[i]))] < 0:
            C[i] = -C[i]

    for it in range(n_iters):
        n2 = np.sum(C * C, axis=1)
        dots = X @ C.T
        best_k = np.argmin(n2[None, :] - 2.0 * np.abs(dots), axis=1)
        best_d = dots[np.arange(n_samples), best_k]
        signs = np.where(best_d >= 0.0, 1.0, -1.0).astype(np.float32)

        sums = np.zeros((K, 4), dtype=np.float64)
        cnts = np.zeros(K, dtype=np.int64)
        np.add.at(sums, best_k, X * signs[:, None])
        np.add.at(cnts, best_k, 1)

        for k in range(K):
            if cnts[k] > 0:
                C[k] = (sums[k] / cnts[k]).astype(np.float32)
            else:
                big = int(np.argmax(cnts))
                C[k] = C[big] + rng.standard_normal(4).astype(np.float32) * 0.15

    order = np.argsort(np.linalg.norm(C, axis=1))
    C = C[order]

    # Validation
    Xv = rng.standard_normal((80000, 4)).astype(np.float32)
    n2 = np.sum(C * C, axis=1)
    dots = Xv @ C.T
    best_k = np.argmin(n2[None, :] - 2.0 * np.abs(dots), axis=1)
    best_d = dots[np.arange(len(Xv)), best_k]
    signs = np.where(best_d >= 0.0, 1.0, -1.0).astype(np.float32)
    rec = C[best_k] * signs[:, None]
    mse = float(np.mean((Xv - rec) ** 2))
    cos = float(np.sum(Xv * rec) / (np.linalg.norm(Xv) * np.linalg.norm(rec)))
    print(f"4D CB K={K:2d} (eff {2*K:3d}): MSE={mse:.5f}  SNR={10*math.log10(1/mse):.2f} dB  Cos={cos:.5f}")
    return C


def train_8d_rvq(K1=32, K2=16, n_samples=160000, n_iters=40, seed=77):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 8)).astype(np.float32)
    C1 = rng.standard_normal((K1, 8)).astype(np.float32) * 0.85
    C2 = rng.standard_normal((K2, 8)).astype(np.float32) * 0.45

    for it in range(n_iters):
        n1 = np.sum(C1 * C1, axis=1)
        d1 = X @ C1.T
        k1 = np.argmin(n1[None, :] - 2.0 * np.abs(d1), axis=1)
        s1 = np.where(d1[np.arange(n_samples), k1] >= 0.0, 1.0, -1.0).astype(np.float32)
        R1 = X - C1[k1] * s1[:, None]

        n2 = np.sum(C2 * C2, axis=1)
        d2 = R1 @ C2.T
        k2 = np.argmin(n2[None, :] - 2.0 * np.abs(d2), axis=1)
        s2 = np.where(d2[np.arange(n_samples), k2] >= 0.0, 1.0, -1.0).astype(np.float32)

        # Joint alternating update: C1 against (X - s2*C2), C2 against (X - s1*C1)
        T1 = X - C2[k2] * s2[:, None]
        sums1 = np.zeros((K1, 8), dtype=np.float64)
        cnts1 = np.zeros(K1, dtype=np.int64)
        np.add.at(sums1, k1, T1 * s1[:, None])
        np.add.at(cnts1, k1, 1)
        for j in range(K1):
            if cnts1[j] > 0:
                C1[j] = (sums1[j] / cnts1[j]).astype(np.float32)

        T2 = X - C1[k1] * s1[:, None]
        sums2 = np.zeros((K2, 8), dtype=np.float64)
        cnts2 = np.zeros(K2, dtype=np.int64)
        np.add.at(sums2, k2, T2 * s2[:, None])
        np.add.at(cnts2, k2, 1)
        for j in range(K2):
            if cnts2[j] > 0:
                C2[j] = (sums2[j] / cnts2[j]).astype(np.float32)

    # Validate with beam-4 search
    Xv = rng.standard_normal((50000, 8)).astype(np.float32)
    n1 = np.sum(C1 * C1, axis=1)
    n2 = np.sum(C2 * C2, axis=1)
    d1 = Xv @ C1.T
    cost1 = n1[None, :] - 2.0 * np.abs(d1)
    top4 = np.argpartition(cost1, 4, axis=1)[:, :4]
    best_err = np.full(len(Xv), 1e30, dtype=np.float32)
    best_rec = np.zeros_like(Xv)
    for b in range(4):
        kb1 = top4[:, b]
        sb1 = np.where(d1[np.arange(len(Xv)), kb1] >= 0.0, 1.0, -1.0).astype(np.float32)
        v1 = C1[kb1] * sb1[:, None]
        res = Xv - v1
        d2 = res @ C2.T
        kb2 = np.argmin(n2[None, :] - 2.0 * np.abs(d2), axis=1)
        sb2 = np.where(d2[np.arange(len(Xv)), kb2] >= 0.0, 1.0, -1.0).astype(np.float32)
        rec = v1 + C2[kb2] * sb2[:, None]
        err = np.sum((Xv - rec) ** 2, axis=1)
        upd = err < best_err
        best_err[upd] = err[upd]
        best_rec[upd] = rec[upd]
    mse = float(np.mean((Xv - best_rec) ** 2))
    cos = float(np.sum(Xv * best_rec) / (np.linalg.norm(Xv) * np.linalg.norm(best_rec)))
    print(f"8D RVQ {K1}+{K2} beam4 (eff {4*K1*K2}): MSE={mse:.5f}  SNR={10*math.log10(1/mse):.2f} dB  Cos={cos:.5f}")
    return C1, C2


def write_files(cb4_16, cb4_32, cb4_64, rvq1, rvq2, root_dir):
    inc_path = os.path.join(root_dir, "include", "sq_codebook.h")
    src_path = os.path.join(root_dir, "src", "sq_codebook.c")

    header = """#ifndef SUPRAQ_CODEBOOK_H
#define SUPRAQ_CODEBOOK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Supraq v2.5 Optimal Vector & Scalar Quantization Codebooks
 * Trained on i.i.d. N(0, I) (exact post-FWHT-256 weight distribution).
 */

#define SQ4_CB16_SIZE  16
#define SQ4_CB32_SIZE  32
#define SQ4_CB64_SIZE  64
#define SQ8_RVQ1_SIZE  32
#define SQ8_RVQ2_SIZE  16

extern const float SQ4_CB16[SQ4_CB16_SIZE][4];
extern const float SQ4_CB16_NORM2[SQ4_CB16_SIZE];

extern const float SQ4_CB32[SQ4_CB32_SIZE][4];
extern const float SQ4_CB32_NORM2[SQ4_CB32_SIZE];

extern const float SQ4_CB64[SQ4_CB64_SIZE][4];
extern const float SQ4_CB64_NORM2[SQ4_CB64_SIZE];

extern const float SQ8_RVQ1[SQ8_RVQ1_SIZE][8];
extern const float SQ8_RVQ1_NORM2[SQ8_RVQ1_SIZE];

extern const float SQ8_RVQ2[SQ8_RVQ2_SIZE][8];
extern const float SQ8_RVQ2_NORM2[SQ8_RVQ2_SIZE];

/* Optimal 2-bit & 3-bit Gaussian Lloyd-Max centroids */
extern const float SQ2_CENTROIDS[4];
extern const float SQ3_CENTROIDS[8];
extern const float SQ3_THRESHOLDS[7];

#ifdef __cplusplus
}
#endif

#endif /* SUPRAQ_CODEBOOK_H */
"""
    with open(inc_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header)

    def fmt_table(name, arr):
        dim = arr.shape[1]
        lines = [f"const float {name}[{len(arr)}][{dim}] = {{"]
        for i, row in enumerate(arr):
            vals = ", ".join(f"{float(v):+.6f}f" for v in row)
            comma = "," if i + 1 < len(arr) else ""
            lines.append(f"    {{ {vals} }}{comma}")
        lines.append("};")
        lines.append("")
        n2 = np.sum(arr * arr, axis=1)
        lines.append(f"const float {name}_NORM2[{len(arr)}] = {{")
        for i in range(0, len(n2), 8):
            chunk = n2[i:i + 8]
            vals = ", ".join(f"{float(v):.6f}f" for v in chunk)
            comma = "," if i + 8 < len(n2) else ""
            lines.append(f"    {vals}{comma}")
        lines.append("};")
        return "\n".join(lines)

    src = [
        '#include "sq_codebook.h"',
        "",
        "const float SQ2_CENTROIDS[4] = {",
        "    -1.510418f, -0.452780f, +0.452780f, +1.510418f",
        "};",
        "",
        "const float SQ3_CENTROIDS[8] = {",
        "    -2.151946f, -1.343909f, -0.756005f, -0.245094f,",
        "    +0.245094f, +0.756005f, +1.343909f, +2.151946f",
        "};",
        "",
        "const float SQ3_THRESHOLDS[7] = {",
        "    -1.747928f, -1.049957f, -0.500550f, 0.000000f,",
        "    +0.500550f, +1.049957f, +1.747928f",
        "};",
        "",
        fmt_table("SQ4_CB16", cb4_16),
        "",
        fmt_table("SQ4_CB32", cb4_32),
        "",
        fmt_table("SQ4_CB64", cb4_64),
        "",
        fmt_table("SQ8_RVQ1", rvq1),
        "",
        fmt_table("SQ8_RVQ2", rvq2),
        "",
    ]
    with open(src_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(src))
    print(f"Wrote {inc_path} and {src_path}")


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("Training Supraq v2.5 4D VQ & 8D RVQ codebooks...")
    c16 = train_4d_antipodal(16, seed=11)
    c32 = train_4d_antipodal(32, seed=22)
    c64 = train_4d_antipodal(64, seed=33)
    r1, r2 = train_8d_rvq(32, 16, seed=44)
    write_files(c16, c32, c64, r1, r2, root)
