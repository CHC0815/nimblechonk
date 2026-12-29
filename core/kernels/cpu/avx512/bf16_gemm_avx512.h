// bf16_gemm_avx512.h — Hardware AVX-512 BF16 (vdpbf16ps) GEMM & attention dot kernels for CPU vision.
#pragma once

#include "common/base.h"

namespace nc::cpu::avx512 {

// Converts n floats to BF16 (RNE) using vcvtne2ps2bf16.
void f32_to_bf16(const f32* src, u16* dst, size_t n);

// Computes Y[m, n] = (accum ? Y[m, n] : 0) + dot(X[m, :], W[n, :]) for m in [m0, m1), n in [n0, n1).
// X is [M, K] BF16 row-major, W is [N, K] BF16 row-major, Y is [M, N] FP32 row-major.
void bf16_gemm_tile(const u16* X, const u16* W, f32* Y, int N, int K,
                    int m0, int m1, int n0, int n1, bool accum);

// FP32 vector dot product, weighted axpy, and fast AVX-512 softmax for CPU ViT attention.
f32 dot_f32(const f32* a, const f32* b, int n);
void axpy_f32(f32* acc, f32 alpha, f32 p, const f32* v, int n);
void add_scaled_f32(f32* acc, f32 p, const f32* v, int n);
f32 softmax_inplace_f32(f32* scores, int n, f32 max_val);

} // namespace nc::cpu::avx512
