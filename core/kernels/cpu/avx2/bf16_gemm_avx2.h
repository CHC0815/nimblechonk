// bf16_gemm_avx2.h — Portable x86-64-v3 (AVX2 + FMA) BF16 GEMM & attention dot kernels for CPU vision.
#pragma once

#include "common/base.h"

namespace nc::cpu::avx2 {

void f32_to_bf16(const f32* src, u16* dst, size_t n);

void bf16_gemm_tile(const u16* X, const u16* W, f32* Y, int N, int K,
                    int m0, int m1, int n0, int n1, bool accum);

f32 dot_f32(const f32* a, const f32* b, int n);
void axpy_f32(f32* acc, f32 alpha, f32 p, const f32* v, int n);
void add_scaled_f32(f32* acc, f32 p, const f32* v, int n);
f32 softmax_inplace_f32(f32* scores, int n, f32 max_val);

} // namespace nc::cpu::avx2
