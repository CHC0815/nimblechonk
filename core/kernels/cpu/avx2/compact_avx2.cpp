// compact_avx2.cpp - see compact_avx2.h. Its own translation unit, compiled with -march=x86-64-v3.
#include "compact_avx2.h"
#include "compact_avx2.inl"

namespace nc::cx::avx2 {

const ek::AltKernel* alt_kernel() { return &ALT_KERNEL; }

void copy_nt(u8* dst, const u8* src, size_t n) {
    if ((uintptr_t)dst & 31) { memcpy(dst, src, n); return; }
    size_t i = 0;
    for (; i + 32 <= n; i += 32) _mm256_stream_si256((__m256i*)(dst + i), _mm256_loadu_si256((const __m256i*)(src + i)));
    _mm_sfence();
    memcpy(dst + i, src + i, n - i);
}

} // namespace nc::cx::avx2
