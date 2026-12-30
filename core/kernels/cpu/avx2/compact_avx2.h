// compact_avx2.h - the 256-bit kernel of the compact expert record (compact.h) for processors without AVX-512.
// One implementation (compact_avx2.inl) compiled twice: here for x86-64-v3 (vpmaddubsw + vpmaddwd) and in ../avxvnni/ with
// AVX-VNNI (vpdpbusd ymm). Both give the bits of the AVX-512 kernel, in the default and in the NC_EXACT_W1=1 arithmetic.
#pragma once
#include "compact.h"
#include "expert_kernel.h"

namespace nc::cx::avx2 {

// The AltKernel of ek::Pool (expert_kernel.h) for compact records.
const ek::AltKernel* alt_kernel();
// memcpy with streaming stores (plain ones when dst is not 32-byte aligned): the copy leaves nothing in the caches.
void copy_nt(u8* dst, const u8* src, size_t n);

} // namespace nc::cx::avx2
