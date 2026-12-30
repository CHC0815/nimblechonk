// cpudispatch.h — runtime x86-64 CPUID + XCR0 dispatch between the AVX-512, AVX-VNNI and AVX2 kernels.
//
// Portable across Windows and Linux x86-64 (no OS headers).
// Environment override: NC_CPU_KERNEL=auto|avx512|avxvnni|avx2 (default auto: the first of that order the processor has).
// A kernel the processor does not have is never selected: such a request falls through to the next one in the order.
#pragma once

namespace nc {

// True iff CPUID reports AVX-512 F, BW, VL, VBMI and VNNI AND the OS enabled AVX + AVX-512 state in XCR0.
bool cpu_has_avx512();

// True iff cpu_has_avx512() AND CPUID leaf 7 subleaf 1 reports AVX512_BF16 (Zen 4/5, Sapphire Rapids+).
bool cpu_has_avx512_bf16();

// True iff CPUID reports AVX2, FMA, BMI2 and AVX-VNNI (the VEX-encoded 256-bit vpdpbusd: Alder Lake+, Zen 5) AND the OS
// enabled AVX state in XCR0.
bool cpu_has_avxvnni();

// The kernel to run, after NC_CPU_KERNEL: at most one of the two is true; neither means AVX2.
bool cpu_use_avx512();
bool cpu_use_avxvnni();

// True iff the runtime should use hardware AVX-512 BF16 (vdpbf16ps) kernels.
bool cpu_use_avx512_bf16();

// "AVX-512", "AVX-VNNI" or "AVX2" according to the above.
const char* cpu_kernel_name();

// Re-reads NC_CPU_KERNEL and updates the cached dispatch state (for tests).
void cpu_refresh_dispatch();

} // namespace nc
