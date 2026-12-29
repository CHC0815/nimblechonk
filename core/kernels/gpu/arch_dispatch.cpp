// arch_dispatch.cpp — Runtime GPU architecture dispatcher.
#include "arch_dispatch.h"
#include "cuda.h"
#include "blackwell/blackwell_kernels.h"
#include "ada/ada_kernels.h"
#include "ampere/ampere_kernels.h"

#include <cstdio>

namespace nc::gpu {

namespace {

template <class P>
GpuKernelProfile make_profile(GpuArch a, int sm) {
    GpuKernelProfile p;
    p.arch = a;
    p.name = P::kName;
    p.sm = sm;
    p.has_tc_bf16 = P::kHasTcBf16;
    p.has_hw_e4m3 = P::kHasHwE4M3;
    p.has_l2_evict_first = P::kHasL2EvictFirst;
    p.has_nvfp4 = P::kHasNvfp4;
    p.gemm_tc_bm_large = P::kGemmTcBmLarge;
    p.gemm_tc_bm_small = P::kGemmTcBmSmall;
    p.pexp_tc_default = P::kPexpTcDefault;
    p.nvrtc_defines = P::nvrtc_defines();
    return p;
}

} // namespace

const GpuKernelProfile& kernel_profile() {
    static const GpuKernelProfile prof = []() {
        const int sm = arch();
        if (sm >= 100) return make_profile<blackwell::Profile>(GpuArch::Blackwell, sm);
        if (sm >= 89)  return make_profile<ada::Profile>(GpuArch::Ada, sm);
        return make_profile<ampere::Profile>(GpuArch::Ampere, sm);
    }();
    return prof;
}

std::string kernel_profile_desc() {
    const GpuKernelProfile& p = kernel_profile();
    char buf[256];
    snprintf(buf, sizeof(buf), "%s (sm_%d): TC-BF16=%s, HW-E4M3=%s, L2-evict=%s, NVFP4=%s",
             p.name, p.sm,
             p.has_tc_bf16 ? "on" : "off",
             p.has_hw_e4m3 ? "on" : "sw",
             p.has_l2_evict_first ? "on" : "off",
             p.has_nvfp4 ? "on" : "sw");
    return buf;
}

} // namespace nc::gpu
