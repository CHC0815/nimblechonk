// arch_dispatch.h — Runtime GPU architecture detector & kernel profile loader.
// Selects core/kernels/gpu/{blackwell,ada,ampere} based on live CUDA compute capability (gpu::arch()).
#pragma once

#include <string>
#include <vector>

namespace nc::gpu {

enum class GpuArch { Ampere = 0, Ada = 1, Blackwell = 2 };

struct GpuKernelProfile {
    GpuArch arch = GpuArch::Ampere;
    const char* name = "ampere";
    int sm = 80;
    bool has_tc_bf16 = true;
    bool has_hw_e4m3 = false;
    bool has_l2_evict_first = true;
    bool has_nvfp4 = false;
    int gemm_tc_bm_large = 64;
    int gemm_tc_bm_small = 32;
    int pexp_tc_default = 1;
    std::vector<std::string> nvrtc_defines;
};

// Detects the active GPU architecture via gpu::arch() and returns its loaded kernel profile.
const GpuKernelProfile& kernel_profile();

// Human-readable one-line summary for startup logs (e.g., "blackwell (sm_120): TC-BF16, HW-E4M3, L2-evict, NVFP4").
std::string kernel_profile_desc();

} // namespace nc::gpu
