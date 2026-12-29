// ampere_kernels.h — NVIDIA Ampere (sm_80 / sm_86, RTX 30-series / A100) GPU kernel profile.
#pragma once

#include <string>
#include <vector>

namespace nc::gpu::ampere {

struct Profile {
    static constexpr const char* kName = "ampere";
    static constexpr bool kHasTcBf16 = true;
    static constexpr bool kHasHwE4M3 = false; // Uses bit-exact software E4M3 decode fallback
    static constexpr bool kHasL2EvictFirst = true;
    static constexpr bool kHasNvfp4 = false;
    static constexpr int kGemmTcBmLarge = 64;
    static constexpr int kGemmTcBmSmall = 32;
    static constexpr int kPexpTcDefault = 1;

    static std::vector<std::string> nvrtc_defines() {
        return {
            "NC_GPU_ARCH_AMPERE=1",
            "NC_HAS_TC_BF16=1",
            "NC_HAS_HW_E4M3=0",
            "NC_HAS_L2_EVICT_FIRST=1",
            "NC_HAS_NVFP4=0",
        };
    }
};

} // namespace nc::gpu::ampere
