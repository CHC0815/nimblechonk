// blackwell_kernels.h — NVIDIA Blackwell (sm_100 / sm_120, RTX 50-series) GPU kernel profile.
#pragma once

#include <string>
#include <vector>

namespace nc::gpu::blackwell {

struct Profile {
    static constexpr const char* kName = "blackwell";
    static constexpr bool kHasTcBf16 = true;
    static constexpr bool kHasHwE4M3 = true;
    static constexpr bool kHasL2EvictFirst = true;
    static constexpr bool kHasNvfp4 = true;
    static constexpr int kGemmTcBmLarge = 64;
    static constexpr int kGemmTcBmSmall = 32;
    static constexpr int kPexpTcDefault = 1;

    static std::vector<std::string> nvrtc_defines() {
        return {
            "NC_GPU_ARCH_BLACKWELL=1",
            "NC_HAS_TC_BF16=1",
            "NC_HAS_HW_E4M3=1",
            "NC_HAS_L2_EVICT_FIRST=1",
            "NC_HAS_NVFP4=1",
        };
    }
};

} // namespace nc::gpu::blackwell
