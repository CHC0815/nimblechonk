// compact_avxvnni.h - compact_avx2.h's kernel with 256-bit vpdpbusd (AVX-VNNI: Alder Lake and later, Zen 5).
// Call it only when nc::cpu_has_avxvnni() is true.
#pragma once
#include "expert_kernel.h"

namespace nc::cx::avxvnni {

const ek::AltKernel* alt_kernel();

} // namespace nc::cx::avxvnni
