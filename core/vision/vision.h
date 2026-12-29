// vision.h — Native CPU Pixtral vision encoder (AVX-512 BF16 vdpbf16ps / AVX2 FMA).
//
// Runs 100% on host CPU with zero GPU VRAM allocation and zero expert-slab disruption:
//   1. patch_conv  : Conv2d(3, D, kernel=P, stride=P, bias=False)
//   2. ln_pre      : RMSNorm(D, eps=1e-5)
//   3. L ViT blocks: RMSNorm -> Q/K/V -> 2D complex RoPE -> bidirectional online-softmax attention -> wo + residual
//                    -> RMSNorm -> SwiGLU (silu(w1*x) * (w3*x)) -> w2 + residual
//   4. pre_mm_projector_norm : RMSNorm(D)
//   5. patch_merger          : 2x2 spatial unfold -> merging_layer
//   6. vision_language_adapter : w_in -> GELU(tanh) -> w_out -> [mh*mw, text_dim] fp32 embeddings
//
// Weights are streamed one matrix at a time from the checkpoint (~24 MiB peak weight buffer), so peak host RAM
// stays low (~150-250 MiB during encode, released immediately on return).
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "load/ckpt.h"
#include "vision/img_decode.h"

namespace nc::vision {

struct EncodedImage {
    int merged_h = 0;            // rows of [IMG] tokens
    int merged_w = 0;            // columns of [IMG] tokens per row
    int dim = 0;                 // text model hidden dimension (3072 for Nano)
    std::vector<f32> embeds;     // [merged_h * merged_w][dim] fp32
    double decode_ms = 0;
    double preprocess_ms = 0;
    double encode_ms = 0;

    int num_tokens() const { return merged_h * merged_w; }
};

class VisionEncoder {
  public:
    // True iff the checkpoint contains the vision_encoder + adapter tensors.
    static bool available(const Checkpoint& ck);
    // Returns ck.cfg.vision when present, or infers the VisionConfig from the checkpoint's tensor shapes.
    static VisionConfig effective_config(const Checkpoint& ck);

    explicit VisionEncoder(const Checkpoint& ck, int threads = 0);
    ~VisionEncoder() = default;
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    const VisionConfig& config() const { return cfg_; }
    int text_dim() const { return ck_.cfg.dim; }
    int threads() const { return threads_; }
    const char* kernel_name() const;

    // Runs the full vision tower + projector on CPU and returns [merged_h * merged_w][text_dim] fp32 embeddings.
    // Optional `cancel` callback is polled between ViT layers; optional `on_layer(done, total)` reports progress.
    EncodedImage encode(const PreprocessedImage& img, const std::function<bool()>& cancel = nullptr,
                        const std::function<void(int, int)>& on_layer = nullptr);

    // Convenience: decode raw image bytes (PNG/JPEG/WebP/BMP) -> preprocess -> encode on CPU.
    bool encode_bytes(const u8* data, size_t len, EncodedImage& out, std::string* err = nullptr,
                      const std::function<bool()>& cancel = nullptr,
                      const std::function<void(int, int)>& on_layer = nullptr);

  private:
    Checkpoint ck_;
    VisionConfig cfg_;
    int threads_ = 1;
    bool use_avx512_bf16_ = false;
};

} // namespace nc::vision
