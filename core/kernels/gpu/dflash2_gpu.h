// dflash2_gpu.h — Native CUDA/NVRTC quantized DFlash2 block-diffusion speculative drafter
// (TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
//
// Also provides pure-CPU SafeTensors loading, config.json parsing, Q4/FP8 quantization helpers,
// and reference conv math usable without CUDA initialization (for `bench_dflash2 --selftest`).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/base.h"
#include "cuda.h"
#include "linear.h"

namespace nc::gpu {

enum class DFlashQuant { BF16, FP8, Q4 };

const char* dflash_quant_name(DFlashQuant q);
DFlashQuant dflash_quant_parse(const std::string& s);

// ------------------------------------------------------------------ pure CPU helpers (no GPU needed)
struct SafeTensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;
    size_t nbytes() const { return (size_t)(off1 - off0); }
    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= (size_t)d;
        return n;
    }
};

class SafeTensorsFile {
  public:
    bool open(const std::string& path, std::string* err = nullptr);
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const SafeTensorInfo* info(const std::string& name) const;
    const std::unordered_map<std::string, SafeTensorInfo>& all() const { return tensors_; }
    size_t count() const { return tensors_.size(); }
    // Read raw tensor bytes into dst (must have size >= info->nbytes()).
    void read_raw(const std::string& name, void* dst) const;
    // Read a BF16 tensor into out (resizes out).
    void read_bf16(const std::string& name, std::vector<u16>& out) const;
    // Read a BF16 tensor converted to FP32 into out (resizes out).
    void read_f32(const std::string& name, std::vector<f32>& out) const;

  private:
    std::string path_;
    uint64_t data_base_ = 0;
    std::unordered_map<std::string, SafeTensorInfo> tensors_;
};

struct DFlash2ModelCfg {
    int vocab_size = 262144;
    int hidden_size = 3072;
    int intermediate_size = 12288;
    int num_hidden_layers = 5;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int sliding_window = 4096;
    f32 rms_norm_eps = 1e-6f;
    f32 rope_theta = 10000.0f;
    std::vector<int> layer_is_sliding;   // 1 = sliding_attention, 0 = full_attention
    std::vector<int> layer_no_rope;      // 1 = skip RoPE on this layer
    // dflash_config
    int block_size = 16;
    int conv_group_size = 16;
    int conv_kernel_size = 4;
    int mask_token_id = 999;
    int selector_rank = 256;
    int selector_top_k = 32;
    std::vector<int> target_layer_ids = {0, 10, 19, 29, 39};

    static DFlash2ModelCfg load(const std::string& config_json_path);
};

// Exact IEEE 754 binary16 conversions (round-to-nearest-even).
u16 f32_to_f16(f32 x);
f32 f16_to_f32(u16 h);

// Quantize BF16 [rows, cols] (cols % 32 == 0) to ChonkStream MXFP8 (E4M3 + E8M0 per 32-col block).
void quantize_fp8_mx(const u16* bf16, int rows, int cols, HostMat& out);
// Dequantize MXFP8 HostMat to FP32 [rows, cols] (for CPU accuracy checks).
void dequantize_fp8_mx(const HostMat& m, std::vector<f32>& out);

// Symmetric 4-bit per-32-element block quantization:
//   q in [-7, 7] stored as signed 4-bit two's complement (even col low nibble, odd col high nibble)
//   scale = amax / 7.0f stored as IEEE FP16 per 32 weights (0.5625 bytes/param).
void quantize_q4_b32(const u16* bf16, int rows, int cols, std::vector<u8>& q4_out, std::vector<u16>& scales_f16_out);
void dequantize_q4_b32(const u8* q4, const u16* scales_f16, int rows, int cols, std::vector<f32>& out);

// Pure CPU reference for GroupedDynamicCausalConv matching draft_qwen3_dflash2.py::_grouped_dynamic_convolve.
//   hidden: [seq_len, hidden_size]
//   dyn:    [seq_len, 2, kernel_size, groups]  (branch 0 = prepare, branch 1 = finish)
//   base:   [2, kernel_size, hidden_size]
void grouped_dynamic_causal_conv_cpu(const f32* hidden, const f32* dyn, const f32* base,
                                     int seq_len, int hidden_size, int kernel_size,
                                     int group_size, int block_size, int branch, f32* out);

// Pure CPU reference for Q4 per-32 symmetric GEMM: Y[M, rows] = X[M, cols] @ W_q4[rows, cols]^T
void q4_gemm_cpu(const u8* q4, const u16* scales_f16, const f32* X, f32* Y, int M, int rows, int cols);

// GPU numerical parity + raw forward timing selftest (initializes GPU; called by bench_dflash2 --gpu-selftest).
int dflash_gpu_selftest(const std::string& model_dir);

// Cosine similarity helper for selftest.
double cosine_similarity(const f32* a, const f32* b, size_t n);

// ------------------------------------------------------------------ Engine tap & top-K GPU helpers
// Copy src[B, H] into dst_buf[B, 5, H] at tap slot `tap_idx` (0..4).
void dflash_tap_copy(dptr src, dptr dst_buf, int B, int H, int tap_idx);

// Read post-block streams S[B, 3, H] directly into tap_buf[B, 5, H] at slot `tap_idx`.
//   stream_idx >= 0: copy S[b][stream_idx][:] directly (mode 3)
//   else: m = sum_s r[s]*S[b][s]; if do_norm: m = RMSNorm(m, eps) * gain (modes 0, 1, 2)
// Respects optional conditional launch pointer `run_if_d` (0 = unconditional).
void dflash_tap_read_streams(dptr S, dptr tap_buf, int B, int H, int tap_idx,
                             const f32* r, dptr gain, f32 eps, bool do_norm,
                             int stream_idx, dptr run_if_d = 0);

// Fast GPU top-K (descending, lower id first on ties, NaN never wins) over logits[n_pos, vocab].
// Requires 1 <= topk <= 64. Writes out_ids[n_pos * topk] and out_vals[n_pos * topk] to host vectors.
void dflash_topk_rows(dptr logits_d, int n_pos, int vocab, int topk,
                      std::vector<int>& out_ids, std::vector<f32>& out_vals);

// ------------------------------------------------------------------ DFlash2 GPU Model
class DFlash2Gpu {
  public:
    DFlash2Gpu() = default;
    ~DFlash2Gpu();
    DFlash2Gpu(const DFlash2Gpu&) = delete;
    DFlash2Gpu& operator=(const DFlash2Gpu&) = delete;

    // Load backbone weights (fc, hidden_norm, 5 layers, norm) from model_dir/model.safetensors.
    // max_ctx_full: KV cache capacity for layer 4 (full_attention). Layers 0..3 always keep sliding_window (4096).
    void load(const std::string& model_dir, DFlashQuant quant, int max_ctx_full = 16384, bool verbose = true);
    void release();

    const DFlash2ModelCfg& cfg() const { return cfg_; }
    DFlashQuant quant() const { return quant_; }
    int cache_len() const { return cache_len_; }
    int max_ctx_full() const { return max_ctx_full_; }
    size_t vram_bytes() const { return vram_bytes_; }
    bool loaded() const { return loaded_; }

    void reset() { cache_len_ = 0; }
    void rewind(int pos) { if (pos < cache_len_) cache_len_ = pos > 0 ? pos : 0; }

    // Push context target taps [n_ctx, 5*H] (from host memory, e.g. right after Engine::ingest)
    // into the draft KV cache without running noise tokens.
    void push_ctx_host(const f32* host_taps_5H, int n_ctx);

    // Run one DFlash2 forward over [new context taps | noise block]:
    //   target_taps_d: device pointer to [n_ctx, 5*H] fp32 (may be 0 when n_ctx == 0)
    //   noise_emb_h:   host pointer to [B_d, H] fp32 embedded [anchor, MASK, ...]
    //   start_pos:     absolute position of noise token 0 (normally cache_len_ + n_ctx)
    // Appends k_ctx, v_ctx to the persistent KV cache (cache_len_ += n_ctx); does NOT persist k_noise, v_noise.
    // Returns device pointer to normalized draft hidden states [B_d, H] fp32 (valid until next forward/release).
    dptr forward(dptr target_taps_d, int n_ctx, const f32* noise_emb_h, int B_d, int start_pos);

  private:
    struct Weight {
        DFlashQuant quant = DFlashQuant::Q4;
        int rows = 0, cols = 0;
        Mat mat{};          // BF16 or FP8
        dptr q4 = 0;        // Q4 packed bytes [rows * cols / 2]
        dptr q4_scales = 0; // Q4 FP16 scales [rows * cols / 32]
    };
    struct Layer {
        dptr input_ln = 0;
        dptr attn_conv_base = 0;
        Weight attn_conv_proj;
        Weight q_proj, k_proj, v_proj, o_proj;
        dptr q_norm = 0, k_norm = 0;
        dptr post_attn_ln = 0;
        dptr mlp_conv_base = 0;
        Weight mlp_conv_proj;
        Weight gate_proj, up_proj, down_proj;
        // BF16 KV cache: [cap, n_kv, head_dim]
        dptr k_cache = 0, v_cache = 0;
        int kv_cap = 0;
        bool is_sliding = true;
        bool no_rope = false;
    };

    Weight upload_weight(const SafeTensorsFile& st, const std::string& name, int rows, int cols);
    void release_weight(Weight& w);
    void quant_x_q8(dptr x, int M, int cols);
    void linear_q8(const Weight& w, dptr y, int M);
    void linear(const Weight& w, dptr x, dptr y, int M);
    void ensure_scratch(int max_ctx_chunk, int max_B_d);

    DFlash2ModelCfg cfg_;
    DFlashQuant quant_ = DFlashQuant::Q4;
    int max_ctx_full_ = 16384;
    int cache_len_ = 0;
    size_t vram_bytes_ = 0;
    bool loaded_ = false;

    Weight fc_;
    dptr hidden_norm_ = 0;
    dptr final_norm_ = 0;
    dptr rope_inv_freq_ = 0; // [head_dim / 2] fp32
    std::vector<Layer> layers_;

    // Reusable device scratch + pinned host staging (for zero-sync async uploads inside forward)
    int scr_ctx_cap_ = 0, scr_bd_cap_ = 0;
    f32* pinned_taps_ = nullptr;
    f32* pinned_noise_ = nullptr;
    dptr scr_taps_ = 0;     // [scr_ctx_cap, 5*H]
    dptr scr_th_ = 0;       // [scr_ctx_cap, H]
    dptr scr_h_ = 0;        // [scr_bd_cap, H]
    dptr scr_hn_ = 0;       // [scr_bd_cap, H]
    dptr scr_conv_ = 0;     // [scr_bd_cap, H]
    dptr scr_dyn_ = 0;      // [scr_bd_cap, 2 * K * G]
    dptr scr_q_ = 0;        // [scr_bd_cap, n_q * hd]
    dptr scr_kn_ = 0;       // [scr_bd_cap, n_kv * hd]
    dptr scr_vn_ = 0;       // [scr_bd_cap, n_kv * hd]
    dptr scr_kc_ = 0;       // [scr_ctx_cap, n_kv * hd]
    dptr scr_vc_ = 0;       // [scr_ctx_cap, n_kv * hd]
    dptr scr_attn_ = 0;     // [scr_bd_cap, n_q * hd]
    dptr scr_o_ = 0;        // [scr_bd_cap, H]
    dptr scr_gate_ = 0;     // [scr_bd_cap, I]
    dptr scr_up_ = 0;       // [scr_bd_cap, I]
    dptr scr_down_ = 0;     // [scr_bd_cap, H]
    dptr scr_xq_ = 0;       // pre-quantized Q8_0 X buffer: [max_M, max_nb, 9] u32 (36B/block)
    size_t scr_xq_bytes_ = 0;
};

} // namespace nc::gpu
