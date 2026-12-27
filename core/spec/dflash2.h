// dflash2.h — Host-RAM CandidateSelector & lossless speculative decoding driver for DFlash2.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "common/base.h"
#include "kernels/gpu/dflash2_gpu.h"
#include "engine/sampler.h"

namespace nc {

class Engine;
class Tiers;

// Pairwise path selector (draft_qwen3_dflash2.py::CandidateSelector).
// Codebooks live in Host RAM (2 * 262144 * 256 * 2B = 268 MB, 0 MB VRAM!).
// Scores: S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>
class CandidateSelector {
  public:
    static constexpr f32 GREEDY_EPS = 1e-5f;

    bool load_from_safetensors(const gpu::SafeTensorsFile& st, int vocab_size, int hidden_size,
                               int rank, int top_k, std::string* err = nullptr);
    // Synthetic initialization for unit tests (--selftest).
    void init_synthetic(int vocab_size, int hidden_size, int rank, int top_k,
                        std::vector<u16> pred_cb, std::vector<u16> succ_cb, std::vector<f32> hproj);

    bool loaded() const { return loaded_; }
    int vocab_size() const { return vocab_; }
    int hidden_size() const { return hidden_; }
    int rank() const { return rank_; }
    int top_k() const { return top_k_; }
    size_t host_bytes() const {
        return (pred_cb_.size() + succ_cb_.size()) * sizeof(u16) + hproj_.size() * sizeof(f32);
    }

    // Sequential path walk over n_pos draft positions given:
    //   hidden:   [n_pos, hidden_size] fp32 draft hidden states
    //   cand_ids: [n_pos, K] top-K candidate token ids per position
    //   unary:    [n_pos, K] draft unary logits per candidate
    //   K:        number of candidates per position (<= top_k)
    //   anchor:   last verified token id (predecessor of pos 0)
    //   temp:     sampling temperature (< GREEDY_EPS => greedy argmax)
    // Outputs:
    //   out_path:        [n_pos] selected draft token ids
    //   out_draft_probs: [n_pos * K] proposal probabilities when temp >= GREEDY_EPS (empty when greedy)
    void walk(const f32* hidden, const int* cand_ids, const f32* unary, int n_pos, int K,
              int anchor, f32 temp, Rng& rng,
              std::vector<int>& out_path, std::vector<f32>& out_draft_probs) const;

  private:
    bool loaded_ = false;
    int vocab_ = 0, hidden_ = 0, rank_ = 0, top_k_ = 0;
    std::vector<u16> pred_cb_; // [vocab, rank] BF16
    std::vector<u16> succ_cb_; // [vocab, rank] BF16
    std::vector<f32> hproj_;   // [rank, hidden] FP32
};

struct DFlash2Config {
    std::string model_dir = "/home/hamb/models/dflash2-nano";
    gpu::DFlashQuant quant = gpu::DFlashQuant::Q4;
    int draft_block = 4;       // number of tokens fed to DFlash2 [anchor, MASK, ...] (4, 8, or 16)
    int verify_k = 4;          // number of tokens [anchor, d1..d_{k-1}] verified per target step_rows (2..max_rows)
    bool use_selector = true;  // true: CandidateSelector::walk; false: raw top-1 argmax ablation
    int tap_mode = 0;          // 0..3 for empirical calibration
    double miss_gate = 2.5;    // auto-bypass when EMA SSD misses/tok > miss_gate (<= 0 disables)
    int selector_top_k = 16;
    int max_ctx_draft = 4096;  // layer 4 full-attention KV cache capacity (+48 MB VRAM for target experts!)
    int tap_cap = 4096;        // max prompt tokens captured from prefill for DFlash2 context
};

struct DFlash2Stats {
    u64 rounds = 0;
    u64 drafted = 0;
    u64 accepted = 0;          // drafted tokens accepted (excludes bonus token)
    u64 tokens_emitted = 0;    // total emitted tokens (accepted + bonus + bypassed single steps)
    u64 bypassed_by_gate = 0;
    u64 accept_by_slot[8] = {};
    u64 draft_slot_seen[8] = {};
    double draft_ms = 0.0;
    double head_ms = 0.0;
    double selector_ms = 0.0;
    double verify_ms = 0.0;
    double bypass_ms = 0.0;

    double mean_accept_len() const { return rounds ? (double)accepted / (double)rounds : 0.0; }
    double accept_rate() const { return drafted ? (double)accepted / (double)drafted : 0.0; }
    double tokens_per_round() const { return rounds ? (double)(accepted + rounds) / (double)rounds : 1.0; }
};

class DFlash2Gen {
  public:
    DFlash2Gen() = default;
    ~DFlash2Gen();
    DFlash2Gen(const DFlash2Gen&) = delete;
    DFlash2Gen& operator=(const DFlash2Gen&) = delete;

    void load(const DFlash2Config& cfg, bool verbose = true);
    bool loaded() const { return loaded_; }
    const DFlash2Config& config() const { return cfg_; }
    void set_config(const DFlash2Config& cfg) { cfg_ = cfg; }
    gpu::DFlash2Gpu& gpu() { return gpu_; }
    const gpu::DFlash2Gpu& gpu() const { return gpu_; }
    const CandidateSelector& selector() const { return selector_; }

    void reset();
    void rewind(int pos);

    // Feed prompt taps [n_tok, 5*H] (from Engine ingest tap callback) into DFlash2 KV cache.
    void on_prefill_taps(const f32* taps_5H, int n_tok);

    // Lossless speculative generation loop starting from `first_tok` (already emitted after prefill).
    // Uses `eng.dflash_taps_dev()` from the last prefill step as initial context tap if `has_last_tap` is true.
    // `on_fed` (optional) is invoked for EVERY token actually committed into `eng` (maintaining kv_ids.size() == eng.pos()).
    // Returns number of NEW tokens generated (calling `on_token(tok)` for each emitted token; stops if it returns false or stop_ids hit).
    int generate(Engine& eng, Tiers* tiers, int first_tok, bool has_last_tap, int max_new,
                 const SamplerParams& sp, Sampler& smp, const std::vector<int>& stop_ids,
                 const std::function<bool(int)>& on_token, DFlash2Stats* stats_out = nullptr,
                 const std::function<void(int)>& on_fed = nullptr);

    // Diagnostic: run calibration pass comparing draft top-1 prediction at slots 1..K-1 against target greedy tokens.
    struct CalibResult {
        int tap_mode = 0;
        int rounds = 0;
        int slot_hit[8] = {};
        int slot_tot[8] = {};
        int total_accepted = 0;
    };
    CalibResult calibrate_step_check(Engine& eng, int first_tok, int gen_tokens, int verify_k);

  private:
    DFlash2Config cfg_;
    gpu::DFlash2Gpu gpu_;
    CandidateSelector selector_;
    bool loaded_ = false;
    double ema_misses_ = 0.0;
    bool ema_init_ = false;

    // Reusable buffers
    Rng rng_;
    std::vector<int> noise_ids_;
    std::vector<f32> noise_emb_;
    std::vector<f32> draft_hidden_h_;
    std::vector<int> topk_ids_;
    std::vector<f32> topk_vals_;
    std::vector<int> draft_path_;
    std::vector<f32> draft_probs_;
    std::vector<int> verify_toks_;
    std::vector<f32> pending_taps_; // holds [n_pending, 5*H] when bypassing or pushing ctx
    gpu::dptr pending_taps_d_ = 0;
    int pending_taps_cap_ = 0;
    gpu::Event ev_d0_ = nullptr;
    gpu::Event ev_d1_ = nullptr;
    gpu::Event ev_h1_ = nullptr;

    void ensure_pending_dev(int n_ctx, int tap_w);
};

} // namespace nc
