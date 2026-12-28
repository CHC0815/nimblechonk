// dflash2.cpp — see dflash2.h.
#include "dflash2.h"
#include "engine/engine.h"
#include "tier/tier.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace nc {

// =================================================================================================
// CandidateSelector
// =================================================================================================

bool CandidateSelector::load_from_safetensors(const gpu::SafeTensorsFile& st, int vocab_size,
                                              int hidden_size, int rank, int top_k, std::string* err) {
    vocab_ = vocab_size;
    hidden_ = hidden_size;
    rank_ = rank;
    top_k_ = top_k;
    const std::string kPred = "candidate_selector.predecessor_codebook";
    const std::string kSucc = "candidate_selector.successor_codebook";
    const std::string kProj = "candidate_selector.hidden_projection.weight";
    if (!st.has(kPred) || !st.has(kSucc) || !st.has(kProj)) {
        if (err) *err = "missing candidate_selector tensors in safetensors";
        return false;
    }
    st.read_bf16(kPred, pred_cb_);
    st.read_bf16(kSucc, succ_cb_);
    st.read_f32(kProj, hproj_);
    if (pred_cb_.size() != (size_t)vocab_ * (size_t)rank_ ||
        succ_cb_.size() != (size_t)vocab_ * (size_t)rank_ ||
        hproj_.size() != (size_t)rank_ * (size_t)hidden_) {
        if (err) *err = "candidate_selector tensor shape mismatch";
        return false;
    }
    loaded_ = true;
    return true;
}

void CandidateSelector::init_synthetic(int vocab_size, int hidden_size, int rank, int top_k,
                                       std::vector<u16> pred_cb, std::vector<u16> succ_cb,
                                       std::vector<f32> hproj) {
    vocab_ = vocab_size;
    hidden_ = hidden_size;
    rank_ = rank;
    top_k_ = top_k;
    pred_cb_ = std::move(pred_cb);
    succ_cb_ = std::move(succ_cb);
    hproj_ = std::move(hproj);
    loaded_ = true;
}

void CandidateSelector::walk(const f32* hidden, const int* cand_ids, const f32* unary,
                             int n_pos, int K, int anchor, f32 temp, Rng& rng,
                             std::vector<int>& out_path, std::vector<f32>& out_draft_probs) const {
    if (!loaded_) die("CandidateSelector::walk called before load");
    out_path.resize((size_t)n_pos);
    const bool greedy = (temp < GREEDY_EPS);
    if (!greedy) out_draft_probs.assign((size_t)n_pos * (size_t)K, 0.0f);
    else out_draft_probs.clear();

    std::vector<f32> gate_h((size_t)rank_);
    std::vector<f32> gate((size_t)rank_);
    std::vector<f32> scores((size_t)K);
    std::vector<double> probs((size_t)K);

    int pred = anchor;
    for (int pos = 0; pos < n_pos; pos++) {
        const f32* h = hidden + (size_t)pos * (size_t)hidden_;
        // gate_h = hidden_projection(h) — AVX-512 4x-unrolled FMA (30x faster than scalar!)
#if defined(__AVX512F__)
        const int h64 = hidden_ & ~63;
        for (int r = 0; r < rank_; r++) {
            const f32* wp = hproj_.data() + (size_t)r * (size_t)hidden_;
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (int d = 0; d < h64; d += 64) {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp + d),      _mm512_loadu_ps(h + d),      a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wp + d + 16), _mm512_loadu_ps(h + d + 16), a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wp + d + 32), _mm512_loadu_ps(h + d + 32), a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wp + d + 48), _mm512_loadu_ps(h + d + 48), a3);
            }
            f32 acc = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
            for (int d = h64; d < hidden_; d++) acc += wp[d] * h[d];
            gate_h[(size_t)r] = acc;
        }
        // gate = pred_cb[pred] * gate_h
        const int p_clamped = std::clamp(pred, 0, vocab_ - 1);
        const u16* pcb = pred_cb_.data() + (size_t)p_clamped * (size_t)rank_;
        const int r16 = rank_ & ~15;
        for (int r = 0; r < r16; r += 16) {
            __m256i u16v = _mm256_loadu_si256((const __m256i*)(pcb + r));
            __m512 pf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16v), 16));
            _mm512_storeu_ps(gate.data() + r, _mm512_mul_ps(pf, _mm512_loadu_ps(gate_h.data() + r)));
        }
        for (int r = r16; r < rank_; r++) gate[(size_t)r] = bf16_to_f32(pcb[r]) * gate_h[(size_t)r];
        // scores[c] = unary[pos, c] + dot(gate, succ_cb[cand_ids[pos, c]])
        const int* cids = cand_ids + (size_t)pos * (size_t)K;
        const f32* un = unary + (size_t)pos * (size_t)K;
        for (int c = 0; c < K; c++) {
            const int cid = std::clamp(cids[c], 0, vocab_ - 1);
            const u16* scb = succ_cb_.data() + (size_t)cid * (size_t)rank_;
            __m512 da0 = _mm512_setzero_ps(), da1 = da0;
            const int r32 = rank_ & ~31;
            for (int r = 0; r < r32; r += 32) {
                __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scb + r))), 16));
                __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scb + r + 16))), 16));
                da0 = _mm512_fmadd_ps(_mm512_loadu_ps(gate.data() + r), s0, da0);
                da1 = _mm512_fmadd_ps(_mm512_loadu_ps(gate.data() + r + 16), s1, da1);
            }
            f32 dot = _mm512_reduce_add_ps(_mm512_add_ps(da0, da1));
            for (int r = r32; r < rank_; r++) dot += gate[(size_t)r] * bf16_to_f32(scb[r]);
            scores[(size_t)c] = un[c] + dot;
        }
#else
        for (int r = 0; r < rank_; r++) {
            const f32* wp = hproj_.data() + (size_t)r * (size_t)hidden_;
            f32 acc = 0.0f;
            for (int d = 0; d < hidden_; d++) acc += wp[d] * h[d];
            gate_h[(size_t)r] = acc;
        }
        // gate = pred_cb[pred] * gate_h
        const int p_clamped = std::clamp(pred, 0, vocab_ - 1);
        const u16* pcb = pred_cb_.data() + (size_t)p_clamped * (size_t)rank_;
        for (int r = 0; r < rank_; r++) {
            gate[(size_t)r] = bf16_to_f32(pcb[r]) * gate_h[(size_t)r];
        }
        // scores[c] = unary[pos, c] + dot(gate, succ_cb[cand_ids[pos, c]])
        const int* cids = cand_ids + (size_t)pos * (size_t)K;
        const f32* un = unary + (size_t)pos * (size_t)K;
        for (int c = 0; c < K; c++) {
            const int cid = std::clamp(cids[c], 0, vocab_ - 1);
            const u16* scb = succ_cb_.data() + (size_t)cid * (size_t)rank_;
            f32 dot = 0.0f;
            for (int r = 0; r < rank_; r++) dot += gate[(size_t)r] * bf16_to_f32(scb[r]);
            scores[(size_t)c] = un[c] + dot;
        }
#endif
        int choice = 0;
        if (greedy) {
            f32 best = scores[0];
            for (int c = 1; c < K; c++) {
                if (scores[(size_t)c] > best || (scores[(size_t)c] == best && cids[c] < cids[choice])) {
                    best = scores[(size_t)c];
                    choice = c;
                }
            }
        } else {
            f32 mx = scores[0] / temp;
            for (int c = 1; c < K; c++) {
                f32 v = scores[(size_t)c] / temp;
                if (v > mx) mx = v;
            }
            double sum = 0.0;
            for (int c = 0; c < K; c++) {
                double e = std::exp((double)(scores[(size_t)c] / temp - mx));
                probs[(size_t)c] = e;
                sum += e;
            }
            const double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
            for (int c = 0; c < K; c++) {
                probs[(size_t)c] *= inv;
                out_draft_probs[(size_t)pos * (size_t)K + (size_t)c] = (f32)probs[(size_t)c];
            }
            double u = rng.uniform();
            double cdf = 0.0;
            choice = K - 1;
            for (int c = 0; c < K; c++) {
                cdf += probs[(size_t)c];
                if (cdf > u) { choice = c; break; }
            }
        }
        pred = cids[choice];
        out_path[(size_t)pos] = pred;
    }
}

// =================================================================================================
// DFlash2Gen
// =================================================================================================

DFlash2Gen::~DFlash2Gen() {
    if (ev_d0_) { gpu::event_destroy(ev_d0_); ev_d0_ = nullptr; }
    if (ev_d1_) { gpu::event_destroy(ev_d1_); ev_d1_ = nullptr; }
    if (ev_h1_) { gpu::event_destroy(ev_h1_); ev_h1_ = nullptr; }
    if (pending_taps_d_) { gpu::release(pending_taps_d_); pending_taps_d_ = 0; }
}

void DFlash2Gen::load(const DFlash2Config& cfg, bool verbose) {
    cfg_ = cfg;
    gpu_.load(cfg_.model_dir, cfg_.quant, cfg_.max_ctx_draft, verbose);
    const auto& mc = gpu_.cfg();
    gpu::SafeTensorsFile st;
    std::string err;
    if (!st.open(cfg_.model_dir + "/model.safetensors", &err)) die("dflash2: %s", err.c_str());
    if (!selector_.load_from_safetensors(st, mc.vocab_size, mc.hidden_size, mc.selector_rank,
                                         cfg_.selector_top_k > 0 ? cfg_.selector_top_k : mc.selector_top_k, &err)) {
        die("dflash2: %s", err.c_str());
    }
    if (verbose) {
        fprintf(stderr, "dflash2: selector loaded in Host RAM (%.1f MB, rank=%d, top_k=%d, 0 MB VRAM)\n",
                (double)selector_.host_bytes() / 1048576.0, selector_.rank(), selector_.top_k());
    }
    loaded_ = true;
}

void DFlash2Gen::reset() {
    gpu_.reset();
    ema_misses_ = 0.0;
    ema_init_ = false;
    pending_taps_.clear();
}

void DFlash2Gen::rewind(int pos) {
    gpu_.rewind(pos);
    pending_taps_.clear();
}

void DFlash2Gen::on_prefill_taps(const f32* taps_5H, int n_tok) {
    if (!loaded_ || !taps_5H || n_tok <= 0) return;
    gpu_.push_ctx_host(taps_5H, n_tok);
}

void DFlash2Gen::ensure_pending_dev(int n_ctx, int tap_w) {
    if (n_ctx > pending_taps_cap_) {
        if (pending_taps_d_) gpu::release(pending_taps_d_);
        pending_taps_cap_ = std::max(n_ctx, 32);
        pending_taps_d_ = gpu::alloc_n<f32>((size_t)pending_taps_cap_ * (size_t)tap_w);
    }
}

static bool is_stop(int tok, const std::vector<int>& stop_ids) {
    for (int s : stop_ids) if (tok == s) return true;
    return false;
}

// Helper: sample from sparse target distribution + draft proposal residual (exact lossless rejection sampling)
static int sample_residual(const std::vector<int>& t_ids, const std::vector<double>& t_probs,
                           const int* d_ids, const f32* d_probs, int d_K, Rng& rng) {
    // Build sparse q map over the d_K draft candidates
    std::vector<int> all_ids;
    std::vector<double> all_res;
    all_ids.reserve(t_ids.size());
    all_res.reserve(t_ids.size());
    double sum = 0.0;
    for (size_t i = 0; i < t_ids.size(); i++) {
        int id = t_ids[i];
        double p = t_probs[i];
        double q = 0.0;
        for (int j = 0; j < d_K; j++) {
            if (d_ids[j] == id) { q += (double)d_probs[j]; }
        }
        double r = p - q;
        if (r > 0.0) {
            all_ids.push_back(id);
            all_res.push_back(r);
            sum += r;
        }
    }
    if (sum <= 0.0) {
        return Sampler::pick(t_ids, t_probs, rng.uniform());
    }
    const double inv = 1.0 / sum;
    for (double& v : all_res) v *= inv;
    return Sampler::pick(all_ids, all_res, rng.uniform());
}

int DFlash2Gen::generate(Engine& eng, Tiers* tiers, int first_tok, bool has_last_tap, int max_new,
                         const SamplerParams& sp, Sampler& smp, const std::vector<int>& stop_ids,
                         const std::function<bool(int)>& on_token, DFlash2Stats* stats_out,
                         const std::function<void(int)>& on_fed) {
    if (!loaded_) die("dflash2: generate() called before load()");
    DFlash2Stats local_st;
    DFlash2Stats& st = stats_out ? *stats_out : local_st;

    const auto& mc = gpu_.cfg();
    const int H = mc.hidden_size;
    const int n_taps = (int)mc.target_layer_ids.size();
    const int tap_w = n_taps * H;
    const int vocab = eng.cfg().vocab;
    const int mask_id = mc.mask_token_id;
    const int verify_k = std::clamp(cfg_.verify_k, 2, eng.options().max_rows);
    const int draft_block = std::max(cfg_.draft_block, verify_k);
    const int n_draft_verify = verify_k - 1;
    const int top_k = std::clamp(cfg_.selector_top_k, 1, 64);
    const bool greedy = (sp.temperature < CandidateSelector::GREEDY_EPS);
    f32 delta = 0.0f;
    const bool use_cands = smp.cand_delta(&delta);

    int emitted = 0;
    int anchor = first_tok;
    if (is_stop(anchor, stop_ids) || max_new <= 0) return 0;

    // Last tap from prefill/previous step sits at eng.dflash_taps_dev() (row 0)
    gpu::dptr last_tap_d = has_last_tap ? eng.dflash_taps_dev() : 0;
    int n_pending = has_last_tap ? 1 : 0;
    bool using_eng_tap = has_last_tap; // true: tap is directly in eng.dflash_taps_dev() rows [0..n_pending)

    std::vector<f32> tap_host_tmp;
    const double alpha = 0.2; // EMA smoothing for SSD misses/tok
    rng_.reseed(sp.seed ^ 0xD71A5420u);

    while (emitted < max_new && eng.pos() + verify_k <= eng.options().max_ctx) {
        // Check SSD miss auto-bypass gate
        bool bypass = false;
        if (cfg_.miss_gate > 0.0 && tiers && ema_init_ && ema_misses_ > cfg_.miss_gate) {
            bypass = true;
        }

        if (bypass) {
            Timer tb;
            const u64 misses0 = tiers ? tiers->stats().misses : 0;
            int next_tok = 0;
            if (use_cands) {
                const LogitCands* cd = eng.step_cands(anchor, delta);
                next_tok = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max)
                              : smp.sample(eng.fetch_logits(), vocab);
                if (next_tok < 0) next_tok = smp.sample(eng.fetch_logits(), vocab);
            } else {
                const f32* lg = eng.step(anchor, true);
                next_tok = smp.sample(lg, vocab);
            }
            if (on_fed) on_fed(anchor);
            const u64 misses1 = tiers ? tiers->stats().misses : 0;
            const double m_tok = (double)(misses1 - misses0);
            ema_misses_ = ema_init_ ? (1.0 - alpha) * ema_misses_ + alpha * m_tok : m_tok;
            ema_init_ = true;

            // Keep DFlash2 tap buffer synced for seamless resume
            if (eng.dflash_taps_dev()) {
                tap_host_tmp.resize((size_t)tap_w);
                gpu::download(tap_host_tmp.data(), eng.dflash_taps_dev(), (size_t)tap_w * sizeof(f32));
                pending_taps_.insert(pending_taps_.end(), tap_host_tmp.begin(), tap_host_tmp.end());
                using_eng_tap = false;
                n_pending = (int)(pending_taps_.size() / (size_t)tap_w);
            }
            st.bypassed_by_gate++;
            st.tokens_emitted++;
            st.bypass_ms += tb.ms();
            emitted++;
            if (!on_token(next_tok) || is_stop(next_tok, stop_ids)) break;
            anchor = next_tok;
            continue;
        }

        // Prepare noise block [anchor, MASK, ..., MASK] of length draft_block
        noise_ids_.assign((size_t)draft_block, mask_id);
        noise_ids_[0] = anchor;
        noise_emb_.resize((size_t)draft_block * (size_t)H);
        eng.dflash_embed_tokens(noise_ids_.data(), draft_block, noise_emb_.data());

        // Prepare context taps pointer
        gpu::dptr ctx_d = 0;
        int n_ctx = 0;
        if (using_eng_tap && n_pending > 0) {
            ctx_d = eng.dflash_taps_dev();
            n_ctx = n_pending;
        } else if (!pending_taps_.empty()) {
            n_ctx = (int)(pending_taps_.size() / (size_t)tap_w);
            // If accumulated many bypass taps, flush in chunks via push_ctx_host
            if (n_ctx > 32) {
                gpu_.push_ctx_host(pending_taps_.data(), n_ctx);
                pending_taps_.clear();
                n_ctx = 0;
                ctx_d = 0;
            } else {
                ensure_pending_dev(n_ctx, tap_w);
                gpu::upload(pending_taps_d_, pending_taps_.data(), pending_taps_.size() * sizeof(f32));
                ctx_d = pending_taps_d_;
            }
        }

        // 1 & 2. Queue DFlash2 forward + lm_head projection asynchronously on the single default stream
        // (ZERO gpu::sync() bubble between forward and project_topk! Timing via lightweight CUDA events.)
        if (stats_out && !ev_d0_) {
            ev_d0_ = gpu::event_create(false, true);
            ev_d1_ = gpu::event_create(false, true);
            ev_h1_ = gpu::event_create(false, true);
        }
        if (ev_d0_) gpu::record(ev_d0_);
        const int start_pos = gpu_.cache_len() + n_ctx;
        gpu::dptr hidden_d = gpu_.forward(ctx_d, n_ctx, noise_emb_.data(), draft_block, start_pos);
        if (ev_d1_) gpu::record(ev_d1_);
        pending_taps_.clear();
        n_pending = 0;
        using_eng_tap = false;

        // 2. Project only positions [1 .. n_draft_verify] through target lm_head -> GPU top-K (downloads syncs stream)
        gpu::dptr pred_h_d = hidden_d + (gpu::dptr)((size_t)H * sizeof(f32)); // skip anchor row 0
        eng.dflash_project_topk(pred_h_d, n_draft_verify, cfg_.use_selector ? top_k : 1, topk_ids_, topk_vals_);
        if (ev_h1_) {
            gpu::record(ev_h1_);
            gpu::event_wait(ev_h1_);
            st.draft_ms += (double)gpu::event_ms(ev_d0_, ev_d1_);
            st.head_ms += (double)gpu::event_ms(ev_d1_, ev_h1_);
        }

        // 3. CandidateSelector walk (or raw top-1 argmax ablation)
        Timer ts;
        if (cfg_.use_selector) {
            draft_hidden_h_.resize((size_t)n_draft_verify * (size_t)H);
            gpu::download(draft_hidden_h_.data(), pred_h_d, draft_hidden_h_.size() * sizeof(f32));
            selector_.walk(draft_hidden_h_.data(), topk_ids_.data(), topk_vals_.data(),
                           n_draft_verify, top_k, anchor, sp.temperature, rng_,
                           draft_path_, draft_probs_);
        } else {
            draft_path_.resize((size_t)n_draft_verify);
            draft_probs_.clear();
            for (int i = 0; i < n_draft_verify; i++) {
                draft_path_[(size_t)i] = topk_ids_[(size_t)i];
            }
            if (!greedy) {
                // Without selector, proposal is point mass on argmax (not unbiased for T>0; warn/ablation only)
                draft_probs_.assign((size_t)n_draft_verify, 1.0f);
            }
        }
        st.selector_ms += ts.ms();

        // 4. Target multi-token verification via Engine::step_rows
        verify_toks_.resize((size_t)verify_k);
        verify_toks_[0] = anchor;
        for (int i = 0; i < n_draft_verify; i++) verify_toks_[(size_t)(i + 1)] = draft_path_[(size_t)i];

        Timer tv;
        const u64 misses0 = tiers ? tiers->stats().misses : 0;
        const LogitCands* cd = eng.step_rows(verify_toks_.data(), verify_k, delta);

        int accepted = 0;
        int bonus_tok = -1;
        std::vector<int> t_ids;
        std::vector<double> t_probs;

        for (int i = 0; i < verify_k; i++) {
            if (i > 0) cd = eng.row_next(delta);
            if (greedy) {
                int target_tok = -1;
                if (cd && cd->n > 0) {
                    f32 best = cd->val[0];
                    target_tok = cd->id[0];
                    for (int j = 1; j < cd->n; j++) {
                        if (cd->val[j] > best || (cd->val[j] == best && cd->id[j] < target_tok)) {
                            best = cd->val[j];
                            target_tok = cd->id[j];
                        }
                    }
                } else {
                    const f32* lg = eng.fetch_logits();
                    target_tok = Sampler::argmax(lg, vocab);
                }
                if (i < n_draft_verify) {
                    st.draft_slot_seen[i < 8 ? i : 7]++;
                    if (target_tok == draft_path_[(size_t)i]) {
                        st.accept_by_slot[i < 8 ? i : 7]++;
                        // Do not advance step_rows past a stop token or max_new boundary
                        // so EOS is never prematurely fed into engine KV cache!
                        if (is_stop(target_tok, stop_ids) || emitted + accepted + 1 >= max_new) {
                            bonus_tok = target_tok;
                            break;
                        }
                        accepted++;
                        continue;
                    }
                }
                bonus_tok = target_tok;
                break;
            } else {
                // Exact stochastic rejection sampling (dflash2_rejection_sample)
                bool ok = false;
                if (cd && use_cands) ok = smp.filter_cands(cd->id, cd->val, cd->n, cd->max, t_ids, t_probs);
                if (!ok) {
                    const f32* lg = eng.fetch_logits();
                    smp.filter(lg, vocab, t_ids, t_probs);
                }
                if (i == n_draft_verify) {
                    bonus_tok = Sampler::pick(t_ids, t_probs, rng_.uniform());
                    break;
                }
                const int d_tok = draft_path_[(size_t)i];
                const int d_K = cfg_.use_selector ? top_k : 1;
                const int* d_ids = topk_ids_.data() + (size_t)i * (size_t)d_K;
                const f32* d_p = draft_probs_.data() + (size_t)i * (size_t)d_K;
                double q = 0.0;
                for (int j = 0; j < d_K; j++) if (d_ids[j] == d_tok) q += (double)d_p[j];
                double p = 0.0;
                for (size_t j = 0; j < t_ids.size(); j++) if (t_ids[j] == d_tok) { p = t_probs[j]; break; }
                const double u = rng_.uniform();
                st.draft_slot_seen[i < 8 ? i : 7]++;
                if (u * q < p) {
                    st.accept_by_slot[i < 8 ? i : 7]++;
                    if (is_stop(d_tok, stop_ids) || emitted + accepted + 1 >= max_new) {
                        bonus_tok = d_tok;
                        break;
                    }
                    accepted++;
                    continue;
                }
                bonus_tok = sample_residual(t_ids, t_probs, d_ids, d_p, d_K, rng_);
                break;
            }
        }
        eng.rows_end();
        const int n_kept_rows = accepted + 1;
        if (on_fed) {
            for (int r = 0; r < n_kept_rows; r++) on_fed(verify_toks_[(size_t)r]);
        }
        const u64 misses1 = tiers ? tiers->stats().misses : 0;
        st.verify_ms += tv.ms();

        // Update stats & EMA SSD misses/tok
        st.rounds++;
        st.drafted += (u64)n_draft_verify;
        st.accepted += (u64)accepted;
        const double m_tok = (double)(misses1 - misses0) / (double)n_kept_rows;
        ema_misses_ = ema_init_ ? (1.0 - alpha) * ema_misses_ + alpha * m_tok : m_tok;
        ema_init_ = true;

        // Next round consumes rows [0 .. accepted] from eng.dflash_taps_dev()!
        n_pending = accepted + 1;
        using_eng_tap = true;

        // Emit accepted drafted tokens + bonus token
        bool keep_going = true;
        for (int i = 0; i < accepted && emitted < max_new; i++) {
            int tok = draft_path_[(size_t)i];
            emitted++;
            st.tokens_emitted++;
            if (!on_token(tok) || is_stop(tok, stop_ids)) { keep_going = false; break; }
        }
        if (keep_going && emitted < max_new) {
            emitted++;
            st.tokens_emitted++;
            if (!on_token(bonus_tok) || is_stop(bonus_tok, stop_ids)) keep_going = false;
        }
        if (!keep_going) break;
        anchor = bonus_tok;
    }
    // Flush trailing accepted taps into DFlash2 KV cache so multi-turn continuations stay RoPE-aligned
    if (n_pending > 0 && using_eng_tap && eng.dflash_taps_dev()) {
        std::vector<f32> trailing_taps((size_t)n_pending * 5 * (size_t)H);
        gpu::download(trailing_taps.data(), eng.dflash_taps_dev(), trailing_taps.size() * sizeof(f32));
        on_prefill_taps(trailing_taps.data(), n_pending);
    }
    return emitted;
}

DFlash2Gen::CalibResult DFlash2Gen::calibrate_step_check(Engine& eng, int first_tok, int gen_tokens, int verify_k) {
    CalibResult res;
    res.tap_mode = eng.options().dflash_tap_mode;
    const auto& mc = gpu_.cfg();
    const int H = mc.hidden_size;
    const int n_draft = std::max(1, verify_k - 1);
    const int draft_block = std::max(cfg_.draft_block, verify_k);
    const int top_k = std::clamp(cfg_.selector_top_k, 1, 64);
    const int vocab = eng.cfg().vocab;
    Rng rng(12345);

    int anchor = first_tok;
    int n_pending = eng.dflash_taps_dev() ? 1 : 0;
    int done = 0;
    while (done < gen_tokens && eng.pos() + verify_k <= eng.options().max_ctx) {
        noise_ids_.assign((size_t)draft_block, mc.mask_token_id);
        noise_ids_[0] = anchor;
        noise_emb_.resize((size_t)draft_block * (size_t)H);
        eng.dflash_embed_tokens(noise_ids_.data(), draft_block, noise_emb_.data());

        gpu::dptr hidden_d = gpu_.forward(n_pending > 0 ? eng.dflash_taps_dev() : 0, n_pending,
                                          noise_emb_.data(), draft_block, gpu_.cache_len() + n_pending);
        gpu::sync();
        gpu::dptr pred_h_d = hidden_d + (gpu::dptr)((size_t)H * sizeof(f32));
        eng.dflash_project_topk(pred_h_d, n_draft, cfg_.use_selector ? top_k : 1, topk_ids_, topk_vals_);
        if (cfg_.use_selector) {
            draft_hidden_h_.resize((size_t)n_draft * (size_t)H);
            gpu::download(draft_hidden_h_.data(), pred_h_d, draft_hidden_h_.size() * sizeof(f32));
            selector_.walk(draft_hidden_h_.data(), topk_ids_.data(), topk_vals_.data(),
                           n_draft, top_k, anchor, 0.0f, rng, draft_path_, draft_probs_);
        } else {
            draft_path_.assign(topk_ids_.begin(), topk_ids_.begin() + n_draft);
        }

        // Verify greedily with target step_rows
        verify_toks_.resize((size_t)verify_k);
        verify_toks_[0] = anchor;
        for (int i = 0; i < n_draft; i++) verify_toks_[(size_t)(i + 1)] = draft_path_[(size_t)i];
        const LogitCands* cd = eng.step_rows(verify_toks_.data(), verify_k, 0.0f);
        int accepted = 0;
        int bonus = 0;
        bool prefix_alive = true;
        for (int i = 0; i < verify_k; i++) {
            if (i > 0) cd = eng.row_next(0.0f);
            int target_tok = -1;
            if (cd && cd->n > 0) {
                f32 best = cd->val[0];
                target_tok = cd->id[0];
                for (int j = 1; j < cd->n; j++) {
                    if (cd->val[j] > best || (cd->val[j] == best && cd->id[j] < target_tok)) {
                        best = cd->val[j]; target_tok = cd->id[j];
                    }
                }
            } else {
                target_tok = Sampler::argmax(eng.fetch_logits(), vocab);
            }
            if (i < n_draft) {
                int s = std::min(i, 7);
                res.slot_tot[s]++;
                if (target_tok == draft_path_[(size_t)i]) res.slot_hit[s]++;
                if (prefix_alive && target_tok == draft_path_[(size_t)i]) {
                    accepted++;
                    continue;
                }
                prefix_alive = false;
            }
            bonus = target_tok;
            break;
        }
        eng.rows_end();
        res.rounds++;
        res.total_accepted += accepted;
        n_pending = accepted + 1;
        done += accepted + 1;
        anchor = bonus;
    }
    return res;
}

} // namespace nc
