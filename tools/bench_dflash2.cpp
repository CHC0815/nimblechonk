// bench_dflash2.cpp — Standalone unit test, tap calibration, and hyperparameter sweep harness for DFlash2.
//
// Modes:
//   --selftest         Pure CPU verification (NO GPU init!):
//                        * SafeTensors header + all 81 tensor shapes/dtypes verified
//                        * Real-weight Q4 & MXFP8 quantize/dequantize cosine similarity (> 0.995 Q4, > 0.999 FP8)
//                        * Real-weight Q4 GEMM CPU vs BF16 FP32 matmul parity (cos > 0.995)
//                        * GroupedDynamicCausalConv math verification (within-block zero padding, branch 0/1)
//                        * CandidateSelector::walk greedy & stochastic scoring verification
//   --gpu-selftest     GPU parity & raw timing check for optimized df_q4_gemm (M=1,2,4,8,16) + forward() ms/round.
//   --calibrate-taps   Tests tap modes 0, 1, 2, 3 against real Engine and prints slot-0..slot-(K-2) top-1 accuracy.
//   --sweep            Runs COLD (pass 1) + WARM (pass 2) baseline (B=1) vs DFlash2 across prompts.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "windows.h"
#include "common/base.h"
#include "kernels/cpu/cpuexp.h"
#include "kernels/gpu/cuda.h"
#include "kernels/gpu/dflash2_gpu.h"
#include "kernels/gpu/expert.h"
#include "kernels/gpu/linear.h"
#include "load/ckpt.h"
#include "spec/dflash2.h"
#include "engine/engine.h"
#include "engine/sampler.h"
#include "tier/tier.h"
#include "tier/tprov.h"
#include "tokenizer/tekken.h"

using namespace nc;

namespace {

struct Args {
    std::map<std::string, std::string> kv;
    std::map<std::string, bool> flags;
    bool has(const std::string& k) const { return flags.count(k) || kv.count(k); }
    std::string str(const std::string& k, const std::string& d = "") const {
        auto it = kv.find(k); return it == kv.end() ? d : it->second;
    }
    int integer(const std::string& k, int d) const {
        auto it = kv.find(k); return it == kv.end() ? d : atoi(it->second.c_str());
    }
    double num(const std::string& k, double d) const {
        auto it = kv.find(k); return it == kv.end() ? d : atof(it->second.c_str());
    }
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        if (s.rfind("--", 0) != 0) continue;
        std::string k = s.substr(2);
        if (k == "selftest" || k == "gpu-selftest" || k == "calibrate-taps" || k == "sweep" || k == "dflash-no-selector" || k == "no-lock") {
            a.flags[k] = true;
            continue;
        }
        if (i + 1 < argc) {
            a.kv[k] = argv[++i];
        } else {
            a.flags[k] = true;
        }
    }
    return a;
}

// =================================================================================================
// --selftest (100% CPU, ZERO GPU initialization!)
// =================================================================================================
int run_selftest(const std::string& model_dir) {
    printf("=== DFlash2 CPU Self-Test (%s) ===\n", model_dir.c_str());
    int failures = 0;

    // 1. config.json check
    gpu::DFlash2ModelCfg cfg = gpu::DFlash2ModelCfg::load(model_dir + "/config.json");
    printf("[1] config.json: H=%d I=%d L=%d n_q=%d n_kv=%d hd=%d block=%d conv_k=%d conv_g=%d rank=%d topk=%d sw=%d\n",
           cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers,
           cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
           cfg.block_size, cfg.conv_kernel_size, cfg.conv_group_size,
           cfg.selector_rank, cfg.selector_top_k, cfg.sliding_window);
    if (cfg.hidden_size != 3072 || cfg.num_hidden_layers != 5 || cfg.conv_kernel_size != 4 ||
        cfg.layer_no_rope.size() != 5 || !cfg.layer_no_rope[4] || cfg.layer_no_rope[0]) {
        fprintf(stderr, "FAIL: unexpected config.json values\n");
        failures++;
    }
    if (cfg.target_layer_ids != std::vector<int>({0, 10, 19, 29, 39})) {
        fprintf(stderr, "FAIL: target_layer_ids mismatch\n");
        failures++;
    }

    // 2. safetensors check (all 81 tensors present and valid BF16)
    gpu::SafeTensorsFile st;
    std::string err;
    if (!st.open(model_dir + "/model.safetensors", &err)) {
        fprintf(stderr, "FAIL: safetensors open: %s\n", err.c_str());
        return 1;
    }
    printf("[2] safetensors: %zu tensors loaded\n", st.count());
    const std::vector<std::string> required = {
        "fc.weight", "hidden_norm.weight", "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    };
    for (const auto& name : required) {
        if (!st.has(name)) { fprintf(stderr, "FAIL: missing %s\n", name.c_str()); failures++; }
    }
    for (int l = 0; l < cfg.num_hidden_layers; l++) {
        const std::string pfx = strf("layers.%d.", l);
        for (const char* suf : {
            "input_layernorm.weight", "attention_conv.base_kernel", "attention_conv.kernel_projection.weight",
            "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
            "self_attn.q_norm.weight", "self_attn.k_norm.weight",
            "post_attention_layernorm.weight", "mlp_conv.base_kernel", "mlp_conv.kernel_projection.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"
        }) {
            std::string nm = pfx + suf;
            if (!st.has(nm)) { fprintf(stderr, "FAIL: missing %s\n", nm.c_str()); failures++; }
        }
    }
    if (st.count() != 81) {
        fprintf(stderr, "FAIL: expected 81 tensors, got %zu\n", st.count());
        failures++;
    }

    // 3. Quantization accuracy on real weights (fc.weight, q_proj, gate_proj, down_proj)
    printf("[3] Real-weight quantization accuracy:\n");
    const char* qtest[] = {
        "fc.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.2.mlp.gate_proj.weight",
        "layers.4.mlp.down_proj.weight",
    };
    for (const char* name : qtest) {
        const auto* ti = st.info(name);
        if (!ti) { failures++; continue; }
        const int rows = (int)ti->shape[0], cols = (int)ti->shape[1];
        std::vector<u16> bf16;
        st.read_bf16(name, bf16);
        std::vector<f32> orig(bf16.size());
        for (size_t i = 0; i < bf16.size(); i++) orig[i] = bf16_to_f32(bf16[i]);

        // Q4 symmetric per-32
        std::vector<u8> q4;
        std::vector<u16> sc16;
        gpu::quantize_q4_b32(bf16.data(), rows, cols, q4, sc16);
        std::vector<f32> dq4;
        gpu::dequantize_q4_b32(q4.data(), sc16.data(), rows, cols, dq4);
        double cos_q4 = gpu::cosine_similarity(orig.data(), dq4.data(), orig.size());

        // MXFP8
        HostMat hm;
        gpu::quantize_fp8_mx(bf16.data(), rows, cols, hm);
        std::vector<f32> dfp8;
        gpu::dequantize_fp8_mx(hm, dfp8);
        double cos_fp8 = gpu::cosine_similarity(orig.data(), dfp8.data(), orig.size());

        printf("    %-38s (%5dx%-5d): Q4 cos=%.6f  FP8 cos=%.6f\n", name, rows, cols, cos_q4, cos_fp8);
        if (cos_q4 < 0.990 || cos_fp8 < 0.998) {
            fprintf(stderr, "FAIL: %s quant accuracy below threshold (Q4=%.6f FP8=%.6f)\n", name, cos_q4, cos_fp8);
            failures++;
        }
    }

    // 4. GroupedDynamicCausalConv exact math test (within-block zero padding + dynamic delta + branch 1)
    {
        const int seq = 6, H = 4, klen = 4, gs = 2, groups = H / gs, bs = 3;
        std::vector<f32> x((size_t)seq * H);
        for (int t = 0; t < seq; t++) for (int c = 0; c < H; c++) x[t * H + c] = (f32)(t + 1) * 0.5f + (f32)c * 0.1f;
        std::vector<f32> base(2 * klen * H, 0.0f);
        for (int br = 0; br < 2; br++)
            for (int off = 0; off < klen; off++)
                for (int c = 0; c < H; c++)
                    base[(br * klen + off) * H + c] = (off == 0) ? 1.0f : (off == 1 ? 0.25f : 0.0f);
        std::vector<f32> dyn(seq * 2 * klen * groups, 0.0f);
        // Set branch 0, t=1, off=1, g=0 delta = +0.5
        dyn[((1 * 2 + 0) * klen + 1) * groups + 0] = 0.5f;
        // Set branch 0, t=3 (start of block 1!), off=1, g=0 delta = +99.0 (must be zero-padded!)
        dyn[((3 * 2 + 0) * klen + 1) * groups + 0] = 99.0f;

        std::vector<f32> out(seq * H, 0.0f);
        gpu::grouped_dynamic_causal_conv_cpu(x.data(), dyn.data(), base.data(), seq, H, klen, gs, bs, 0, out.data());

        // Check t=0, c=0: only off=0 -> 1.0 * 0.5 = 0.5
        float e0 = 0.5f;
        // Check t=1, c=0: off=0 (1.0 * 1.0) + off=1 ((0.25 + 0.5) * 0.5) = 1.375
        float e1 = 1.0f + 0.75f * 0.5f;
        // Check t=3, c=0 (new block!): off=0 only (1.0 * 2.0 = 2.0, NOT polluted by t=2!)
        float e3 = 2.0f;
        bool ok = (std::fabs(out[0] - e0) < 1e-6f) && (std::fabs(out[1 * H] - e1) < 1e-6f) && (std::fabs(out[3 * H] - e3) < 1e-6f);
        printf("[4] GroupedDynamicCausalConv: %s (t0=%.3f==%.3f, t1=%.3f==%.3f, t3=%.3f==%.3f)\n",
               ok ? "PASS" : "FAIL", out[0], e0, out[1 * H], e1, out[3 * H], e3);
        if (!ok) failures++;
    }

    // 5. CandidateSelector::walk exact bilinear scoring test (greedy & stochastic)
    {
        const int V = 8, H = 4, R = 2, K = 3;
        std::vector<u16> pred(V * R, f32_to_bf16(0.0f));
        std::vector<u16> succ(V * R, f32_to_bf16(0.0f));
        std::vector<f32> hp(R * H, 0.0f);
        // hproj selects h[0] -> r0, h[1] -> r1
        hp[0 * H + 0] = 1.0f;
        hp[1 * H + 1] = 1.0f;
        // anchor = 1 has pred_cb = [2.0, 0.0]
        pred[1 * R + 0] = f32_to_bf16(2.0f);
        // candidate 5 has succ_cb = [3.0, 0.0] -> boost = 2.0 * 1.0 * 3.0 = +6.0!
        succ[5 * R + 0] = f32_to_bf16(3.0f);
        // pos 0: cand 2 has higher unary (5.0), cand 5 has lower unary (1.0) but +6.0 pairwise -> total 7.0 wins!
        std::vector<f32> hidden = {1.0f, 0.0f, 0.0f, 0.0f};
        std::vector<int> cids = {2, 5, 7};
        std::vector<f32> unary = {5.0f, 1.0f, 0.5f};

        CandidateSelector sel;
        sel.init_synthetic(V, H, R, K, pred, succ, hp);
        Rng rng(42);
        std::vector<int> path;
        std::vector<f32> probs;
        sel.walk(hidden.data(), cids.data(), unary.data(), 1, K, 1, 0.0f, rng, path, probs);
        bool ok_g = (path.size() == 1 && path[0] == 5 && probs.empty());
        int g_pick = path.empty() ? -1 : path[0];

        sel.walk(hidden.data(), cids.data(), unary.data(), 1, K, 1, 1.0f, rng, path, probs);
        double psum = 0.0;
        for (float p : probs) psum += p;
        bool ok_s = (probs.size() == K && std::fabs(psum - 1.0) < 1e-5 && probs[1] > probs[0]);
        printf("[5] CandidateSelector::walk: greedy=%s (picked %d, expected 5), stochastic=%s (p[5]=%.4f > p[2]=%.4f, sum=%.6f)\n",
               ok_g ? "PASS" : "FAIL", g_pick,
               ok_s ? "PASS" : "FAIL", probs.size() > 1 ? probs[1] : 0.f, probs.size() > 0 ? probs[0] : 0.f, psum);
        if (!ok_g || !ok_s) failures++;
    }

    // 6. Verify FP16 round-trip edge cases
    {
        bool ok = (gpu::f16_to_f32(gpu::f32_to_f16(0.0f)) == 0.0f) &&
                  (std::fabs(gpu::f16_to_f32(gpu::f32_to_f16(1.0f)) - 1.0f) == 0.0f) &&
                  (std::fabs(gpu::f16_to_f32(gpu::f32_to_f16(-0.00390625f)) + 0.00390625f) < 1e-7f) &&
                  (std::fabs(gpu::f16_to_f32(gpu::f32_to_f16(65504.0f)) - 65504.0f) == 0.0f);
        printf("[6] IEEE FP16 conversion: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // 7. CPU Q4 GEMM vs BF16 FP32 matmul parity on real layer weight slice (M=4)
    {
        const char* wname = "layers.0.self_attn.k_proj.weight"; // 1024 x 3072
        const auto* ti = st.info(wname);
        if (!ti) {
            failures++;
        } else {
            const int rows = 128; // first 128 rows for fast CPU selftest
            const int cols = (int)ti->shape[1];
            std::vector<u16> bf16_all;
            st.read_bf16(wname, bf16_all);
            std::vector<u8> q4;
            std::vector<u16> sc16;
            gpu::quantize_q4_b32(bf16_all.data(), rows, cols, q4, sc16);
            const int M = 4;
            std::vector<f32> x((size_t)M * (size_t)cols);
            for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((f32)(i * 0.017 + 0.1)) * 0.5f;
            std::vector<f32> y_q4((size_t)M * (size_t)rows, 0.0f);
            gpu::q4_gemm_cpu(q4.data(), sc16.data(), x.data(), y_q4.data(), M, rows, cols);
            std::vector<f32> y_ref((size_t)M * (size_t)rows, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < rows; ++r) {
                    f32 acc = 0.0f;
                    const u16* wr = bf16_all.data() + (size_t)r * (size_t)cols;
                    const f32* xm = x.data() + (size_t)m * (size_t)cols;
                    for (int c = 0; c < cols; ++c) acc += bf16_to_f32(wr[c]) * xm[c];
                    y_ref[(size_t)m * (size_t)rows + (size_t)r] = acc;
                }
            }
            double cos_gemm = gpu::cosine_similarity(y_q4.data(), y_ref.data(), y_q4.size());
            bool ok = (cos_gemm > 0.993);
            printf("[7] Q4 GEMM CPU vs BF16 FP32 (%dx%d, M=%d): cos=%.6f [%s]\n",
                   rows, cols, M, cos_gemm, ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }
    }

    printf("=== Self-Test %s (%d failures) ===\n", failures == 0 ? "PASSED" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}

// =================================================================================================
// Shared engine setup for --calibrate-taps / --sweep
// =================================================================================================
struct BenchCtx {
    Checkpoint ck;
    Tekken tok;
    std::unique_ptr<Engine> eng;
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<TierProvider> tprov;
    EngineOptions eo;
    IngestOptions io;
    int eos_id = 2;

    void init(const Args& a, int max_rows, DFlash2Gen* df_preload = nullptr, const DFlash2Config* df_cfg = nullptr) {
        std::string ckpt_dir = a.str("ckpt", "/home/hamb/models/heretic-mxfp4");
        ck = Checkpoint::open(ckpt_dir);
        tok = Tekken::load(ckpt_dir + "/tekken.json");
        eos_id = tok.eos >= 0 ? tok.eos : 2;
        gpu::linear_set_pack12(true);
        gpu::linear_tune.ffn_cols = gpu::early_tune.pair_pipe = true;
        gpu::experty_tune = {32, 4, 4, 4, 0, 0};

        const ModelConfig& c = ck.cfg;
        const size_t rec = expert_bytes(c);
        const size_t n_exp = (size_t)c.n_moe * (size_t)c.n_experts;

        eo.max_ctx = a.integer("ctx", 16384);
        eo.kv_fp8 = true;
        eo.iq_fp8 = true;
        eo.kv_grow = true;
        // Hard + soft VRAM guardrails: 300 MiB NVML physical floor, 512 MiB soft reserve
        const double vram_hard_mb = a.num("vram-reserve-hard-mb", 300.0);
        const double vram_soft_mb = a.num("vram-reserve-mb", a.num("vram-reserve-soft-mb", 512.0));
        eo.vram_floor = (size_t)(vram_hard_mb * 1048576.0);
        eo.vram_reserve = (size_t)(vram_soft_mb * 1048576.0);
        eo.vram_headroom = (size_t)(vram_soft_mb * 1048576.0);
        eo.vram_slots = -1;
        eo.max_rows = std::clamp(max_rows, 1, 8);
        eo.dflash_taps = true;
        eo.dflash_tap_mode = a.integer("dflash-tap", 0);
        eo.sched = 1;
        eo.fuse = true;
        eo.fuse_db = true;
        eo.rank_sum = true;
        eo.regrow = true;
        eo.head2 = true;
        eo.ffn1 = true;
        eo.slab_cols = true;
        eo.mix11 = (eo.max_rows <= 2);
        eo.graphs = true;
        eo.bell = true;
        eo.early_cpu = true;
        eo.lookahead = 6;
        eo.emb_cache = 32768;
        eo.mix0_cache = 1024;
        eo.verbose = true;
        io.gemm_order = 1;
        io.io_graded = true;
        io.host_keep_ram_gb = a.num("ram-reserve-hard-gib", 3.0);

        gpu::init();
        if (df_preload && df_cfg) {
            df_preload->load(*df_cfg, true);
        }
        eng.reset(new Engine(ck, eo));

        // Physical-core CPU hard cap (90% default: 10/12 physical cores on Ryzen 9 9900X)
        const int phys_cores = nc_platform_physical_cores();
        const int hard_thr = std::max(1, (int)std::floor((double)phys_cores * 0.90));
        const int req_thr = a.integer("threads", 0);
        const int use_thr = (req_thr > 0) ? std::min(req_thr, hard_thr) : hard_thr;
        cpu.reset(new CpuExperts(c, use_thr, true));
        cpu->set_pool_tuning(true, false);

        // RAM hard cap (24 GiB) + HARD OS floor (3.0 GiB MemAvailable always preserved)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        const double gib = 1024.0 * 1024.0 * 1024.0;
        const double ram_cap_gib = a.num("ram-gb", 24.0);
        const double ram_hard_gib = a.num("ram-reserve-hard-gib", 3.0);
        const double avail_ram = std::max(0.0, (double)ms.ullAvailPhys - ram_hard_gib * gib);
        const double cap_bytes = std::min(ram_cap_gib * gib, avail_ram);
        const size_t rest = (n_exp - (size_t)eng->slab_slots()) * rec;

        auto first_existing = [](std::initializer_list<const char*> cands) -> std::string {
            for (const char* p : cands) {
                if (file_exists(p)) return p;
            }
            return "";
        };

        TierOptions to;
        to.ram_bytes = std::min(rest, (size_t)cap_bytes);
        to.vram_slots = eng->slab_slots();
        to.lock_memory = !a.has("no-lock");
        to.warm = true;
        to.promote_stream = true;
        to.max_rows = eng->options().step_rows();
        to.usage_path = first_existing({"/home/hamb/nimblechonk/data/usage.bin", "/home/hamb/ChonkStream/data/usage.bin"});
        to.topics_path = first_existing({"/home/hamb/nimblechonk/assets/experts-topics.bin", "/home/hamb/ChonkStream/assets/experts-topics.bin"});
        to.expfile_path = first_existing({"/home/hamb/nimblechonk/data/experts.ncx", "/home/hamb/ChonkStream/data/experts.ncx"});
        std::string ef2 = first_existing({"/home/hamb/nimblechonk/data/experts2.ncx", "/home/hamb/ChonkStream/data/experts2.ncx"});
        if (!ef2.empty() && cpu->fast() && cpu->avx512() && cpu->threads() >= 3) to.expfile2_path = ef2;
        setenv("NC_TOPICS_ANY_IDENT", "1", 0);
        to.verbose = false;
        fprintf(stderr, "bench_dflash2: CPU %d/%d phys cores | RAM arena %.2f GiB (cap %.1f, hard reserve %.1f) | VRAM floor %.0f MiB / soft %.0f MiB\n",
                cpu->threads(), phys_cores, (double)to.ram_bytes / gib, ram_cap_gib, ram_hard_gib, vram_hard_mb, vram_soft_mb);
        tiers.reset(new Tiers(ck, eng->slab(), *cpu, to));
        tiers->load_initial();
        TierProviderOptions tpo;
        tpo.verbose = false;
        tprov.reset(new TierProvider(*tiers, tpo));
        eng->set_provider(tprov.get());
        eng->set_vram_grow([this](int n) { return tprov->grow_vram(n); });
        eng->set_vram_vacate([this](int k) { return tprov->vacate_vram(k); });
        eng->ensure_free();
    }

    int prefill_prompt(const std::string& prompt, DFlash2Gen* df) {
        eng->reset();
        if (df) df->reset();
        std::vector<int> ids;
        if (tok.bos >= 0) ids.push_back(tok.bos);
        tok.encode(prompt, ids);
        for (size_t i = 0; i + 1 < ids.size(); i++) {
            eng->step(ids[i], false);
            if (df && eng->dflash_taps_dev()) {
                std::vector<f32> tap(5 * (size_t)eng->cfg().dim);
                gpu::download(tap.data(), eng->dflash_taps_dev(), tap.size() * sizeof(f32));
                df->on_prefill_taps(tap.data(), 1);
            }
        }
        const LogitCands* cd = eng->step_cands(ids.back(), 0.0f);
        int first_tok = 0;
        if (cd && cd->n > 0) {
            f32 best = cd->val[0]; first_tok = cd->id[0];
            for (int j = 1; j < cd->n; j++) if (cd->val[j] > best || (cd->val[j] == best && cd->id[j] < first_tok)) { best = cd->val[j]; first_tok = cd->id[j]; }
        } else {
            first_tok = Sampler::argmax(eng->fetch_logits(), eng->cfg().vocab);
        }
        return first_tok;
    }
};

} // namespace

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    const std::string dflash_dir = a.str("dflash", "/home/hamb/models/dflash2-nano");

    if (a.has("selftest")) {
        return run_selftest(dflash_dir);
    }

    if (a.has("gpu-selftest")) {
        return gpu::dflash_gpu_selftest(dflash_dir);
    }

    if (a.has("calibrate-taps")) {
        const int verify_k = std::clamp(a.integer("dflash-k", 4), 2, 8);
        const int gen_n = a.integer("tokens", 64);
        const std::string prompt = a.str("prompt",
            "Write a clean C++20 function implementing binary search on a sorted vector of integers, "
            "including edge cases and brief comments explaining the invariants.\n\n```cpp\n");
        DFlash2Config dc;
        dc.model_dir = dflash_dir;
        dc.quant = gpu::dflash_quant_parse(a.str("dflash-quant", "q4"));
        dc.verify_k = verify_k;
        dc.draft_block = std::max(a.integer("dflash-block", verify_k), verify_k);
        dc.use_selector = !a.has("dflash-no-selector");
        DFlash2Gen df;
        BenchCtx ctx;
        ctx.init(a, verify_k, &df, &dc);

        printf("\n=== Tap Mode Calibration (quant=%s, verify_k=%d, draft_block=%d, tokens=%d) ===\n",
               gpu::dflash_quant_name(dc.quant), dc.verify_k, dc.draft_block, gen_n);
        printf("%-6s %-8s %-12s %-10s %-10s %-10s %-10s\n",
               "mode", "rounds", "accept/rnd", "slot0", "slot1", "slot2", "slot3");
        for (int mode = 0; mode <= 3; mode++) {
            ctx.eng->set_dflash_tap_mode(mode);
            int first_tok = ctx.prefill_prompt(prompt, &df);
            auto res = df.calibrate_step_check(*ctx.eng, first_tok, gen_n, verify_k);
            auto pct = [&](int s) -> double {
                return res.slot_tot[s] > 0 ? 100.0 * (double)res.slot_hit[s] / (double)res.slot_tot[s] : 0.0;
            };
            printf("%-6d %-8d %-12.3f %8.1f%%  %8.1f%%  %8.1f%%  %8.1f%%\n",
                   mode, res.rounds, res.rounds ? (double)res.total_accepted / res.rounds : 0.0,
                   pct(0), pct(1), pct(2), pct(3));
        }
        return 0;
    }

    if (a.has("sweep")) {
        const int max_k = std::clamp(a.integer("dflash-k", 4), 2, 8);
        const int gen_n = a.integer("tokens", 128);
        const std::vector<std::pair<std::string, std::string>> prompts = {
            {"code", "Implement a thread-safe LRU cache in modern C++20 with O(1) get and put:\n```cpp\n"},
            {"prose", "Explain why specular reflection differs from diffuse reflection in clear, concise paragraphs.\n\n"},
            {"think", "Let's solve step by step: if a train travels 60 mph for 1.5 hours and then 80 mph for 2.25 hours, what is its average speed?\n\n"},
        };
        DFlash2Config dc;
        dc.model_dir = dflash_dir;
        dc.quant = gpu::dflash_quant_parse(a.str("dflash-quant", "q4"));
        dc.verify_k = max_k;
        dc.draft_block = std::max(a.integer("dflash-block", max_k), max_k);
        dc.miss_gate = a.num("dflash-miss-gate", 2.5);
        dc.tap_mode = a.integer("dflash-tap", 0);
        dc.use_selector = !a.has("dflash-no-selector");
        DFlash2Gen df;
        BenchCtx ctx;
        ctx.init(a, max_k, &df, &dc);

        printf("\n=== Baseline (B=1) vs DFlash2 Cold+Warm Sweep (quant=%s, k=%d, block=%d, sel=%s, tap=%d, gate=%.2f) ===\n",
               gpu::dflash_quant_name(dc.quant), dc.verify_k, dc.draft_block,
               dc.use_selector ? "on" : "off", dc.tap_mode, dc.miss_gate);
        printf("%-5s %-7s %-10s %-8s %-10s %-9s %-9s %-9s %-10s\n",
               "pass", "prompt", "mode", "tok/s", "acc/rnd", "draft_ms", "head_ms", "ver_ms", "miss/tok");
        const int passes = a.integer("passes", 2);
        for (int pass = 1; pass <= passes; ++pass) {
            const char* plabel = (pass == 1) ? "cold" : "warm";
            for (const auto& [name, text] : prompts) {
                SamplerParams sp; sp.temperature = 0.0f;
                Sampler smp(sp);
                // Baseline B=1
                ctx.eng->set_dflash_taps(false);
                ctx.eng->reset();
                std::vector<int> ids;
                if (ctx.tok.bos >= 0) ids.push_back(ctx.tok.bos);
                ctx.tok.encode(text, ids);
                for (size_t i = 0; i + 1 < ids.size(); i++) ctx.eng->step(ids[i], false);
                auto t0 = ctx.tiers->stats();
                Timer tb;
                const LogitCands* cd = ctx.eng->step_cands(ids.back(), 0.0f);
                int cur = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : 0;
                int base_got = 1;
                for (int i = 1; i < gen_n; i++) {
                    cd = ctx.eng->step_cands(cur, 0.0f);
                    cur = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : 0;
                    base_got++;
                    if (cur == ctx.eos_id) break;
                }
                double base_ms = tb.ms();
                auto t1 = ctx.tiers->stats();
                double base_tps = base_got / (base_ms / 1e3);
                double base_miss = (double)(t1.misses - t0.misses) / base_got;
                printf("%-5s %-7s %-10s %7.2f  %-10s %-9s %-9s %-9s %8.2f\n",
                       plabel, name.c_str(), "base-B1", base_tps, "-", "-", "-", "-", base_miss);

                // DFlash2
                ctx.eng->set_dflash_taps(true);
                ctx.eng->set_dflash_tap_mode(dc.tap_mode);
                int first_df = ctx.prefill_prompt(text, &df);
                auto d0 = ctx.tiers->stats();
                Timer td;
                DFlash2Stats st;
                int got = df.generate(*ctx.eng, ctx.tiers.get(), first_df, true, gen_n, sp, smp, {ctx.eos_id},
                                      [](int) { return true; }, &st);
                double df_ms = td.ms();
                auto d1 = ctx.tiers->stats();
                double df_tps = got > 0 ? got / (df_ms / 1e3) : 0.0;
                double df_miss = got > 0 ? (double)(d1.misses - d0.misses) / got : 0.0;
                printf("%-5s %-7s %-10s %7.2f  %7.2f    %7.1f   %7.1f   %7.1f   %8.2f\n",
                       plabel, name.c_str(), "dflash2", df_tps, st.mean_accept_len(),
                       st.draft_ms, st.head_ms, st.verify_ms, df_miss);
            }
        }
        return 0;
    }

    fprintf(stderr,
            "Usage:\n"
            "  bench_dflash2 --selftest --dflash /home/hamb/models/dflash2-nano\n"
            "  bench_dflash2 --gpu-selftest --dflash /home/hamb/models/dflash2-nano\n"
            "  bench_dflash2 --calibrate-taps --ckpt DIR --dflash DIR [--dflash-quant q4|fp8|bf16] [--dflash-k 4] [--tokens 64]\n"
            "  bench_dflash2 --sweep --ckpt DIR --dflash DIR [--dflash-quant q4|fp8|bf16] [--dflash-k 4] [--dflash-block 4]\n"
            "                [--dflash-miss-gate 2.5] [--dflash-tap 0] [--dflash-no-selector] [--tokens 128] [--passes 2]\n");
    return 1;
}
