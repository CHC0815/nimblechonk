// radix_cache.cpp — Hybrid Radix State Cache + Message-Level Continuation + NVMe Spillover.
#include "radix/radix_cache.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace nc {
namespace {

constexpr char kDiskIndexMagic[8] = {'N', 'C', 'R', 'X', 'I', 'D', 'X', '1'};

u64 hash_token_ids(const std::vector<int>& ids) {
    u64 h = 0xCBF29CE484222325ull;
    for (int id : ids) {
        u64 v = (u64)(u32)id;
        h ^= v;
        h *= 0x100000001B3ull;
    }
    h ^= (u64)ids.size() * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 33);
}

bool mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' || i + 1 == dir.size()) {
            if (cur == "/") continue;
            struct stat st{};
            if (stat(cur.c_str(), &st) != 0) {
                if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
            }
        }
    }
    return true;
}

std::string strip_json_ws_outside_quotes(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_str = false;
    bool esc = false;
    for (char c : s) {
        if (in_str) {
            out.push_back(c);
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            out.push_back(c);
            if (c == '"') in_str = true;
        }
    }
    return out;
}

} // namespace

bool same_tool_calls(const std::vector<ToolCall>& a, const std::vector<ToolCall>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (strip_space(a[i].name) != strip_space(b[i].name)) return false;
        std::string sa = strip_space(a[i].arguments);
        std::string sb = strip_space(b[i].arguments);
        if (sa == sb) continue;
        if (strip_json_ws_outside_quotes(sa) != strip_json_ws_outside_quotes(sb)) return false;
    }
    return true;
}

void render_messages_tail(const Tekken& tok, const std::vector<ChatMessage>& msgs,
                          size_t first, std::vector<int>& out_ids) {
    for (size_t i = first; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (chat_implied_turn(msgs, i)) out_ids.push_back(tok.eos);
        if (m.role == "tool") chat_tool_result(tok, m.content, out_ids);
        else if (m.role == "user") chat_user(tok, m.content, out_ids);
        else chat_assistant(tok, m, out_ids);
    }
}

void RadixCache::init_disk(const std::string& resolved_dir, const Checkpoint* ck) {
    ck_ = ck;
    has_identity_ = false;
    ck_identity_ = 0;
    disk_entries_.clear();
    disk_used_bytes_ = 0;
    disk_clock_ = 0;
    if (!opts.disk_spillover || resolved_dir.empty()) {
        disk_dir_.clear();
        return;
    }
    disk_dir_ = resolved_dir;
    while (disk_dir_.size() > 1 && disk_dir_.back() == '/') disk_dir_.pop_back();
    if (!mkdir_p(disk_dir_)) {
        fprintf(stderr, "radix: warning: cannot create disk_cache_dir '%s'; disabling NVMe spillover\n",
                disk_dir_.c_str());
        disk_dir_.clear();
        return;
    }
    load_disk_index();
    enforce_disk_budget();
}

u64 RadixCache::ensure_identity() {
    if (!has_identity_ && ck_) {
        ck_identity_ = session_identity(*ck_);
        has_identity_ = true;
    }
    return ck_identity_;
}

std::string RadixCache::entry_path(u64 hash) const {
    char buf[32];
    snprintf(buf, sizeof(buf), "%016llx.ncsess", (unsigned long long)hash);
    return disk_dir_ + "/" + buf;
}

void RadixCache::load_disk_index() {
    disk_entries_.clear();
    disk_used_bytes_ = 0;
    if (disk_dir_.empty()) return;
    std::string idx_path = disk_dir_ + "/index.bin";
    std::ifstream ifs(idx_path, std::ios::binary);
    if (!ifs) return;

    char magic[8] = {};
    u32 count = 0;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!ifs || memcmp(magic, kDiskIndexMagic, 8) != 0 || count > 4096) return;

    bool dirty = false;
    for (u32 i = 0; i < count; ++i) {
        u64 hash = 0, last_used = 0, bytes = 0;
        u32 n_tok = 0;
        ifs.read(reinterpret_cast<char*>(&hash), sizeof(hash));
        ifs.read(reinterpret_cast<char*>(&last_used), sizeof(last_used));
        ifs.read(reinterpret_cast<char*>(&bytes), sizeof(bytes));
        ifs.read(reinterpret_cast<char*>(&n_tok), sizeof(n_tok));
        if (!ifs || n_tok == 0 || n_tok > (1u << 22)) { dirty = true; break; }
        std::vector<int> ids(n_tok);
        ifs.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(n_tok * sizeof(int)));
        if (!ifs) { dirty = true; break; }

        struct stat st{};
        std::string p = entry_path(hash);
        if (stat(p.c_str(), &st) != 0 || st.st_size <= 0) {
            dirty = true;
            continue;
        }
        DiskRadixEntry e;
        e.prefix_hash = hash;
        e.ids = std::move(ids);
        e.bytes = (u64)st.st_size;
        e.last_used = last_used;
        if (last_used > disk_clock_) disk_clock_ = last_used;
        disk_used_bytes_ += e.bytes;
        disk_entries_.push_back(std::move(e));
    }
    if (dirty) save_disk_index();
}

void RadixCache::save_disk_index() const {
    if (disk_dir_.empty()) return;
    std::string tmp = disk_dir_ + "/index.bin.tmp";
    std::string dst = disk_dir_ + "/index.bin";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return;
    u32 count = (u32)disk_entries_.size();
    ofs.write(kDiskIndexMagic, 8);
    ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (const auto& e : disk_entries_) {
        u32 n_tok = (u32)e.ids.size();
        ofs.write(reinterpret_cast<const char*>(&e.prefix_hash), sizeof(e.prefix_hash));
        ofs.write(reinterpret_cast<const char*>(&e.last_used), sizeof(e.last_used));
        ofs.write(reinterpret_cast<const char*>(&e.bytes), sizeof(e.bytes));
        ofs.write(reinterpret_cast<const char*>(&n_tok), sizeof(n_tok));
        if (n_tok > 0) {
            ofs.write(reinterpret_cast<const char*>(e.ids.data()), (std::streamsize)(n_tok * sizeof(int)));
        }
    }
    ofs.flush();
    ofs.close();
    if (ofs) {
        (void)rename(tmp.c_str(), dst.c_str());
    } else {
        (void)unlink(tmp.c_str());
    }
}

void RadixCache::enforce_disk_budget() {
    if (disk_dir_.empty()) return;
    const u64 max_bytes = (opts.disk_cache_max_gb > 0.0)
                              ? (u64)(opts.disk_cache_max_gb * 1024.0 * 1024.0 * 1024.0)
                              : 0ull;
    if (max_bytes == 0) return;
    bool changed = false;
    while (disk_used_bytes_ > max_bytes && !disk_entries_.empty()) {
        size_t oldest = 0;
        for (size_t i = 1; i < disk_entries_.size(); ++i) {
            if (disk_entries_[i].last_used < disk_entries_[oldest].last_used) oldest = i;
        }
        std::string p = entry_path(disk_entries_[oldest].prefix_hash);
        (void)unlink(p.c_str());
        if (disk_used_bytes_ >= disk_entries_[oldest].bytes) disk_used_bytes_ -= disk_entries_[oldest].bytes;
        else disk_used_bytes_ = 0;
        disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)oldest);
        changed = true;
    }
    if (changed) save_disk_index();
}

bool RadixCache::spill_live_to_disk(Engine& eng, std::string* note_out) {
    if (!opts.enabled || !opts.disk_spillover || disk_dir_.empty() || !ck_) return false;
    if ((int)kv_ids.size() < std::max(1, opts.disk_min_tokens)) return false;
    if ((int)kv_ids.size() != eng.pos()) return false;

    const u64 hash = hash_token_ids(kv_ids);
    for (auto& e : disk_entries_) {
        if (e.prefix_hash == hash && e.ids == kv_ids) {
            e.last_used = ++disk_clock_;
            save_disk_index();
            return true;
        }
    }

    SessionMeta meta;
    meta.pos = eng.pos();
    meta.tokens.assign(kv_ids.begin(), kv_ids.end());
    SessionSaveOpts sopt;
    sopt.durable = false;     // cache file: atomic .tmp -> rename, no fsync latency stall
    sopt.unbuffered = true;   // O_DIRECT: never pollutes OS page cache
    SessionStats sst{};
    std::string err;
    std::string path = entry_path(hash);
    if (!session_save(path, ensure_identity(), meta, eng.gdp_cores(), eng.attn_cores(), &err, sopt, &sst)) {
        if (note_out) *note_out = "nvme-radix spill skipped: " + err;
        return false;
    }

    // Remove any existing entry with same hash (collision guard)
    for (size_t i = 0; i < disk_entries_.size(); ++i) {
        if (disk_entries_[i].prefix_hash == hash) {
            if (disk_used_bytes_ >= disk_entries_[i].bytes) disk_used_bytes_ -= disk_entries_[i].bytes;
            else disk_used_bytes_ = 0;
            disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)i);
            break;
        }
    }

    DiskRadixEntry ne;
    ne.prefix_hash = hash;
    ne.ids = kv_ids;
    ne.bytes = sst.file_bytes;
    ne.last_used = ++disk_clock_;
    disk_used_bytes_ += ne.bytes;
    disk_entries_.push_back(std::move(ne));
    enforce_disk_budget();
    save_disk_index();

    if (note_out) {
        char buf[160];
        snprintf(buf, sizeof(buf), "nvme-radix spilled %zu tok (%.1f MB in %.0f ms, %s)",
                 kv_ids.size(), (double)sst.file_bytes / 1048576.0, sst.sec * 1000.0,
                 sst.unbuffered ? "O_DIRECT" : "buffered");
        *note_out = buf;
    }
    return true;
}

size_t RadixCache::evict_ram_checkpoints(size_t keep_count, bool keep_root_only) {
    size_t evicted = 0;
    if (keep_root_only) {
        for (auto it = checkpoints.begin(); it != checkpoints.end();) {
            if (it->label != "root") {
                it = checkpoints.erase(it);
                evicted++;
            } else {
                ++it;
            }
        }
        return evicted;
    }
    while (checkpoints.size() > keep_count) {
        size_t start_idx = (!checkpoints.empty() && checkpoints[0].label == "root" && checkpoints.size() > 1) ? 1 : 0;
        size_t evict_idx = start_idx;
        u64 oldest = checkpoints[start_idx].last_used;
        for (size_t i = start_idx + 1; i < checkpoints.size(); ++i) {
            if (checkpoints[i].last_used < oldest) {
                oldest = checkpoints[i].last_used;
                evict_idx = i;
            }
        }
        checkpoints.erase(checkpoints.begin() + (ptrdiff_t)evict_idx);
        evicted++;
    }
    return evicted;
}

void RadixCache::clear(Engine* eng, DFlash2Gen* dflash) {
    if (eng) eng->reset();
    if (dflash) dflash->reset();
    kv_ids.clear();
    checkpoints.clear();
    last_conv.eos = false;
}

bool RadixCache::extends_last_conv(const Engine& eng, const std::vector<ChatMessage>& msgs,
                                   const std::string& effort, const std::string& tools_json) const {
    if (!opts.enabled || !opts.msg_continue) return false;
    const size_t n = last_conv.msgs.size();
    if (!last_conv.eos || kv_ids.empty() || (int)kv_ids.size() != eng.pos()) return false;
    if (effort != last_conv.effort || tools_json != last_conv.tools_json) return false;
    if (msgs.size() < n + 2) return false;
    for (size_t i = 0; i < n; ++i) {
        if (msgs[i].role != last_conv.msgs[i].role) return false;
        if (strip_space(msgs[i].content) != strip_space(last_conv.msgs[i].content)) return false;
        if (!same_tool_calls(msgs[i].tool_calls, last_conv.msgs[i].tool_calls)) return false;
    }
    const ChatMessage& am = msgs[n];
    if (am.role != "assistant") return false;
    if (strip_space(am.content) != strip_space(last_conv.content)) return false;
    if (!same_tool_calls(am.tool_calls, last_conv.calls)) return false;
    // Crucial for Pi / OpenAI clients that strip reasoning_content on replay
    if (!am.reasoning.empty() && am.reasoning != last_conv.reasoning) return false;
    const std::string& next_role = msgs[n + 1].role;
    if (next_role != "user" && !(next_role == "tool" && !last_conv.calls.empty())) return false;
    return true;
}

void RadixCache::save_checkpoint(Engine& eng, const std::string& preferred_label) {
    if (!opts.enabled || opts.max_checkpoints <= 0) return;
    if ((int)kv_ids.size() < opts.min_checkpoint_tokens || (int)kv_ids.size() != eng.pos()) return;
    for (const auto& ck_item : checkpoints) {
        if (ck_item.ids.size() == kv_ids.size()) return;
    }
    if (!checkpoints.empty() &&
        kv_ids.size() < checkpoints.back().ids.size() + (size_t)std::max(1, opts.checkpoint_stride)) {
        return;
    }
    while ((int)checkpoints.size() >= opts.max_checkpoints) {
        size_t start_idx = (!checkpoints.empty() && checkpoints[0].label == "root" && checkpoints.size() > 1) ? 1 : 0;
        size_t evict_idx = start_idx;
        u64 oldest = checkpoints[start_idx].last_used;
        for (size_t i = start_idx + 1; i < checkpoints.size(); ++i) {
            if (checkpoints[i].last_used < oldest) {
                oldest = checkpoints[i].last_used;
                evict_idx = i;
            }
        }
        checkpoints.erase(checkpoints.begin() + (ptrdiff_t)evict_idx);
    }
    StateCheckpoint sc;
    sc.ids = kv_ids;
    eng.state_save(sc.state);
    sc.hits = 0;
    sc.last_used = ++ckpt_clock;
    if (!preferred_label.empty()) {
        sc.label = preferred_label;
    } else if (checkpoints.empty()) {
        sc.label = "root";
    } else {
        sc.label = "turn-" + std::to_string(turn_seq);
    }
    auto it = std::lower_bound(checkpoints.begin(), checkpoints.end(), sc.ids.size(),
                               [](const StateCheckpoint& a, size_t sz) { return a.ids.size() < sz; });
    checkpoints.insert(it, std::move(sc));
}

size_t RadixCache::resolve_prefix_ids(Engine& eng, DFlash2Gen* dflash,
                                      const std::vector<int>& ids, bool reuse_kv,
                                      std::string& mode_out) {
    if (!reuse_kv || !opts.enabled || ids.empty()) {
        clear(&eng, dflash);
        mode_out = "cold-reset";
        last_mode = mode_out;
        return 0;
    }
    // Tier 2: exact live prefix
    if (!kv_ids.empty()) {
        size_t lim = std::min(kv_ids.size(), ids.size());
        size_t common = 0;
        while (common < lim && kv_ids[common] == ids[common]) common++;
        if (common == ids.size()) common = ids.size() - 1;
        if (common > 0 && common == kv_ids.size() && (int)common == eng.pos()) {
            mode_out = "exact-prefix";
            last_mode = mode_out;
            return common;
        }
    }
    // Tier 3: radix state checkpoint rewind (deepest matching checkpoint)
    int best_idx = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < checkpoints.size(); ++i) {
        const auto& ck_item = checkpoints[i];
        size_t clen = ck_item.ids.size();
        if (clen > 0 && clen < ids.size() && (int)clen <= eng.pos() && clen > best_len) {
            if (std::equal(ck_item.ids.begin(), ck_item.ids.end(), ids.begin())) {
                best_len = clen;
                best_idx = (int)i;
            }
        }
    }
    if (best_idx >= 0) {
        auto& ck_item = checkpoints[(size_t)best_idx];
        eng.rewind(ck_item.state, (int)ck_item.ids.size());
        if (dflash) dflash->rewind((int)ck_item.ids.size());
        kv_ids = ck_item.ids;
        ck_item.hits++;
        ck_item.last_used = ++ckpt_clock;
        size_t kept_len = ck_item.ids.size();
        while (!checkpoints.empty() && checkpoints.back().ids.size() > kept_len) {
            checkpoints.pop_back();
        }
        mode_out = "radix-rewind";
        last_mode = mode_out;
        return kept_len;
    }
    // Tier 3.5: NVMe Radix session spillover restore (before cold-reset!)
    if (opts.disk_spillover && !disk_dir_.empty() && !disk_entries_.empty() && ck_) {
        int best_disk = -1;
        size_t best_dlen = 0;
        for (size_t i = 0; i < disk_entries_.size(); ++i) {
            const auto& de = disk_entries_[i];
            size_t dlen = de.ids.size();
            if (dlen > 0 && dlen < ids.size() && dlen <= (size_t)eng.options().max_ctx && dlen > best_dlen) {
                if (std::equal(de.ids.begin(), de.ids.end(), ids.begin())) {
                    best_dlen = dlen;
                    best_disk = (int)i;
                }
            }
        }
        if (best_disk >= 0) {
            const u64 target_hash = disk_entries_[(size_t)best_disk].prefix_hash;
            // Spill current live conversation first so switching back stays warm on NVMe!
            if ((int)kv_ids.size() >= opts.disk_min_tokens && (int)kv_ids.size() == eng.pos()) {
                spill_live_to_disk(eng);
            }
            // Re-find target_hash in case spill_live_to_disk mutated disk_entries_
            int idx = -1;
            for (size_t i = 0; i < disk_entries_.size(); ++i) {
                if (disk_entries_[i].prefix_hash == target_hash) { idx = (int)i; break; }
            }
            if (idx >= 0) {
                SessionLoadOpts lopt;
                lopt.unbuffered = true;
                lopt.verify_first = true;
                lopt.vocab = eng.cfg().vocab;
                SessionMeta meta;
                SessionStats lst{};
                std::string err;
                const int ho0 = eng.kv_stats().handovers;
                std::string p = entry_path(target_hash);
                if (session_load(p, ensure_identity(), eng.gdp_cores(), eng.attn_cores(), &meta, &err, lopt, &lst)) {
                    eng.restore_pos(meta.pos);
                    if (dflash) dflash->reset();
                    if (eng.kv_stats().handovers == ho0) eng.regrow_slab();
                    kv_ids = disk_entries_[(size_t)idx].ids;
                    checkpoints.clear();
                    last_conv.eos = false;
                    disk_entries_[(size_t)idx].last_used = ++disk_clock_;
                    disk_hits_++;
                    save_disk_index();
                    mode_out = "nvme-radix";
                    last_mode = mode_out;
                    return kv_ids.size();
                } else {
                    // Stale/corrupt or mismatched KV mode: remove entry cleanly
                    (void)unlink(p.c_str());
                    if (disk_used_bytes_ >= disk_entries_[(size_t)idx].bytes)
                        disk_used_bytes_ -= disk_entries_[(size_t)idx].bytes;
                    else
                        disk_used_bytes_ = 0;
                    disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)idx);
                    save_disk_index();
                }
            }
        }
    }

    // Tier 4: cold reset (spill outgoing live conversation >= disk_min_tokens first!)
    if (opts.disk_spillover && !disk_dir_.empty() && (int)kv_ids.size() >= opts.disk_min_tokens &&
        (int)kv_ids.size() == eng.pos()) {
        spill_live_to_disk(eng);
    }
    clear(&eng, dflash);
    mode_out = "cold-reset";
    last_mode = mode_out;
    return 0;
}

std::vector<int> RadixCache::resolve_chat(Engine& eng, DFlash2Gen* dflash, const Tekken& tok, int eos_id,
                                          const std::vector<ChatMessage>& msgs, const std::string& effort,
                                          const std::string& tools_json, size_t& common_out,
                                          std::string& mode_out) {
    turn_seq++;
    std::vector<int> ids;
    // Tier 1: Message-level continuation
    if (extends_last_conv(eng, msgs, effort, tools_json)) {
        ids = kv_ids;
        ids.push_back(eos_id);
        render_messages_tail(tok, msgs, last_conv.msgs.size() + 1, ids);
        common_out = kv_ids.size();
        mode_out = "msg-continue";
        last_mode = mode_out;
    } else {
        ids = build_prompt(tok, msgs, effort, tools_json);
        common_out = resolve_prefix_ids(eng, dflash, ids, true, mode_out);
    }
    last_conv.eos = false;
    return ids;
}

void RadixCache::record_turn(const Engine& eng, const std::vector<ChatMessage>& msgs,
                             const std::string& effort, const std::string& tools_json,
                             const std::string& content, const std::string& reasoning,
                             const std::vector<ToolCall>& calls, bool hit_eos) {
    if (hit_eos && (int)kv_ids.size() == eng.pos()) {
        last_conv.msgs = msgs;
        last_conv.effort = effort;
        last_conv.tools_json = tools_json;
        last_conv.content = content;
        last_conv.reasoning = reasoning;
        last_conv.calls = calls;
        last_conv.eos = true;
    }
}

std::vector<RadixCkptInfo> RadixCache::snapshot() const {
    std::vector<RadixCkptInfo> out;
    out.reserve(checkpoints.size());
    for (const auto& ck_item : checkpoints) {
        RadixCkptInfo ci;
        ci.pos = (int)ck_item.ids.size();
        ci.hits = ck_item.hits;
        ci.label = ck_item.label;
        ci.mb = (double)(ck_item.state.size() * sizeof(f32)) / (1024.0 * 1024.0);
        out.push_back(std::move(ci));
    }
    return out;
}

} // namespace nc
