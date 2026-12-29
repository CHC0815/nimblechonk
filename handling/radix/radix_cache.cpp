// radix_cache.cpp — Multi-Branch Compressed-Edge Radix Trie + Message-Level Continuation + NVMe Spillover.
#include "radix/radix_cache.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>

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

RadixCache::RadixCache() : root_(std::make_unique<RadixNode>()) {}

// =================================================================================================
// Multi-Branch Compressed-Edge Radix Trie helpers
// =================================================================================================

RadixNode* RadixCache::trie_insert_path(const std::vector<int>& ids) {
    if (!root_) root_ = std::make_unique<RadixNode>();
    RadixNode* cur = root_.get();
    size_t pos = 0;
    const size_t n = ids.size();

    while (pos < n) {
        RadixNode* match_child = nullptr;
        size_t match_idx = 0;
        for (size_t i = 0; i < cur->children.size(); ++i) {
            if (!cur->children[i]->edge_ids.empty() && cur->children[i]->edge_ids[0] == ids[pos]) {
                match_child = cur->children[i].get();
                match_idx = i;
                break;
            }
        }
        if (!match_child) {
            auto leaf = std::make_unique<RadixNode>();
            leaf->edge_ids.assign(ids.begin() + (ptrdiff_t)pos, ids.end());
            leaf->depth = n;
            leaf->parent = cur;
            RadixNode* raw = leaf.get();
            cur->children.push_back(std::move(leaf));
            return raw;
        }
        const auto& edge = match_child->edge_ids;
        size_t k = 0;
        const size_t lim = std::min(edge.size(), n - pos);
        while (k < lim && edge[k] == ids[pos + k]) ++k;

        if (k == edge.size()) {
            // Matched entire compressed edge; descend
            pos += k;
            cur = match_child;
            continue;
        }
        // Split compressed edge at k: cur -> mid (edge[0..k)) -> { old child (edge[k..]), optional new leaf }
        auto mid = std::make_unique<RadixNode>();
        mid->edge_ids.assign(edge.begin(), edge.begin() + (ptrdiff_t)k);
        mid->depth = cur->depth + k;
        mid->parent = cur;

        std::unique_ptr<RadixNode> old_child = std::move(cur->children[match_idx]);
        old_child->edge_ids.erase(old_child->edge_ids.begin(), old_child->edge_ids.begin() + (ptrdiff_t)k);
        old_child->parent = mid.get();

        RadixNode* mid_raw = mid.get();
        mid->children.push_back(std::move(old_child));
        cur->children[match_idx] = std::move(mid);

        pos += k;
        if (pos == n) return mid_raw;

        auto leaf = std::make_unique<RadixNode>();
        leaf->edge_ids.assign(ids.begin() + (ptrdiff_t)pos, ids.end());
        leaf->depth = n;
        leaf->parent = mid_raw;
        RadixNode* raw = leaf.get();
        mid_raw->children.push_back(std::move(leaf));
        return raw;
    }
    return cur;
}

RadixNode* RadixCache::trie_find_deepest_state(const std::vector<int>& ids, size_t max_depth) const {
    if (!root_) return nullptr;
    RadixNode* cur = root_.get();
    RadixNode* best = nullptr;
    size_t pos = 0;
    const size_t n = std::min(ids.size(), max_depth);

    while (pos < n) {
        RadixNode* next = nullptr;
        for (const auto& ch : cur->children) {
            if (!ch->edge_ids.empty() && ch->edge_ids[0] == ids[pos]) {
                next = ch.get();
                break;
            }
        }
        if (!next) break;
        const auto& edge = next->edge_ids;
        if (pos + edge.size() > n) break;
        if (!std::equal(edge.begin(), edge.end(), ids.begin() + (ptrdiff_t)pos)) break;
        pos += edge.size();
        cur = next;
        if (cur->has_state() && cur->depth <= max_depth) {
            best = cur;
        }
    }
    return best;
}

void RadixCache::trie_collect_stateful(const RadixNode* n, std::vector<const RadixNode*>& out) const {
    if (!n) return;
    if (n->has_state()) out.push_back(n);
    for (const auto& ch : n->children) trie_collect_stateful(ch.get(), out);
}

void RadixCache::trie_collect_stateful_mut(RadixNode* n, std::vector<RadixNode*>& out) {
    if (!n) return;
    if (n->has_state()) out.push_back(n);
    for (auto& ch : n->children) trie_collect_stateful_mut(ch.get(), out);
}

void RadixCache::trie_prune_empty(RadixNode* n) {
    while (n && n != root_.get()) {
        RadixNode* p = n->parent;
        if (!n->has_state() && n->children.empty()) {
            // Remove empty leaf from parent
            auto& sibs = p->children;
            for (auto it = sibs.begin(); it != sibs.end(); ++it) {
                if (it->get() == n) { sibs.erase(it); break; }
            }
            n = p;
            continue;
        }
        if (!n->has_state() && n->children.size() == 1) {
            // Merge redundant internal node with its single child to keep edges compressed
            std::unique_ptr<RadixNode> only = std::move(n->children[0]);
            std::vector<int> merged;
            merged.reserve(n->edge_ids.size() + only->edge_ids.size());
            merged.insert(merged.end(), n->edge_ids.begin(), n->edge_ids.end());
            merged.insert(merged.end(), only->edge_ids.begin(), only->edge_ids.end());
            only->edge_ids = std::move(merged);
            only->parent = p;
            for (auto& slot : p->children) {
                if (slot.get() == n) { slot = std::move(only); break; }
            }
            break;
        }
        break;
    }
}

void RadixCache::trie_reconstruct_ids(const RadixNode* n, std::vector<int>& out) {
    std::vector<const RadixNode*> chain;
    for (const RadixNode* cur = n; cur && cur->parent; cur = cur->parent) {
        chain.push_back(cur);
    }
    out.clear();
    out.reserve(n ? n->depth : 0);
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        out.insert(out.end(), (*it)->edge_ids.begin(), (*it)->edge_ids.end());
    }
}

size_t RadixCache::trie_count_nodes(const RadixNode* n) {
    if (!n) return 0;
    size_t c = 1;
    for (const auto& ch : n->children) c += trie_count_nodes(ch.get());
    return c;
}

size_t RadixCache::stateful_node_count() const {
    std::vector<const RadixNode*> v;
    trie_collect_stateful(root_.get(), v);
    return v.size();
}

size_t RadixCache::trie_node_count() const {
    return trie_count_nodes(root_.get());
}

// =================================================================================================
// Tier 3.5 NVMe Spillover
// =================================================================================================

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

    // Load optional sidecar conv.bin so nvme-msg-continue survives server restarts!
    std::ifstream cfs(disk_dir_ + "/conv.bin", std::ios::binary);
    if (cfs) {
        char cmagic[8] = {};
        u32 ccount = 0;
        cfs.read(cmagic, 8);
        cfs.read(reinterpret_cast<char*>(&ccount), sizeof(ccount));
        auto read_str = [&](std::string& s) -> bool {
            u32 len = 0;
            cfs.read(reinterpret_cast<char*>(&len), sizeof(len));
            if (!cfs || len > (32u << 20)) return false;
            s.resize(len);
            if (len > 0) cfs.read(&s[0], (std::streamsize)len);
            return (bool)cfs;
        };
        auto read_calls = [&](std::vector<ToolCall>& calls) -> bool {
            u32 nc = 0;
            cfs.read(reinterpret_cast<char*>(&nc), sizeof(nc));
            if (!cfs || nc > 1024) return false;
            calls.resize(nc);
            for (u32 j = 0; j < nc; ++j) {
                if (!read_str(calls[j].name) || !read_str(calls[j].arguments)) return false;
            }
            return true;
        };
        if (cfs && memcmp(cmagic, "NCRXCNV1", 8) == 0 && ccount <= 4096) {
            for (u32 i = 0; i < ccount; ++i) {
                u64 hash = 0;
                u32 n_msgs = 0;
                u8 eos_b = 0;
                cfs.read(reinterpret_cast<char*>(&hash), sizeof(hash));
                cfs.read(reinterpret_cast<char*>(&eos_b), 1);
                cfs.read(reinterpret_cast<char*>(&n_msgs), sizeof(n_msgs));
                if (!cfs || n_msgs > 65536) break;
                SavedConv sc;
                sc.eos = (eos_b != 0);
                if (!read_str(sc.effort) || !read_str(sc.tools_json) ||
                    !read_str(sc.content) || !read_str(sc.reasoning) ||
                    !read_calls(sc.calls)) break;
                sc.msgs.resize(n_msgs);
                bool ok = true;
                for (u32 m = 0; m < n_msgs; ++m) {
                    if (!read_str(sc.msgs[m].role) || !read_str(sc.msgs[m].content) ||
                        !read_str(sc.msgs[m].reasoning) || !read_calls(sc.msgs[m].tool_calls)) {
                        ok = false; break;
                    }
                }
                if (!ok) break;
                for (auto& de : disk_entries_) {
                    if (de.prefix_hash == hash) {
                        de.has_conv = true;
                        de.conv = std::move(sc);
                        break;
                    }
                }
            }
        }
    }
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

    // Persist sidecar conv.bin so nvme-msg-continue restores across server restarts
    std::string ctmp = disk_dir_ + "/conv.bin.tmp";
    std::string cdst = disk_dir_ + "/conv.bin";
    std::ofstream cfs(ctmp, std::ios::binary | std::ios::trunc);
    if (cfs) {
        auto write_str = [&](const std::string& s) {
            u32 len = (u32)s.size();
            cfs.write(reinterpret_cast<const char*>(&len), sizeof(len));
            if (len > 0) cfs.write(s.data(), (std::streamsize)len);
        };
        auto write_calls = [&](const std::vector<ToolCall>& calls) {
            u32 nc = (u32)calls.size();
            cfs.write(reinterpret_cast<const char*>(&nc), sizeof(nc));
            for (const auto& tc : calls) { write_str(tc.name); write_str(tc.arguments); }
        };
        u32 ccount = 0;
        for (const auto& e : disk_entries_) if (e.has_conv && e.conv.eos) ccount++;
        cfs.write("NCRXCNV1", 8);
        cfs.write(reinterpret_cast<const char*>(&ccount), sizeof(ccount));
        for (const auto& e : disk_entries_) {
            if (!e.has_conv || !e.conv.eos) continue;
            u8 eos_b = 1;
            u32 n_msgs = (u32)e.conv.msgs.size();
            cfs.write(reinterpret_cast<const char*>(&e.prefix_hash), sizeof(e.prefix_hash));
            cfs.write(reinterpret_cast<const char*>(&eos_b), 1);
            cfs.write(reinterpret_cast<const char*>(&n_msgs), sizeof(n_msgs));
            write_str(e.conv.effort);
            write_str(e.conv.tools_json);
            write_str(e.conv.content);
            write_str(e.conv.reasoning);
            write_calls(e.conv.calls);
            for (const auto& m : e.conv.msgs) {
                write_str(m.role);
                write_str(m.content);
                write_str(m.reasoning);
                write_calls(m.tool_calls);
            }
        }
        cfs.flush();
        cfs.close();
        if (cfs) (void)rename(ctmp.c_str(), cdst.c_str());
        else (void)unlink(ctmp.c_str());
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
    // Skip token-ID NVMe spillover for multimodal conversations (different images share [IMG]=10 token IDs)
    if (chat_has_images(last_conv.msgs)) return false;
    if ((int)kv_ids.size() < std::max(1, opts.disk_min_tokens)) return false;
    if ((int)kv_ids.size() != eng.pos()) return false;

    const u64 hash = hash_token_ids(kv_ids);
    for (auto& e : disk_entries_) {
        if (e.prefix_hash == hash && e.ids == kv_ids) {
            e.last_used = ++disk_clock_;
            if (last_conv.eos) {
                e.has_conv = true;
                e.conv = last_conv;
            }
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
    if (last_conv.eos) {
        ne.has_conv = true;
        ne.conv = last_conv;
    }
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

// =================================================================================================
// RAM Checkpoint Eviction (LRU leaf-first, preserving shared ancestors & "root")
// =================================================================================================

// Safe bottom-up compaction of cur's children ONLY (never frees cur or walks up to parent -> zero UAF!)
static void trie_compact_children(RadixNode* cur) {
    if (!cur) return;
    size_t i = 0;
    while (i < cur->children.size()) {
        RadixNode* ch = cur->children[i].get();
        trie_compact_children(ch);
        if (!ch->has_state() && ch->children.empty()) {
            cur->children.erase(cur->children.begin() + (ptrdiff_t)i);
            continue;
        }
        if (!ch->has_state() && ch->children.size() == 1) {
            std::unique_ptr<RadixNode> only = std::move(ch->children[0]);
            std::vector<int> merged;
            merged.reserve(ch->edge_ids.size() + only->edge_ids.size());
            merged.insert(merged.end(), ch->edge_ids.begin(), ch->edge_ids.end());
            merged.insert(merged.end(), only->edge_ids.begin(), only->edge_ids.end());
            only->edge_ids = std::move(merged);
            only->parent = cur;
            cur->children[i] = std::move(only);
            continue; // re-check promoted child
        }
        ++i;
    }
}

size_t RadixCache::evict_ram_checkpoints(size_t keep_count, bool keep_root_only) {
    size_t evicted = 0;
    std::vector<RadixNode*> nodes;
    trie_collect_stateful_mut(root_.get(), nodes);

    if (keep_root_only) {
        for (RadixNode* n : nodes) {
            if (n->label != "root") {
                n->state.clear();
                n->state.shrink_to_fit();
                evicted++;
            }
        }
        trie_compact_children(root_.get());
        return evicted;
    }

    while (nodes.size() > keep_count) {
        // Prefer evicting non-root leaves (nodes with no children) before shared ancestors, ordered by LRU
        RadixNode* victim = nullptr;
        size_t victim_idx = 0;
        bool victim_is_leaf = false;
        for (size_t i = 0; i < nodes.size(); ++i) {
            RadixNode* n = nodes[i];
            if (n->label == "root" && nodes.size() > 1) continue;
            bool is_leaf = n->children.empty();
            if (!victim || (is_leaf && !victim_is_leaf) ||
                (is_leaf == victim_is_leaf && n->last_used < victim->last_used)) {
                victim = n;
                victim_idx = i;
                victim_is_leaf = is_leaf;
            }
        }
        if (!victim) break;
        victim->state.clear();
        victim->state.shrink_to_fit();
        nodes.erase(nodes.begin() + (ptrdiff_t)victim_idx);
        evicted++;
    }
    if (evicted > 0) trie_compact_children(root_.get());
    return evicted;
}

void RadixCache::clear(Engine* eng, DFlash2Gen* dflash) {
    if (eng) eng->reset();
    if (dflash) dflash->reset();
    kv_ids.clear();
    root_ = std::make_unique<RadixNode>();
    last_conv.eos = false;
}

static bool same_parts(const std::vector<ContentPart>& a, const std::vector<ContentPart>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].kind != b[i].kind) return false;
        if (a[i].kind == ContentPart::IMAGE) {
            if (a[i].hash != b[i].hash) return false;
        } else {
            if (strip_space(a[i].text) != strip_space(b[i].text)) return false;
        }
    }
    return true;
}

static bool conv_matches_prefix(const SavedConv& sc, const std::vector<ChatMessage>& msgs,
                                const std::string& effort, const std::string& tools_json) {
    const size_t n = sc.msgs.size();
    if (!sc.eos) return false;
    if (effort != sc.effort || tools_json != sc.tools_json) return false;
    if (msgs.size() < n + 2) return false;
    for (size_t i = 0; i < n; ++i) {
        if (msgs[i].role != sc.msgs[i].role) return false;
        if (strip_space(msgs[i].content) != strip_space(sc.msgs[i].content)) return false;
        if (!same_parts(msgs[i].parts, sc.msgs[i].parts)) return false;
        if (!same_tool_calls(msgs[i].tool_calls, sc.msgs[i].tool_calls)) return false;
    }
    const ChatMessage& am = msgs[n];
    if (am.role != "assistant") return false;
    if (strip_space(am.content) != strip_space(sc.content)) return false;
    if (!same_tool_calls(am.tool_calls, sc.calls)) return false;
    if (!am.reasoning.empty() && am.reasoning != sc.reasoning) return false;
    const std::string& next_role = msgs[n + 1].role;
    if (next_role != "user" && !(next_role == "tool" && !sc.calls.empty())) return false;
    return true;
}

bool RadixCache::extends_last_conv(const Engine& eng, const std::vector<ChatMessage>& msgs,
                                   const std::string& effort, const std::string& tools_json) const {
    if (!opts.enabled || !opts.msg_continue) return false;
    if (kv_ids.empty() || (int)kv_ids.size() != eng.pos()) return false;
    return conv_matches_prefix(last_conv, msgs, effort, tools_json);
}

void RadixCache::save_checkpoint(Engine& eng, const std::string& preferred_label) {
    if (!opts.enabled || opts.max_checkpoints <= 0) return;
    if ((int)kv_ids.size() < opts.min_checkpoint_tokens || (int)kv_ids.size() != eng.pos()) return;

    // Check if an existing stateful ancestor on this exact branch is closer than checkpoint_stride
    RadixNode* deepest = trie_find_deepest_state(kv_ids, kv_ids.size());
    if (deepest) {
        if (deepest->depth == kv_ids.size()) return;
        if (kv_ids.size() < deepest->depth + (size_t)std::max(1, opts.checkpoint_stride)) return;
    }

    // Enforce max_checkpoints via LRU leaf-first eviction
    if ((int)stateful_node_count() >= opts.max_checkpoints) {
        evict_ram_checkpoints((size_t)(opts.max_checkpoints - 1), false);
    }

    const bool first_ckpt = (stateful_node_count() == 0);
    RadixNode* node = trie_insert_path(kv_ids);
    eng.state_save(node->state);
    node->hits = 0;
    node->last_used = ++ckpt_clock;
    if (!preferred_label.empty()) {
        node->label = preferred_label;
    } else if (first_ckpt) {
        node->label = "root";
    } else {
        node->label = "turn-" + std::to_string(turn_seq);
    }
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

    // Compute longest common prefix with live engine attention KV cache
    size_t live_common = 0;
    if (!kv_ids.empty() && (int)kv_ids.size() == eng.pos()) {
        const size_t lim = std::min(kv_ids.size(), ids.size());
        while (live_common < lim && kv_ids[live_common] == ids[live_common]) live_common++;
        if (live_common == ids.size()) live_common = ids.size() - 1;
        // Tier 2: exact live prefix (live KV is a strict prefix of incoming prompt)
        if (live_common > 0 && live_common == kv_ids.size()) {
            mode_out = "exact-prefix";
            last_mode = mode_out;
            return live_common;
        }
    }

    // Tier 3: Multi-Branch Radix Trie rewind (deepest stateful node along the shared live KV prefix!)
    // Sibling branches in the trie are preserved intact (never pruned on rewind).
    const size_t max_rewind = std::min(live_common, ids.size() > 0 ? ids.size() - 1 : 0);
    if (max_rewind > 0) {
        if (RadixNode* best = trie_find_deepest_state(ids, max_rewind)) {
            // If current live branch is deep & worth preserving on NVMe before rewinding, spill it first!
            if (opts.disk_spillover && !disk_dir_.empty() &&
                (int)kv_ids.size() >= opts.disk_min_tokens &&
                kv_ids.size() > best->depth + (size_t)opts.checkpoint_stride) {
                spill_live_to_disk(eng);
            }
            eng.rewind(best->state, (int)best->depth);
            if (dflash) dflash->rewind((int)best->depth);
            trie_reconstruct_ids(best, kv_ids);
            best->hits++;
            best->last_used = ++ckpt_clock;
            mode_out = "radix-rewind";
            last_mode = mode_out;
            return best->depth;
        }
    }

    // Tier 3.5: NVMe Radix session spillover restore (restores BOTH GDP state AND full attention KV for diverged branches!)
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
            if ((int)kv_ids.size() >= opts.disk_min_tokens && (int)kv_ids.size() == eng.pos()) {
                spill_live_to_disk(eng);
            }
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
                    last_conv.eos = false;
                    disk_entries_[(size_t)idx].last_used = ++disk_clock_;
                    disk_hits_++;
                    save_disk_index();
                    // Re-anchor this restored branch in the RAM Radix Trie
                    save_checkpoint(eng, "nvme-" + std::to_string(turn_seq));
                    mode_out = "nvme-radix";
                    last_mode = mode_out;
                    return kv_ids.size();
                } else {
                    (void)unlink(p.c_str());
                    if (disk_used_bytes_ >= disk_entries_[(size_t)idx].bytes)
                        disk_used_bytes_ -= disk_entries_[(size_t)idx].bytes;
                    else
                        disk_used_bytes_ = 0;
                    disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)idx);
                    save_disk_index();
                    // session_load resets AttCores before returning false: reset engine/radix state to avoid pos/AttCore desync
                    clear(&eng, dflash);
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
    // Tier 1: Live message-level continuation
    if (extends_last_conv(eng, msgs, effort, tools_json)) {
        ids = kv_ids;
        ids.push_back(eos_id);
        render_messages_tail(tok, msgs, last_conv.msgs.size() + 1, ids);
        common_out = kv_ids.size();
        mode_out = "msg-continue";
        last_mode = mode_out;
        last_conv.eos = false;
        return ids;
    }

    // Tier 1.5: NVMe message-level continuation (restores a spilled long conversation across side-requests
    // even when msg-continue kept raw [THINK] tokens that build_prompt would strip!)
    if (opts.enabled && opts.msg_continue && opts.disk_spillover && !disk_dir_.empty() &&
        !disk_entries_.empty() && ck_) {
        int best_disk = -1;
        size_t best_dlen = 0;
        for (size_t i = 0; i < disk_entries_.size(); ++i) {
            const auto& de = disk_entries_[i];
            if (!de.has_conv || de.ids.empty() || de.ids.size() > (size_t)eng.options().max_ctx) continue;
            if (de.ids.size() > best_dlen && conv_matches_prefix(de.conv, msgs, effort, tools_json)) {
                best_dlen = de.ids.size();
                best_disk = (int)i;
            }
        }
        if (best_disk >= 0) {
            const u64 target_hash = disk_entries_[(size_t)best_disk].prefix_hash;
            if ((int)kv_ids.size() >= opts.disk_min_tokens && (int)kv_ids.size() == eng.pos()) {
                spill_live_to_disk(eng);
            }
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
                    const size_t first_tail = disk_entries_[(size_t)idx].conv.msgs.size() + 1;
                    disk_entries_[(size_t)idx].last_used = ++disk_clock_;
                    disk_hits_++;
                    save_disk_index();
                    save_checkpoint(eng, "nvme-" + std::to_string(turn_seq));
                    ids = kv_ids;
                    ids.push_back(eos_id);
                    render_messages_tail(tok, msgs, first_tail, ids);
                    common_out = kv_ids.size();
                    mode_out = "nvme-msg-continue";
                    last_mode = mode_out;
                    last_conv.eos = false;
                    return ids;
                } else {
                    (void)unlink(p.c_str());
                    if (disk_used_bytes_ >= disk_entries_[(size_t)idx].bytes)
                        disk_used_bytes_ -= disk_entries_[(size_t)idx].bytes;
                    else
                        disk_used_bytes_ = 0;
                    disk_entries_.erase(disk_entries_.begin() + (ptrdiff_t)idx);
                    save_disk_index();
                    // session_load resets AttCores before returning false: reset engine/radix state to avoid pos/AttCore desync
                    clear(&eng, dflash);
                }
            }
        }
    }

    ids = build_prompt(tok, msgs, effort, tools_json);
    common_out = resolve_prefix_ids(eng, dflash, ids, true, mode_out);
    last_conv.eos = false;
    return ids;
}

void RadixCache::record_turn(const Engine& eng, const std::vector<ChatMessage>& msgs,
                             const std::string& effort, const std::string& tools_json,
                             const std::string& content, const std::string& reasoning,
                             const std::vector<ToolCall>& calls, bool hit_eos) {
    if (hit_eos && (int)kv_ids.size() == eng.pos()) {
        last_conv.msgs = msgs;
        // Drop raw encoded image bytes from saved history (keep hash/mime for msg-continue matching)
        for (auto& m : last_conv.msgs)
            for (auto& p : m.parts)
                if (p.kind == ContentPart::IMAGE) { p.image.clear(); p.image.shrink_to_fit(); }
        last_conv.effort = effort;
        last_conv.tools_json = tools_json;
        last_conv.content = content;
        last_conv.reasoning = reasoning;
        last_conv.calls = calls;
        last_conv.eos = true;
    }
}

std::vector<RadixCkptInfo> RadixCache::snapshot() const {
    std::vector<const RadixNode*> nodes;
    trie_collect_stateful(root_.get(), nodes);
    std::sort(nodes.begin(), nodes.end(), [](const RadixNode* a, const RadixNode* b) {
        return a->depth < b->depth;
    });
    std::vector<RadixCkptInfo> out;
    out.reserve(nodes.size());
    for (const RadixNode* n : nodes) {
        RadixCkptInfo ci;
        ci.pos = (int)n->depth;
        ci.hits = n->hits;
        ci.label = n->label;
        ci.mb = (double)(n->state.size() * sizeof(f32)) / (1024.0 * 1024.0);
        out.push_back(std::move(ci));
    }
    return out;
}

} // namespace nc
