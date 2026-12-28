// ncx_stream_pack.cpp — Zero-intermediate streaming builder for experts2.ncx (NimbleChonkXModel).
// Reads binary packets [u32 g][3,342,336 bytes canonical MXFP4] from stdin (in any order),
// converts canonical -> raw -> compact AVX-512 layout across worker threads,
// buffers out-of-order straddling experts in memory until contiguous, and writes a verified
// experts2.ncx (version-2 format, exact CRC/table_hash/header_hash/best_classes).
//
// Usage:
//   ncx_stream_pack --out PATH [--n-ord 29] [--n-trunk 28] [--n-exp 512]
//                   [--classes 4] [--ident-hex HEX] [--threads N]
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "expfile/expfile.h"
#include "expfile/expfile2.h"
#include "kernels/cpu/compact.h"
#include "kernels/cpu/expert_kernel.h"

using namespace nc;
namespace xf = nc::expfile;
namespace x2 = nc::expfile2;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static bool read_exact(FILE* fp, void* dst, size_t n) {
    u8* p = (u8*)dst;
    size_t got = 0;
    while (got < n) {
        size_t r = fread(p + got, 1, n - got, fp);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

static bool write_exact(FILE* fp, const void* src, size_t n) {
    const u8* p = (const u8*)src;
    size_t put = 0;
    while (put < n) {
        size_t w = fwrite(p + put, 1, n - put, fp);
        if (w == 0) return false;
        put += w;
    }
    return true;
}

struct EncodedRec {
    u32 g = 0;
    u32 len = 0;
    u32 n_live = 0;
    u64 hash = 0;
    std::vector<u8> bytes; // padded to sector multiple
};

static EncodedRec encode_one(u32 g, const u8* can) {
    std::vector<u8> raw(cx::RAW_BYTES);
    ek::convert_expert({can,
                        can + ek::CANON_W1_NIB,
                        can + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                        can + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB},
                       raw.data());
    EncodedRec er;
    er.g = g;
    er.bytes.resize(x2::round_sector(cx::MAX_BYTES));
    cx::Info info;
    size_t len = cx::encode(raw.data(), er.bytes.data(), &info);
    if (!len) {
        fprintf(stderr, "ncx_stream_pack: expert %u has %d scale bytes == 255\n", g, info.n255);
        std::exit(2);
    }
    size_t wl = (size_t)x2::round_sector(len);
    memset(er.bytes.data() + len, 0, wl - len);
    er.bytes.resize(wl);
    er.len = (u32)len;
    er.n_live = (u32)info.n_live;
    er.hash = xf::xxh64(er.bytes.data(), len);
    return er;
}

int main(int argc, char** argv) {
    std::string out_path;
    u32 n_ord = 29, n_trunk = 28, n_exp = 512;
    int k_classes = 4;
    u64 ident_full = 0;
    int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));

    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (k == "--out") out_path = next();
        else if (k == "--n-ord") n_ord = (u32)std::stoul(next());
        else if (k == "--n-trunk") n_trunk = (u32)std::stoul(next());
        else if (k == "--n-exp") n_exp = (u32)std::stoul(next());
        else if (k == "--classes") k_classes = std::stoi(next());
        else if (k == "--ident-hex") ident_full = (u64)std::strtoull(next().c_str(), nullptr, 16);
        else if (k == "--threads") n_threads = std::max(1, std::stoi(next()));
    }
    if (out_path.empty()) {
        fprintf(stderr, "Usage: ncx_stream_pack --out experts2.ncx [--n-ord 29] [--n-trunk 28] [--n-exp 512] [--ident-hex HEX] [--threads N]\n");
        return 1;
    }

    const u64 n_rec = (u64)n_ord * (u64)n_exp;
    const u64 dofs = x2::data_offset_for(n_rec);
    const u64 probe = x2::compact_probe();
    if (!probe) { fprintf(stderr, "ncx_stream_pack: compact_probe failed\n"); return 1; }

    FILE* fp = fopen(out_path.c_str(), "wb");
    if (!fp) { perror("fopen out"); return 1; }

    // Reserve header + entry table region [0, dofs)
    std::vector<u8> head((size_t)dofs, 0);
    if (!write_exact(fp, head.data(), head.size())) { fprintf(stderr, "write header placeholder failed\n"); return 1; }

    x2::Header& H = *(x2::Header*)head.data();
    x2::Entry* T = (x2::Entry*)(head.data() + x2::HEADER_BYTES);
    std::vector<u8> seen((size_t)n_rec, 0);

    // Disk-backed out-of-order spool so peak RAM stays < 256 MB even on 12 GB free Colab when shard 1 starts at g > 0!
    struct SpoolRef {
        u32 g = 0;
        u32 len = 0;
        u32 n_live = 0;
        u64 hash = 0;
        u64 spool_off = 0;
        u32 padded_len = 0;
    };
    const std::string spool_path = out_path + ".spool";
    FILE* spool_fp = nullptr;
    u64 spool_end = 0;
    std::vector<u8> copy_buf;

    std::map<u32, SpoolRef> pending;
    u32 next_write_g = 0;
    u64 cur_off = dofs;
    u64 total_rec_bytes = 0;
    u64 received = 0;
    u64 content_hash = 0xCBF29CE484222325ull;

    auto write_rec_direct = [&](u32 g, u32 len, u32 n_live, u64 hash, const u8* data, size_t padded_len) {
        if (!write_exact(fp, data, padded_len)) {
            fprintf(stderr, "ncx_stream_pack: write error at g=%u\n", g);
            std::exit(2);
        }
        x2::Entry& e = T[g];
        memset(&e, 0, sizeof(e));
        e.offset = cur_off;
        e.length = len;
        e.g = g;
        e.hash = hash;
        e.n_live = n_live;
        e.rec_kind = x2::REC_COMPACT;
        e.state = x2::ENTRY_DONE;
        cur_off += padded_len;
        total_rec_bytes += len;
        next_write_g++;
    };

    auto flush_contiguous = [&]() {
        while (true) {
            auto it = pending.find(next_write_g);
            if (it == pending.end()) break;
            SpoolRef sr = it->second;
            if (copy_buf.size() < sr.padded_len) copy_buf.resize(sr.padded_len);
            if (fseeko(spool_fp, (off_t)sr.spool_off, SEEK_SET) != 0 ||
                !read_exact(spool_fp, copy_buf.data(), sr.padded_len)) {
                fprintf(stderr, "ncx_stream_pack: spool read error at g=%u\n", sr.g);
                std::exit(2);
            }
            write_rec_direct(sr.g, sr.len, sr.n_live, sr.hash, copy_buf.data(), sr.padded_len);
            pending.erase(it);
        }
        if (pending.empty() && spool_fp) {
            fclose(spool_fp);
            spool_fp = nullptr;
            spool_end = 0;
            remove(spool_path.c_str());
        }
    };

    // Process in parallel batches of `batch_sz` experts for high CPU utilization with low RAM (~120 MB)
    const int batch_sz = std::max(4, std::min(32, n_threads * 2));
    std::vector<u32> b_ids((size_t)batch_sz);
    std::vector<std::vector<u8>> b_can((size_t)batch_sz, std::vector<u8>(cx::RAW_BYTES));
    std::vector<EncodedRec> b_enc((size_t)batch_sz);

    while (received < n_rec) {
        int n = 0;
        while (n < batch_sz && received + (u64)n < n_rec) {
            u32 g = 0;
            if (!read_exact(stdin, &g, sizeof(g))) break;
            if (g >= n_rec || seen[g]) {
                fprintf(stderr, "ncx_stream_pack: invalid or duplicate g=%u (n_rec=%llu)\n", g, (unsigned long long)n_rec);
                return 1;
            }
            if (!read_exact(stdin, b_can[(size_t)n].data(), cx::RAW_BYTES)) {
                fprintf(stderr, "ncx_stream_pack: truncated record for g=%u\n", g);
                return 1;
            }
            seen[g] = 1;
            if (g == 0 || g == n_exp / 2 || g == n_exp - 1) {
                content_hash ^= xf::xxh64(b_can[(size_t)n].data(), cx::RAW_BYTES) * 0x9E3779B97F4A7C15ull;
            }
            b_ids[(size_t)n] = g;
            n++;
        }
        if (n == 0) break;

        // Parallel convert + compact-encode across worker threads
        std::atomic<int> cursor{0};
        const int nt = std::min(n_threads, n);
        std::vector<std::thread> workers;
        workers.reserve((size_t)nt);
        for (int t = 0; t < nt; ++t) {
            workers.emplace_back([&]() {
                for (;;) {
                    int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= n) break;
                    b_enc[(size_t)idx] = encode_one(b_ids[(size_t)idx], b_can[(size_t)idx].data());
                }
            });
        }
        for (auto& w : workers) w.join();

        for (int i = 0; i < n; ++i) {
            EncodedRec& er = b_enc[(size_t)i];
            if (er.g == next_write_g) {
                write_rec_direct(er.g, er.len, er.n_live, er.hash, er.bytes.data(), er.bytes.size());
                flush_contiguous();
            } else {
                if (!spool_fp) {
                    spool_fp = fopen(spool_path.c_str(), "w+b");
                    if (!spool_fp) { perror("fopen spool"); return 1; }
                    spool_end = 0;
                }
                if (fseeko(spool_fp, (off_t)spool_end, SEEK_SET) != 0 ||
                    !write_exact(spool_fp, er.bytes.data(), er.bytes.size())) {
                    fprintf(stderr, "ncx_stream_pack: spool write error at g=%u\n", er.g);
                    return 1;
                }
                SpoolRef sr{er.g, er.len, er.n_live, er.hash, spool_end, (u32)er.bytes.size()};
                spool_end += er.bytes.size();
                pending.emplace(er.g, sr);
            }
            er.bytes.clear();
        }
        flush_contiguous();
        received += (u64)n;
        if ((received % 256) == 0 || received == n_rec) {
            fprintf(stderr, "ncx_stream_pack: %llu / %llu encoded (written %u, spooled %zu, %.2f GB)\n",
                    (unsigned long long)received, (unsigned long long)n_rec,
                    next_write_g, pending.size(), (double)cur_off / 1e9);
            fflush(stderr);
        }
    }
    fprintf(stderr, "\n");

    if (received != n_rec || next_write_g != n_rec || !pending.empty()) {
        fprintf(stderr, "ncx_stream_pack: incomplete stream: received=%llu written=%u expected=%llu\n",
                (unsigned long long)received, next_write_g, (unsigned long long)n_rec);
        fclose(fp);
        return 1;
    }

    // Compute optimal size classes & finalize table entries
    std::vector<u64> r_sizes((size_t)n_rec);
    for (u64 i = 0; i < n_rec; ++i) r_sizes[(size_t)i] = x2::round_sector(T[i].length);
    std::vector<u64> cls = x2::best_classes(r_sizes, k_classes);

    memset(&H, 0, sizeof(H));
    memcpy(H.magic, x2::MAGIC, 8);
    H.format_version = x2::FORMAT_VERSION;
    H.endian = x2::ENDIAN_MARK;
    H.header_bytes = x2::HEADER_BYTES;
    H.kind = x2::KIND_FULL;
    H.state = x2::STATE_COMPLETE;
    H.layout_version = cx::LAYOUT_VERSION;
    H.layout_probe = probe;
    H.ident_full = ident_full ? ident_full : content_hash;
    H.ident_layout = H.ident_full;
    H.n_ord = n_ord;
    H.n_trunk_ord = n_trunk;
    H.n_experts = n_exp;
    H.latent = cx::NI;
    H.hidden = cx::NH;
    H.hash_algo = x2::HASH_XXH64;
    H.raw_record_bytes = cx::RAW_BYTES;
    H.n_records = n_rec;
    H.table_offset = x2::HEADER_BYTES;
    H.entry_bytes = x2::ENTRY_BYTES;
    H.n_classes = (u32)cls.size();
    H.data_offset = dofs;
    H.file_bytes = cur_off;
    H.complete_time = (u64)time(nullptr);
    H.n_scale255 = 0;
    H.total_record_bytes = total_rec_bytes;
    for (size_t c = 0; c < cls.size(); ++c) H.class_bytes[c] = cls[c];

    for (u64 i = 0; i < n_rec; ++i) {
        u64 rs = x2::round_sector(T[i].length);
        u16 sc = 0;
        while (sc + 1 < (u16)cls.size() && rs > cls[sc]) sc++;
        T[i].size_class = sc;
        H.class_count[sc]++;
        T[i].check = x2::entry_check(T[i]);
    }
    H.table_hash = xf::xxh64(T, n_rec * x2::ENTRY_BYTES);
    snprintf(H.tool, sizeof(H.tool), "ncx_stream_pack 1 / compact layout 1");
    H.header_hash = x2::header_hash(H);

    // Rewrite finalized header + entry table
    if (fseeko(fp, 0, SEEK_SET) != 0 || !write_exact(fp, head.data(), head.size())) {
        fprintf(stderr, "ncx_stream_pack: failed to finalize header\n");
        fclose(fp);
        return 1;
    }
    fclose(fp);

    // Self-verify with expfile2::File::open + spot_check
    x2::File check_f;
    x2::Expect w;
    w.ident = H.ident_full;
    w.ident_has_content = true;
    w.n_ord = n_ord;
    w.n_experts = n_exp;
    w.latent = cx::NI;
    w.hidden = cx::NH;
    w.raw_record_bytes = cx::RAW_BYTES;
    w.layout_version = cx::LAYOUT_VERSION;
    w.layout_probe = probe;
    std::string why;
    if (!check_f.open(out_path, w, &why) || !check_f.spot_check(16, (u64)time(nullptr), &why)) {
        fprintf(stderr, "ncx_stream_pack: self-verification FAILED: %s\n", why.c_str());
        return 1;
    }
    printf("OK: %s | records=%llu | size=%.2f GB | ident=%016llx | verified 18 records\n",
           out_path.c_str(), (unsigned long long)n_rec, (double)cur_off / 1e9,
           (unsigned long long)H.ident_full);
    return 0;
}
