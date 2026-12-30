// telemetry.cpp — Thread-safe live telemetry snapshot and logging ring buffer for NimbleChonk.
#include "api/telemetry.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>

#include "common/version.h"

namespace nc {

Telemetry* g_tele = nullptr;

std::string json_escape(std::string_view s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                o += buf;
            } else {
                o.push_back((char)c);
            }
        }
    }
    return o;
}

std::string now_hms() {
    time_t t = time(nullptr);
    struct tm tm_buf{};
    localtime_r(&t, &tm_buf);
    char buf[16];
    snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    return buf;
}

void server_log(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = '\0';
    fprintf(stderr, "%s\n", buf);
    fflush(stderr);
    if (g_tele) {
        g_tele->append_log(now_hms() + "  " + buf);
    }
}

void Telemetry::append_log(const std::string& line) {
    std::lock_guard<std::mutex> lk(mu);
    logs.push_back(line);
    while (logs.size() > 200) logs.pop_front();
}

void Telemetry::record_request(const std::string& cid, const char* endpoint,
                               int n_prompt, int n_cached, int n_gen,
                               double t_prefill, double t_gen,
                               const std::string& finish_reason, const std::string& cache_mode,
                               const DecodeMetrics& metrics) {
    double gen_tps = t_gen > 0.0 ? (double)n_gen / t_gen : 0.0;
    double pre_tps = t_prefill > 0.0 ? (double)(n_prompt - n_cached) / t_prefill : 0.0;
    double dur = t_prefill + t_gen;

    RequestRecord rr;
    rr.id = cid;
    rr.time_str = now_hms();
    rr.endpoint = endpoint;
    rr.prompt_tok = n_prompt;
    rr.cached_tok = n_cached;
    rr.gen_tok = n_gen;
    rr.decode_tps = gen_tps;
    rr.prefill_tps = pre_tps;
    rr.prefill_s = t_prefill;
    rr.duration_s = dur;
    rr.finish_reason = finish_reason;
    rr.cache_mode = cache_mode;

    std::lock_guard<std::mutex> lk(mu);
    state = "ready";
    active_req_id.clear();
    live_decode_tps = 0.0;
    live_gen_tokens = 0;
    live_gen_s = 0.0;
    live_prefill_done = 0;
    live_prefill_total = 0;
    live_prefill_s = 0.0;
    live_prefill_tps = 0.0;

    last_metrics = metrics;
    last_decode_tps = gen_tps;
    last_prefill_tps = pre_tps;
    last_prompt_tokens = n_prompt;
    last_cached_tokens = n_cached;
    last_gen_tokens = n_gen;
    last_prefill_s = t_prefill;
    last_gen_s = t_gen;
    last_cache_mode = cache_mode;
    last_finish_reason = finish_reason;

    if (n_gen >= 4 && t_gen >= 0.02 && gen_tps > best_decode_tps) best_decode_tps = gen_tps;
    if ((n_prompt - n_cached) >= 16 && t_prefill >= 0.01 && pre_tps > best_prefill_tps) best_prefill_tps = pre_tps;

    total_requests++;
    total_prompt_tokens += (u64)n_prompt;
    total_cached_tokens += (u64)n_cached;
    total_gen_tokens += (u64)n_gen;
    total_prefill_s += t_prefill;
    total_gen_s += t_gen;

    if (n_gen > 0) {
        decode_hist.push_back(gen_tps);
        while (decode_hist.size() > 60) decode_hist.pop_front();
    }
    if ((n_prompt - n_cached) > 0 && t_prefill > 0.0) {
        prefill_hist.push_back(pre_tps);
        while (prefill_hist.size() > 60) prefill_hist.pop_front();
    }
    recent_reqs.push_front(std::move(rr));
    while (recent_reqs.size() > 30) recent_reqs.pop_back();
}

std::string Telemetry::to_metrics_json() {
    std::lock_guard<std::mutex> lk(mu);
    double uptime_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    int q = queued_count.load();
    double avg_decode = total_gen_s > 0.0 ? (double)total_gen_tokens / total_gen_s : 0.0;
    double cache_pct = total_prompt_tokens > 0 ? 100.0 * (double)total_cached_tokens / (double)total_prompt_tokens : 0.0;

    std::string s;
    s.reserve(16384);
    char buf[4096];

    s += "{";
    snprintf(buf, sizeof(buf),
             "\"version\":\"%s\",\"commit\":\"%s\","
             "\"state\":\"%s\",\"model\":\"%s\",\"device\":\"%s\",\"gpu_arch\":\"%s\","
             "\"port\":%d,\"ctx_max\":%d,\"uptime_s\":%.2f,"
             "\"active_req_id\":\"%s\",\"queued\":%d,",
             json_escape(build_version()).c_str(), json_escape(build_commit()).c_str(),
             json_escape(state).c_str(), json_escape(model_name).c_str(),
             json_escape(device_name).c_str(), json_escape(gpu_arch).c_str(),
             port, ctx_max, uptime_s,
             json_escape(active_req_id).c_str(), q);
    s += buf;

    snprintf(buf, sizeof(buf),
             "\"live\":{\"decode_tps\":%.2f,\"gen_tokens\":%d,\"gen_s\":%.3f,"
             "\"prefill_done\":%d,\"prefill_total\":%d,\"prefill_s\":%.3f,\"prefill_tps\":%.1f},",
             live_decode_tps, live_gen_tokens, live_gen_s,
             live_prefill_done, live_prefill_total, live_prefill_s, live_prefill_tps);
    s += buf;

    const auto& m = last_metrics;
    snprintf(buf, sizeof(buf),
             "\"last\":{\"id\":\"%s\",\"ttft_ms\":%.3f,"
             "\"gap_p50_ms\":%.4f,\"gap_p95_ms\":%.4f,\"gap_p99_ms\":%.4f,\"gap_max_ms\":%.4f,"
             "\"ingest_wait_ms\":%.3f,\"ingest_gpu_idle_ms\":%.3f,"
             "\"refill_ms\":%.3f,\"io_wait_ms\":%.3f,"
             "\"vram_hits\":%llu,\"ram_hits\":%llu,\"misses\":%llu,\"inflight\":%llu,"
             "\"promotions\":%llu,\"evictions\":%llu,\"mtp_kept\":%llu,\"mtp_dropped\":%llu,",
             recent_reqs.empty() ? "" : json_escape(recent_reqs.front().id).c_str(), m.ttft_ms,
             m.gap_p50_ms, m.gap_p95_ms, m.gap_p99_ms, m.gap_max_ms,
             m.ingest_wait_ms, m.ingest_gpu_idle_ms, m.refill_ms, m.io_wait_ms,
             (unsigned long long)m.vram_hits, (unsigned long long)m.ram_hits,
             (unsigned long long)m.misses, (unsigned long long)m.inflight,
             (unsigned long long)m.promotions, (unsigned long long)m.evictions,
             (unsigned long long)m.mtp_kept, (unsigned long long)m.mtp_dropped);
    s += buf;
    snprintf(buf, sizeof(buf),
             "\"decode_tps\":%.2f,\"prefill_tps\":%.2f,"
             "\"prompt_tokens\":%d,\"cached_tokens\":%d,\"gen_tokens\":%d,"
             "\"prefill_s\":%.4f,\"gen_s\":%.4f,\"cache_mode\":\"%s\",\"finish_reason\":\"%s\"},",
             last_decode_tps, last_prefill_tps,
             last_prompt_tokens, last_cached_tokens, last_gen_tokens,
             last_prefill_s, last_gen_s,
             json_escape(last_cache_mode).c_str(),
             json_escape(last_finish_reason).c_str());
    s += buf;

    snprintf(buf, sizeof(buf),
             "\"best\":{\"decode_tps\":%.2f,\"prefill_tps\":%.2f},",
             best_decode_tps, best_prefill_tps);
    s += buf;

    snprintf(buf, sizeof(buf),
             "\"totals\":{\"requests\":%llu,\"prompt_tokens\":%llu,\"cached_tokens\":%llu,"
             "\"gen_tokens\":%llu,\"prefill_s\":%.4f,\"gen_s\":%.4f,"
             "\"avg_decode_tps\":%.2f,\"cache_hit_pct\":%.2f},",
             (unsigned long long)total_requests, (unsigned long long)total_prompt_tokens,
             (unsigned long long)total_cached_tokens, (unsigned long long)total_gen_tokens,
             total_prefill_s, total_gen_s, avg_decode, cache_pct);
    s += buf;

    s += "\"decode_hist\":[";
    for (size_t i = 0; i < decode_hist.size(); ++i) {
        if (i) s += ',';
        snprintf(buf, sizeof(buf), "%.2f", decode_hist[i]);
        s += buf;
    }
    s += "],\"prefill_hist\":[";
    for (size_t i = 0; i < prefill_hist.size(); ++i) {
        if (i) s += ',';
        snprintf(buf, sizeof(buf), "%.2f", prefill_hist[i]);
        s += buf;
    }
    s += "],";

    s += "\"requests\":[";
    for (size_t i = 0; i < recent_reqs.size(); ++i) {
        const auto& r = recent_reqs[i];
        if (i) s += ',';
        snprintf(buf, sizeof(buf),
                 "{\"id\":\"%s\",\"time\":\"%s\",\"endpoint\":\"%s\","
                 "\"prompt_tok\":%d,\"cached_tok\":%d,\"gen_tok\":%d,"
                 "\"decode_tps\":%.2f,\"prefill_tps\":%.2f,"
                 "\"prefill_s\":%.3f,\"duration_s\":%.3f,"
                 "\"finish_reason\":\"%s\",\"cache_mode\":\"%s\"}",
                 json_escape(r.id).c_str(), json_escape(r.time_str).c_str(),
                 json_escape(r.endpoint).c_str(),
                 r.prompt_tok, r.cached_tok, r.gen_tok,
                 r.decode_tps, r.prefill_tps, r.prefill_s, r.duration_s,
                 json_escape(r.finish_reason).c_str(), json_escape(r.cache_mode).c_str());
        s += buf;
    }
    s += "],";

    const u64 tier_total_hits = vram_hits + ram_hits + misses;
    const double vram_hit_pct = tier_total_hits > 0 ? 100.0 * (double)vram_hits / (double)tier_total_hits : 0.0;
    const double ram_hit_pct = tier_total_hits > 0 ? 100.0 * (double)ram_hits / (double)tier_total_hits : 0.0;
    const double ssd_hit_pct = tier_total_hits > 0 ? 100.0 * (double)misses / (double)tier_total_hits : 0.0;
    const double vram_used_gb = std::max(0.0, vram_total_gb - vram_free_gb);

    snprintf(buf, sizeof(buf),
             "\"tiers\":{\"n_managed\":%d,\"vram_slots\":%d,\"ram_slots\":%d,\"ssd_slots\":%d,"
             "\"vram_hits\":%llu,\"ram_hits\":%llu,\"misses\":%llu,"
             "\"vram_hit_pct\":%.2f,\"ram_hit_pct\":%.2f,\"ssd_hit_pct\":%.2f,"
             "\"promotions\":%llu,\"evictions\":%llu,"
             "\"pf_used_ready\":%llu,\"pf_used_inflight\":%llu,"
             "\"ram_arena_gb\":%.2f,\"vram_dense_gb\":%.2f,\"vram_slab_gb\":%.2f,"
             "\"kv_gb\":%.3f,\"vram_used_gb\":%.2f,\"vram_free_gb\":%.2f,\"vram_total_gb\":%.2f,"
             "\"cpu_threads\":%d,\"cpu_kernel\":\"%s\","
             "\"expfile_active\":%s,\"expfile2_active\":%s,",
             n_managed, vram_slots, ram_slots, ssd_slots,
             (unsigned long long)vram_hits, (unsigned long long)ram_hits,
             (unsigned long long)misses,
             vram_hit_pct, ram_hit_pct, ssd_hit_pct,
             (unsigned long long)promotions, (unsigned long long)evictions,
             (unsigned long long)pf_used_ready, (unsigned long long)pf_used_inflight,
             ram_arena_gb, vram_dense_gb, vram_slab_gb, kv_gb, vram_used_gb, vram_free_gb, vram_total_gb,
             cpu_threads, json_escape(cpu_kernel).c_str(),
             expfile_active ? "true" : "false", expfile2_active ? "true" : "false");
    s += buf;
    s += "\"expfile_status\":\"" + json_escape(expfile_status) + "\",\"expfile2_status\":\"" +
         json_escape(expfile2_status) + "\"},";

    snprintf(buf, sizeof(buf),
             "\"strata\":{\"layers\":%d,\"cols\":%d,\"per_cell\":%d,\"per_layer\":%d,\"vram\":[",
             n_moe, cells_per_layer, experts_per_cell, experts_per_layer);
    s += buf;
    for (size_t i = 0; i < strata_vram.size(); ++i) {
        if (i) s += ',';
        snprintf(buf, sizeof(buf), "%d", strata_vram[i]);
        s += buf;
    }
    s += "],\"ram\":[";
    for (size_t i = 0; i < strata_ram.size(); ++i) {
        if (i) s += ',';
        snprintf(buf, sizeof(buf), "%d", strata_ram[i]);
        s += buf;
    }
    s += "],\"heat\":[";
    for (size_t i = 0; i < strata_heat.size(); ++i) {
        if (i) s += ',';
        snprintf(buf, sizeof(buf), "%d", strata_heat[i]);
        s += buf;
    }
    s += "]},";

    const double ctx_used_pct = ctx_max > 0 ? 100.0 * (double)live_tokens / (double)ctx_max : 0.0;
    const double disk_used_pct = disk_max_gb > 0.0 ? 100.0 * (disk_used_mb / 1024.0) / disk_max_gb : 0.0;
    snprintf(buf, sizeof(buf),
             "\"cache\":{\"live_tokens\":%d,\"max_ctx\":%d,\"ctx_used_pct\":%.2f,"
             "\"last_mode\":\"%s\",\"last_miss_reason\":\"%s\",\"trie_nodes\":%zu,"
             "\"disk_entries\":%zu,\"disk_used_mb\":%.1f,\"disk_max_gb\":%.1f,\"disk_used_pct\":%.2f,\"disk_hits\":%llu,"
             "\"checkpoints\":[",
             live_tokens, ctx_max, ctx_used_pct,
             json_escape(last_cache_mode).c_str(), json_escape(last_miss_reason).c_str(), trie_nodes,
             disk_entries, disk_used_mb, disk_max_gb, disk_used_pct, (unsigned long long)disk_hits);
    s += buf;
    for (size_t i = 0; i < checkpoints.size(); ++i) {
        const auto& ck = checkpoints[i];
        if (i) s += ',';
        snprintf(buf, sizeof(buf),
                 "{\"pos\":%d,\"hits\":%llu,\"label\":\"%s\",\"mb\":%.1f}",
                 ck.pos, (unsigned long long)ck.hits, json_escape(ck.label).c_str(), ck.mb);
        s += buf;
    }
    s += "]},";

    snprintf(buf, sizeof(buf),
             "\"vision\":{\"enabled\":%s,\"kernel\":\"%s\",\"threads\":%d,\"layers\":%d,"
             "\"live_layer\":%d,\"cache_entries\":%zu,\"encoded_total\":%llu,\"last_ms\":%.1f},",
             vision_enabled ? "true" : "false", json_escape(vision_kernel).c_str(),
             vision_threads, vision_layers, live_vision_layer,
             vision_cache_entries, (unsigned long long)vision_encoded_total, vision_last_ms);
    s += buf;

    const double cpu_used_pct = phys_cores_total > 0 ? 100.0 * (double)phys_cores_used / (double)phys_cores_total : 0.0;
    const double ram_used_pct = ram_limit_gib > 0.0 ? 100.0 * ram_arena_gb / ram_limit_gib : 0.0;
    snprintf(buf, sizeof(buf),
             "\"guardrails\":{\"ram_limit_gib\":%.1f,\"ram_used_pct\":%.1f,\"ram_hard_gib\":%.1f,\"ram_soft_gib\":%.1f,"
             "\"ram_avail_gib\":%.2f,\"vram_hard_mb\":%.1f,\"vram_soft_mb\":%.1f,"
             "\"cpu_hard_pct\":%d,\"cpu_soft_pct\":%d,\"cpu_used_pct\":%.1f,\"phys_cores_used\":%d,\"phys_cores_total\":%d},",
             ram_limit_gib, ram_used_pct, ram_hard_gib, ram_soft_gib, ram_avail_gib,
             vram_hard_mb, vram_soft_mb, cpu_hard_pct, cpu_soft_pct, cpu_used_pct,
             phys_cores_used, phys_cores_total);
    s += buf;

    s += "\"logs\":[";
    for (size_t i = 0; i < logs.size(); ++i) {
        if (i) s += ',';
        s += '"';
        s += json_escape(logs[i]);
        s += '"';
    }
    s += "]}";
    return s;
}

std::string Telemetry::to_health_json() {
    std::lock_guard<std::mutex> lk(mu);
    char buf[768];
    snprintf(buf, sizeof(buf),
             "{\"status\":\"ok\",\"version\":\"%s\",\"state\":\"%s\",\"model\":\"%s\",\"vision\":%s,"
             "\"vram_slots\":%d,\"ram_slots\":%d,"
             "\"vram_hits\":%llu,\"ram_hits\":%llu,\"misses\":%llu}",
             json_escape(build_version()).c_str(),
             json_escape(state).c_str(), json_escape(model_name).c_str(),
             vision_enabled ? "true" : "false",
             vram_slots, ram_slots,
             (unsigned long long)vram_hits, (unsigned long long)ram_hits,
             (unsigned long long)misses);
    return buf;
}

} // namespace nc
