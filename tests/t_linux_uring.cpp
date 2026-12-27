// t_linux_uring.cpp — Linux io_uring + O_DIRECT + IOCP verification test via Win32 shim.
#include "windows.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char* name, const char* detail = "") {
    if (ok) {
        g_pass++;
        printf("[PASS] %s%s%s\n", name, detail[0] ? " — " : "", detail);
    } else {
        g_fail++;
        printf("[FAIL] %s%s%s\n", name, detail[0] ? " — " : "", detail);
    }
}

static inline uint8_t pattern_byte(uint64_t off) {
    uint64_t x = off * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 30);
    x *= 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    return (uint8_t)(x & 0xFFu);
}

static void fill_pattern(uint8_t* buf, uint64_t off, size_t len) {
    for (size_t i = 0; i < len; ++i) buf[i] = pattern_byte(off + i);
}

static bool verify_pattern(const uint8_t* buf, uint64_t off, size_t len, uint64_t* bad_off = nullptr) {
    for (size_t i = 0; i < len; ++i) {
        if (buf[i] != pattern_byte(off + i)) {
            if (bad_off) *bad_off = off + i;
            return false;
        }
    }
    return true;
}

static bool write_test_file(LPCWSTR path, size_t total_size) {
    HANDLE h = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const size_t chunk = 1u << 20;
    std::vector<uint8_t> buf(chunk);
    size_t written_total = 0;
    while (written_total < total_size) {
        size_t take = (total_size - written_total < chunk) ? (total_size - written_total) : chunk;
        fill_pattern(buf.data(), written_total, take);
        DWORD wr = 0;
        if (!WriteFile(h, buf.data(), (DWORD)take, &wr, nullptr) || wr != take) {
            CloseHandle(h);
            return false;
        }
        written_total += take;
    }
    FlushFileBuffers(h);
    CloseHandle(h);
    return true;
}

struct ReadPiece {
    OVERLAPPED ov{};
    uint64_t off = 0;
    DWORD len = 0;
    uint8_t* buf = nullptr;
    int id = 0;
};

static double run_iocp_batch(HANDLE fh, HANDLE iocp, const std::vector<ReadPiece*>& pieces, const char* label) {
    for (ReadPiece* p : pieces) {
        memset(&p->ov, 0, sizeof(p->ov));
        p->ov.Offset = (DWORD)(p->off & 0xFFFFFFFFULL);
        p->ov.OffsetHigh = (DWORD)(p->off >> 32);
        p->ov.hEvent = nullptr;
        BOOL ok = ReadFile(fh, p->buf, p->len, nullptr, &p->ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            char msg[128];
            snprintf(msg, sizeof(msg), "ReadFile start failed err=%u piece=%d", GetLastError(), p->id);
            check(false, label, msg);
            return 0.0;
        }
    }

    size_t total_bytes = 0;
    bool all_ok = true;
    char err_msg[256]{};
    auto t0 = std::chrono::steady_clock::now();
    for (size_t done = 0; done < pieces.size(); ++done) {
        DWORD got = 0;
        ULONG_PTR key = 0;
        LPOVERLAPPED pov = nullptr;
        BOOL ok = GetQueuedCompletionStatus(iocp, &got, &key, &pov, 10000);
        if (!ok || !pov) {
            all_ok = false;
            snprintf(err_msg, sizeof(err_msg), "GQCS failed ok=%d err=%u done=%zu", ok, GetLastError(), done);
            break;
        }
        auto* p = reinterpret_cast<ReadPiece*>(pov);
        if (got != p->len || key != 0xC0DEULL) {
            all_ok = false;
            snprintf(err_msg, sizeof(err_msg), "size/key mismatch got=%u want=%u key=%llu",
                     got, p->len, (unsigned long long)key);
            break;
        }
        uint64_t bad = 0;
        if (!verify_pattern(p->buf, p->off, p->len, &bad)) {
            all_ok = false;
            snprintf(err_msg, sizeof(err_msg), "data mismatch at off=%llu", (unsigned long long)bad);
            break;
        }
        total_bytes += got;
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double mbs = sec > 0 ? ((double)total_bytes / (1024.0 * 1024.0)) / sec : 0.0;

    char detail[128];
    snprintf(detail, sizeof(detail), "%zu bytes across %zu ops in %.2f ms (%.1f MiB/s)",
             total_bytes, pieces.size(), sec * 1000.0, mbs);
    check(all_ok, label, all_ok ? detail : err_msg);
    return mbs;
}

int main() {
    const wchar_t* wpath = L"/tmp/chonk_uring_test.bin";
    const size_t kBaseSize = 32u << 20; // 32 MiB

    // 1. Create 32 MiB deterministic test file
    bool created = write_test_file(wpath, kBaseSize);
    check(created, "create 32 MiB test file");
    if (!created) return 1;

    // 2. Open with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED + IOCP
    HANDLE fh = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    check(fh != INVALID_HANDLE_VALUE, "CreateFileW O_DIRECT|OVERLAPPED");
    if (fh == INVALID_HANDLE_VALUE) {
        DeleteFileW(wpath);
        return 1;
    }

    HANDLE iocp = CreateIoCompletionPort(fh, nullptr, 0xC0DEULL, 0);
    check(iocp != nullptr, "CreateIoCompletionPort bind");

    // 3. Test aligned 4KB, 256KB, and 3.3MB (3461120 = 845 * 4096) O_DIRECT overlapped reads
    auto test_single_aligned = [&](size_t off, DWORD len, const char* name) {
        uint8_t* buf = (uint8_t*)_aligned_malloc(len, 4096);
        memset(buf, 0xAA, len);
        ReadPiece p;
        p.off = off;
        p.len = len;
        p.buf = buf;
        p.id = 0;
        run_iocp_batch(fh, iocp, {&p}, name);
        _aligned_free(buf);
    };
    test_single_aligned(0, 4096, "aligned 4KB O_DIRECT IOCP read");
    test_single_aligned(4096 * 123, 256 * 1024, "aligned 256KB O_DIRECT IOCP read");
    // 3.3 MiB rounded to 4KB sector = 3461120 bytes
    test_single_aligned(4096 * 512, 845 * 4096, "aligned 3.3MB O_DIRECT IOCP read");

    // 4. Test 16-piece concurrent split ReadFile + GetQueuedCompletionStatus and measure throughput
    {
        constexpr int kPieces = 16;
        constexpr DWORD kPieceLen = 2u << 20; // 16 * 2 MiB = 32 MiB
        uint8_t* arena = (uint8_t*)_aligned_malloc(kBaseSize, 4096);
        memset(arena, 0x55, kBaseSize);
        std::vector<ReadPiece> store(kPieces);
        std::vector<ReadPiece*> ptrs;
        for (int i = 0; i < kPieces; ++i) {
            store[i].off = (uint64_t)i * kPieceLen;
            store[i].len = kPieceLen;
            store[i].buf = arena + (size_t)i * kPieceLen;
            store[i].id = i;
            ptrs.push_back(&store[i]);
        }

        // Warm once then measure 10 rounds (320 MiB total) for stable throughput
        run_iocp_batch(fh, iocp, ptrs, "16-piece concurrent 32 MiB O_DIRECT IOCP read (warmup)");

        auto t0 = std::chrono::steady_clock::now();
        constexpr int kRounds = 10;
        bool ok_all = true;
        for (int r = 0; r < kRounds; ++r) {
            for (ReadPiece* p : ptrs) {
                memset(&p->ov, 0, sizeof(p->ov));
                p->ov.Offset = (DWORD)(p->off & 0xFFFFFFFFULL);
                p->ov.OffsetHigh = (DWORD)(p->off >> 32);
                BOOL ok = ReadFile(fh, p->buf, p->len, nullptr, &p->ov);
                if (!ok && GetLastError() != ERROR_IO_PENDING) { ok_all = false; break; }
            }
            for (int done = 0; done < kPieces; ++done) {
                DWORD got = 0;
                ULONG_PTR key = 0;
                LPOVERLAPPED pov = nullptr;
                if (!GetQueuedCompletionStatus(iocp, &got, &key, &pov, 10000) || !pov) {
                    ok_all = false;
                    break;
                }
                auto* p = reinterpret_cast<ReadPiece*>(pov);
                if (got != p->len) ok_all = false;
            }
            if (!ok_all) break;
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double total_mib = (double)(kRounds * kBaseSize) / (1024.0 * 1024.0);
        double mbs = sec > 0 ? total_mib / sec : 0.0;
        bool data_ok = verify_pattern(arena, 0, kBaseSize);
        char msg[128];
        snprintf(msg, sizeof(msg), "%.0f MiB in %.2f ms (%.1f MiB/s)", total_mib, sec * 1000.0, mbs);
        check(ok_all && data_ok, "16-piece concurrent 32 MiB x10 throughput", msg);
        _aligned_free(arena);
    }

    // 5. Test unaligned read fallback (fd_buf) via non-4K offset, length, and buffer address
    {
        std::vector<uint8_t> raw(10000 + 17, 0xCC);
        uint8_t* unaligned_buf = raw.data() + 13; // unaligned address
        const uint64_t unaligned_off = 12345;     // unaligned offset
        const DWORD unaligned_len = 7777;         // unaligned length
        ReadPiece p;
        p.off = unaligned_off;
        p.len = unaligned_len;
        p.buf = unaligned_buf;
        p.id = 99;
        run_iocp_batch(fh, iocp, {&p}, "unaligned O_DIRECT fallback via fd_buf");
    }

    // 6. Test VirtualLock returns TRUE even for large allocation (32 MiB > default 8 MiB ulimit -l)
    {
        void* vm = VirtualAlloc(nullptr, 32u << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        BOOL locked = vm && VirtualLock(vm, 32u << 20);
        check(locked == TRUE, "VirtualLock 32 MiB returns TRUE");
        if (vm) {
            VirtualUnlock(vm, 32u << 20);
            VirtualFree(vm, 0, MEM_RELEASE);
        }
    }

    // 7. Test GetOverlappedResult non-IOCP event wait (flag bit 0 skips IOCP)
    {
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        const DWORD len = 256 * 1024;
        uint8_t* buf = (uint8_t*)_aligned_malloc(len, 4096);
        memset(buf, 0x33, len);
        OVERLAPPED ov{};
        ov.Offset = 4096 * 17;
        ov.hEvent = (HANDLE)((uintptr_t)ev | 1u); // skip IOCP
        BOOL start = ReadFile(fh, buf, len, nullptr, &ov);
        DWORD start_err = GetLastError();
        DWORD got = 0;
        BOOL wait_ok = GetOverlappedResult(fh, &ov, &got, TRUE);
        bool pat_ok = verify_pattern(buf, 4096 * 17, len);
        // Verify nothing leaked onto IOCP queue
        DWORD qgot = 0;
        ULONG_PTR qkey = 0;
        LPOVERLAPPED qov = nullptr;
        BOOL leaked = GetQueuedCompletionStatus(iocp, &qgot, &qkey, &qov, 0);
        char msg[128];
        snprintf(msg, sizeof(msg), "got=%u start_err=%u leaked=%d", got, start_err, leaked ? 1 : 0);
        check(!start && start_err == ERROR_IO_PENDING && wait_ok && got == len && pat_ok && !leaked,
              "GetOverlappedResult non-IOCP event wait (skip IOCP)", msg);
        _aligned_free(buf);
        CloseHandle(ev);
    }

    // 8. Test non-IOCP handle with WaitForSingleObject + GetOverlappedResult
    {
        HANDLE fh_ev = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        const DWORD len = 64 * 1024;
        uint8_t* buf = (uint8_t*)_aligned_malloc(len, 4096);
        OVERLAPPED ov{};
        ov.Offset = 4096 * 99;
        ov.hEvent = ev;
        ReadFile(fh_ev, buf, len, nullptr, &ov);
        DWORD wr = WaitForSingleObject(ev, 5000);
        DWORD got = 0;
        BOOL gor = GetOverlappedResult(fh_ev, &ov, &got, FALSE);
        bool pat_ok = verify_pattern(buf, 4096 * 99, len);
        check(wr == WAIT_OBJECT_0 && gor && got == len && pat_ok,
              "non-IOCP WaitForSingleObject + GetOverlappedResult(wait=FALSE)");
        _aligned_free(buf);
        CloseHandle(ev);
        CloseHandle(fh_ev);
    }

    // 9. Test EOF partial read (last 4KB block extending past file end)
    {
        CloseHandle(iocp);
        CloseHandle(fh);
        const size_t kPartialTail = 1337;
        const size_t kTailSize = kBaseSize + kPartialTail;
        bool ok_w = write_test_file(wpath, kTailSize);
        check(ok_w, "rewrite file with 1337-byte partial tail");

        HANDLE fh2 = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        HANDLE iocp2 = CreateIoCompletionPort(fh2, nullptr, 0xE0FULL, 0);
        uint8_t* buf = (uint8_t*)_aligned_malloc(4096, 4096);
        memset(buf, 0x77, 4096);
        OVERLAPPED ov{};
        ov.Offset = (DWORD)kBaseSize;
        BOOL started = ReadFile(fh2, buf, 4096, nullptr, &ov);
        DWORD start_err = GetLastError();
        DWORD got = 0;
        ULONG_PTR key = 0;
        LPOVERLAPPED pov = nullptr;
        BOOL gqcs = GetQueuedCompletionStatus(iocp2, &got, &key, &pov, 5000);
        bool pat_ok = (got == kPartialTail) && verify_pattern(buf, kBaseSize, kPartialTail);
        char msg[128];
        snprintf(msg, sizeof(msg), "got=%u want=%zu gqcs=%d err=%u", got, kPartialTail, gqcs, GetLastError());
        check(!started && start_err == ERROR_IO_PENDING && gqcs && key == 0xE0FULL && pat_ok,
              "O_DIRECT EOF partial 4KB read (1337 bytes)", msg);

        // Also test read strictly past EOF returns ERROR_HANDLE_EOF
        memset(&ov, 0, sizeof(ov));
        ov.Offset = (DWORD)(kBaseSize + 4096);
        ReadFile(fh2, buf, 4096, nullptr, &ov);
        got = 999;
        gqcs = GetQueuedCompletionStatus(iocp2, &got, &key, &pov, 5000);
        DWORD eof_err = GetLastError();
        snprintf(msg, sizeof(msg), "gqcs=%d got=%u err=%u", gqcs, got, eof_err);
        check(!gqcs && got == 0 && eof_err == ERROR_HANDLE_EOF,
              "O_DIRECT read strictly past EOF returns ERROR_HANDLE_EOF", msg);

        // Test CancelIoEx safety
        BOOL cancel_ok = CancelIoEx(fh2, nullptr);
        check(cancel_ok == TRUE, "CancelIoEx safe return");

        _aligned_free(buf);
        CloseHandle(iocp2);
        CloseHandle(fh2);
    }

    DeleteFileW(wpath);
    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
