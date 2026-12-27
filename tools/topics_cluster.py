#!/usr/bin/env python3
"""
tools/topics_cluster.py — Offline Spherical k-Means / e-Means Expert Topic Builder for NimbleChonk.

Reads sparse routing-trace histograms recorded during real inference (`data/routing-traces.bin`),
clusters them using fast cosine-normalized spherical k-means (e-means style mini-batch/EM refinement
directly in NCTOPIC1's sqrt-frequency space), optionally merges with the 143 base clusters in
`assets/experts-topics.bin`, and writes a hash-verified `NCTOPIC1` library to `data/experts-topics.bin`.

Binary trace record format (appended by NimbleChonk when tiering.record_routing=true):
  struct TraceHeader { char magic[4] = "NCTR"; uint32_t n_ord; uint32_t n_exp; uint32_t tokens; uint32_t nnz; }
  followed by `nnz` pairs of (uint32_t expert_idx, uint32_t count).
"""
import argparse
import math
import os
import struct
import sys
from pathlib import Path

MAGIC = b"NCTOPIC1"
TRACE_MAGIC = b"NCTR"
HEADER_FMT = "<8sIIIQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAX_ROWS = 512


def fnv_mix(h: int, data: bytes) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    n = len(data)
    i = 0
    while i + 8 <= n:
        v = int.from_bytes(data[i:i + 8], "little")
        h = ((h ^ v) * 0x100000001B3) & mask
        h ^= (h >> 29)
        i += 8
    while i < n:
        h = ((h ^ data[i]) * 0x100000001B3) & mask
        i += 1
    return (h ^ (h >> 32)) & mask


def topic_file_hash(n_ord: int, n_exp: int, rows: int, ident: int, payload: bytes) -> int:
    hdr_zero = struct.pack(HEADER_FMT, MAGIC, 1, n_ord, n_exp, ident, 0, 0)
    return fnv_mix(fnv_mix(0xCBF29CE484222325, hdr_zero), payload)


def load_nctopic1(path: Path):
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"{path}: file too short")
    magic, ver, n_ord, n_exp, ident, fhash, zero = struct.unpack(HEADER_FMT, raw[:HEADER_SIZE])
    if magic != MAGIC or ver != 1 or zero != 0:
        raise ValueError(f"{path}: invalid NCTOPIC1 header")
    payload = raw[HEADER_SIZE:]
    n = n_ord * n_exp
    if len(payload) % n != 0:
        raise ValueError(f"{path}: unexpected payload size {len(payload)}")
    rows = len(payload) // n
    if topic_file_hash(n_ord, n_exp, rows, ident, payload) != fhash:
        raise ValueError(f"{path}: checksum mismatch")
    return n_ord, n_exp, rows, ident, payload


def save_nctopic1(path: Path, n_ord: int, n_exp: int, ident: int, rows_u8: list[bytes]):
    rows = len(rows_u8)
    if rows < 1 or rows > MAX_ROWS:
        raise ValueError(f"row count {rows} out of bounds [1..{MAX_ROWS}]")
    payload = b"".join(rows_u8)
    fhash = topic_file_hash(n_ord, n_exp, rows, ident, payload)
    hdr = struct.pack(HEADER_FMT, MAGIC, 1, n_ord, n_exp, ident, fhash, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(hdr + payload)
    os.replace(tmp, path)


def load_traces(path: Path):
    """Read sparse routing trace records -> list of (n_ord, n_exp, dict[idx -> sqrt_rate])."""
    data = path.read_bytes()
    pos = 0
    records = []
    n_ord_out = 0
    n_exp_out = 0
    while pos + 20 <= len(data):
        magic, n_ord, n_exp, tokens, nnz = struct.unpack_from("<4sIIII", data, pos)
        pos += 20
        if magic != TRACE_MAGIC:
            raise ValueError(f"{path}: corrupt trace record at offset {pos - 20}")
        if pos + nnz * 8 > len(data):
            break
        n_ord_out, n_exp_out = n_ord, n_exp
        vec = {}
        inv_tok = 1.0 / max(1, tokens)
        for _ in range(nnz):
            idx, cnt = struct.unpack_from("<II", data, pos)
            pos += 8
            if cnt > 0 and idx < n_ord * n_exp:
                f = min(1.0, cnt * inv_tok)
                vec[idx] = math.sqrt(f)
        if vec:
            records.append(vec)
    return n_ord_out, n_exp_out, records


def spherical_emeans(records: list[dict[int, float]], n_dim: int, k: int, iters: int = 20):
    """
    Fast sparse spherical k-means / e-means directly on sqrt-frequency routing vectors.
    Uses L2-normalized centroids with deterministic farthest-point (k-means++) seeding.
    """
    if not records:
        return []
    k = min(k, len(records))

    # Pre-normalize sparse records
    normed = []
    for r in records:
        norm = math.sqrt(sum(v * v for v in r.values())) or 1.0
        normed.append({idx: v / norm for idx, v in r.items()})

    def dot_sparse_dense(sp: dict[int, float], dense: list[float]) -> float:
        return sum(v * dense[idx] for idx, v in sp.items())

    # Deterministic farthest-point seeding (k-means++ cosine distance)
    centroids: list[list[float]] = []
    first = [0.0] * n_dim
    for idx, v in normed[0].items():
        first[idx] = v
    centroids.append(first)
    min_sim = [dot_sparse_dense(r, first) for r in normed]
    for _ in range(1, k):
        # Pick point least similar to any existing centroid
        best_i = min(range(len(normed)), key=lambda i: min_sim[i])
        c = [0.0] * n_dim
        for idx, v in normed[best_i].items():
            c[idx] = v
        centroids.append(c)
        for i, r in enumerate(normed):
            sim = dot_sparse_dense(r, c)
            if sim > min_sim[i]:
                min_sim[i] = sim

    assign = [0] * len(normed)
    for _ in range(iters):
        changed = 0
        for i, r in enumerate(normed):
            best_c = 0
            best_s = -1.0
            for ci, c in enumerate(centroids):
                s = dot_sparse_dense(r, c)
                if s > best_s:
                    best_s = s
                    best_c = ci
            if assign[i] != best_c:
                assign[i] = best_c
                changed += 1

        # Recompute L2-normalized centroids (e-means mean step)
        new_c = [[0.0] * n_dim for _ in range(k)]
        counts = [0] * k
        for i, r in enumerate(normed):
            ci = assign[i]
            counts[ci] += 1
            dst = new_c[ci]
            for idx, v in r.items():
                dst[idx] += v
        for ci in range(k):
            if counts[ci] == 0:
                continue
            vec = new_c[ci]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            inv = 1.0 / norm
            centroids[ci] = [v * inv for v in vec]
        if changed == 0:
            break

    # Convert each cluster back to raw mean sqrt-frequency bytes (0..255) for NCTOPIC1
    out_rows = []
    for ci in range(k):
        members = [records[i] for i, a in enumerate(assign) if a == ci]
        if not members:
            continue
        acc = {}
        for r in members:
            for idx, v in r.items():
                acc[idx] = acc.get(idx, 0.0) + v
        inv_m = 1.0 / len(members)
        buf = bytearray(n_dim)
        for idx, s in acc.items():
            q = int(round(255.0 * min(1.0, s * inv_m)))
            if q > 255:
                q = 255
            buf[idx] = q
        out_rows.append(bytes(buf))
    return out_rows


def main():
    ap = argparse.ArgumentParser(description="Build custom NCTOPIC1 expert topic clusters from routing traces.")
    ap.add_argument("--traces", type=Path, default=Path("data/routing-traces.bin"), help="Input routing traces file")
    ap.add_argument("--base", type=Path, default=Path("assets/experts-topics.bin"), help="Base NCTOPIC1 library to merge")
    ap.add_argument("--out", type=Path, default=Path("data/experts-topics.bin"), help="Output NCTOPIC1 library")
    ap.add_argument("--clusters", type=int, default=64, help="Number of custom clusters to extract from traces")
    ap.add_argument("--iters", type=int, default=20, help="Spherical k-means iterations")
    ap.add_argument("--no-base", action="store_true", help="Do not merge base clusters")
    args = ap.parse_args()

    base_rows: list[bytes] = []
    n_ord = 0
    n_exp = 0
    ident = 0
    if not args.no_base and args.base.exists():
        n_ord, n_exp, rows, ident, payload = load_nctopic1(args.base)
        stride = n_ord * n_exp
        base_rows = [payload[i * stride:(i + 1) * stride] for i in range(rows)]
        print(f"[topics-build] loaded {rows} base clusters from {args.base} ({n_ord}x{n_exp})")

    custom_rows: list[bytes] = []
    if args.traces.exists():
        t_ord, t_exp, recs = load_traces(args.traces)
        if recs:
            if n_ord == 0:
                n_ord, n_exp = t_ord, t_exp
            elif (t_ord, t_exp) != (n_ord, n_exp):
                raise SystemExit(f"Trace shape {t_ord}x{t_exp} != base shape {n_ord}x{n_exp}")
            max_custom = max(1, min(args.clusters, MAX_ROWS - len(base_rows)))
            print(f"[topics-build] clustering {len(recs)} routing traces into up to {max_custom} clusters...")
            custom_rows = spherical_emeans(recs, n_ord * n_exp, max_custom, iters=args.iters)
            print(f"[topics-build] produced {len(custom_rows)} custom workload clusters")
    else:
        print(f"[topics-build] no trace file at {args.traces}; enable tiering.record_routing: true to collect traces.")

    all_rows = base_rows + custom_rows
    if not all_rows:
        raise SystemExit("No base or trace clusters available to write.")
    if len(all_rows) > MAX_ROWS:
        all_rows = all_rows[:MAX_ROWS]

    save_nctopic1(args.out, n_ord, n_exp, ident, all_rows)
    print(f"[topics-build] wrote {len(all_rows)} clusters ({len(base_rows)} base + {len(custom_rows)} custom) -> {args.out}")


if __name__ == "__main__":
    main()
