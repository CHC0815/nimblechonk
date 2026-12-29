#!/usr/bin/env python3
"""
Fetch ONLY the Pixtral vision_encoder + vision_language_adapter tensors (~3.3 GB)
from a Hugging Face repo via HTTP Range requests (no need to download full 15 GB shards!)
and save them as `vision.safetensors` inside an existing `.ncxmodel` directory.
"""
import argparse
import json
import os
import pathlib
import struct
import time
import urllib.request

VISION_PREFIXES = (
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
)


def http_range(url: str, start: int, end_inclusive: int, headers: dict) -> bytes:
    h = dict(headers)
    h["Range"] = f"bytes={start}-{end_inclusive}"
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(description="Fetch vision.safetensors into an existing .ncxmodel directory via HTTP Range requests")
    ap.add_argument("--repo", default="synthetic0x/NemoChonk-Nano-95B-A7B-Heretic", help="Hugging Face repo ID")
    ap.add_argument("--out-dir", required=True, help="Target .ncxmodel directory")
    ap.add_argument("--skip-existing-in-dense", action="store_true", default=True,
                    help="Skip tensors already present in dense.safetensors (e.g. patch_merger/pre_mm_projector_norm)")
    args = ap.parse_args()

    out_dir = pathlib.Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "nimblechonk-vision-fetch/1.0"}
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok and pathlib.Path(os.path.expanduser("~/hftoken")).exists():
        tok = pathlib.Path(os.path.expanduser("~/hftoken")).read_text().strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    existing = set()
    dense_path = out_dir / "dense.safetensors"
    if args.skip_existing_in_dense and dense_path.exists():
        with open(dense_path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            dhdr = json.loads(f.read(n).decode("utf-8"))
            existing = set(dhdr.keys())

    # Discover index json
    tree_url = f"https://huggingface.co/api/models/{args.repo}/tree/main"
    req = urllib.request.Request(tree_url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        files = [f["path"] for f in json.loads(r.read().decode("utf-8"))]
    idx_files = [f for f in files if f.endswith("safetensors.index.json")]
    if not idx_files:
        raise SystemExit(f"No safetensors.index.json found in {args.repo}")
    idx_url = f"https://huggingface.co/{args.repo}/resolve/main/{idx_files[0]}"
    with urllib.request.urlopen(urllib.request.Request(idx_url, headers=headers), timeout=30) as r:
        wm = json.loads(r.read().decode("utf-8"))["weight_map"]

    by_shard = {}
    for name, shard in wm.items():
        if name.startswith(VISION_PREFIXES) and name not in existing:
            by_shard.setdefault(shard, []).append(name)

    if not by_shard:
        print("[vision-fetch] All vision tensors already present!")
        return

    # Read safetensors headers of only the relevant shards via HTTP Range
    items = []  # (name, dtype, shape, shard_url, abs_start, nbytes)
    for shard, names in sorted(by_shard.items()):
        surl = f"https://huggingface.co/{args.repo}/resolve/main/{shard}"
        hlen = struct.unpack("<Q", http_range(surl, 0, 7, headers))[0]
        hdr = json.loads(http_range(surl, 8, 8 + hlen - 1, headers).decode("utf-8"))
        data0 = 8 + hlen
        for name in sorted(names):
            meta = hdr[name]
            b0, b1 = meta["data_offsets"]
            items.append((name, meta["dtype"], meta["shape"], surl, data0 + b0, b1 - b0))

    items.sort(key=lambda x: (x[3], x[4]))
    total_bytes = sum(x[5] for x in items)
    print(f"[vision-fetch] Fetching {len(items)} vision tensors ({total_bytes / 1e9:.2f} GB) from {len(by_shard)} shard(s)...")

    # Coalesce contiguous or near-contiguous byte ranges per shard into <= 64 MB HTTP Range requests
    new_hdr = {"__metadata__": {"format": "ncxmodel-vision-v1", "source_repo": args.repo}}
    cur = 0
    for name, dtype, shape, _, _, nbytes in items:
        new_hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cur, cur + nbytes]}
        cur += nbytes
    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    out_tmp = out_dir / "vision.safetensors.part"
    out_final = out_dir / "vision.safetensors"
    t0 = time.time()
    written = 0

    with open(out_tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)

        # Group into coalesced batches <= 64 MiB with zero gaps (or small gap <= 1 MiB)
        i = 0
        while i < len(items):
            surl = items[i][3]
            batch_start = items[i][4]
            batch_end = items[i][4] + items[i][5]
            j = i + 1
            while j < len(items) and items[j][3] == surl:
                nxt_start = items[j][4]
                nxt_end = nxt_start + items[j][5]
                if nxt_start - batch_end <= (1 << 20) and (nxt_end - batch_start) <= (64 << 20):
                    batch_end = max(batch_end, nxt_end)
                    j += 1
                else:
                    break
            blob = http_range(surl, batch_start, batch_end - 1, headers)
            for k in range(i, j):
                _, _, _, _, a0, nb = items[k]
                off = a0 - batch_start
                f.write(blob[off:off + nb])
                written += nb
            dt = max(1e-3, time.time() - t0)
            print(f"  {written / 1e9:.2f} / {total_bytes / 1e9:.2f} GB ({100.0 * written / total_bytes:.1f}%) @ {written / 1e6 / dt:.1f} MB/s", flush=True)
            i = j

    os.replace(out_tmp, out_final)
    print(f"[vision-fetch] Saved {out_final} ({written / 1e9:.2f} GB, {len(items)} tensors) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
