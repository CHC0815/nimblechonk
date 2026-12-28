#!/usr/bin/env python3
"""
ncx_pack.py — Pack a Mistral 5 Nano MXFP4 checkpoint into a self-contained NimbleChonkXModel (.ncxmodel) bundle.

Supports two modes:
  1. Local instant conversion (reuses existing experts2.ncx or builds via ncx_stream_pack):
       python3 tools/ncx_pack.py --local-dir ~/models/heretic-mxfp4 \
         --existing-experts2 data/experts2.ncx --move-experts2 \
         --out ~/models/heretic-mxfp4.ncxmodel --name mistral-5-nano-heretic-mxfp4

  2. Streaming Hugging Face -> .ncxmodel -> Hugging Face upload (Colab CPU friendly, ~74 GB peak disk):
       python3 tools/ncx_pack.py --hf-repo mistralai/NemoChonk-Nano-95B-A7B-Preview \
         --ncx-stream-pack ./build/ncx_stream_pack \
         --out /content/base.ncxmodel --name mistral-5-nano-mxfp4 \
         --upload-repo Hamb1y/NemoChonk-Nano-95B-A7B-Base-NCX
"""
import argparse
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Dict, List, Tuple

EXP_RE = re.compile(r"^(layers\.(\d+)\.|mtp_layers\.0\.)experts\.(\d+)\.(w1\.weight|w1\.weight_scale|w2\.weight|w2\.weight_scale)$")
LEAF_ORDER = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
VISION_PREFIXES = ("vision_encoder.", "vision_language_adapter.")


def read_safetensors_header(path: pathlib.Path) -> Tuple[dict, int]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def read_experts2_ident(path: pathlib.Path) -> str:
    with open(path, "rb") as f:
        h = f.read(64)
    magic = h[:8]
    if magic != b"NCEXPRC2":
        raise ValueError(f"{path} has bad magic {magic!r}")
    ident_full = struct.unpack_from("<Q", h, 40)[0]
    return f"{ident_full:016x}"


def build_dense_safetensors_from_shards(
    shard_paths: List[pathlib.Path],
    out_path: pathlib.Path,
    keep_vision: bool = False,
) -> Tuple[int, int]:
    """Two-pass copy of all non-routed-expert tensors into a single dense.safetensors."""
    entries = []  # (name, meta, shard_path, abs_start, nbytes)
    for sp in shard_paths:
        hdr, data0 = read_safetensors_header(sp)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            if EXP_RE.match(name):
                continue
            if not keep_vision and name.startswith(VISION_PREFIXES):
                continue
            b0, b1 = meta["data_offsets"]
            entries.append((name, meta, sp, data0 + b0, b1 - b0))

    entries.sort(key=lambda x: x[0])
    new_hdr = {"__metadata__": {"format": "ncxmodel-dense-v1"}}
    cur = 0
    for name, meta, _, _, nbytes in entries:
        new_hdr[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [cur, cur + nbytes],
        }
        cur += nbytes

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with trailing spaces so data section starts 64-byte aligned
    rem = (8 + len(hdr_bytes)) % 64
    if rem:
        hdr_bytes += b" " * (64 - rem)

    tmp_path = out_path.with_suffix(".safetensors.tmp")
    buf_sz = 16 << 20
    written = 0
    t0 = time.time()
    with open(tmp_path, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        # Group reads by shard for sequential disk throughput
        open_files: Dict[pathlib.Path, object] = {}
        try:
            for name, _, sp, abs_start, nbytes in entries:
                if sp not in open_files:
                    open_files[sp] = open(sp, "rb")
                sf = open_files[sp]
                sf.seek(abs_start)
                left = nbytes
                while left > 0:
                    chunk = sf.read(min(buf_sz, left))
                    if not chunk:
                        raise IOError(f"Unexpected EOF reading {name} from {sp}")
                    out_f.write(chunk)
                    left -= len(chunk)
                    written += len(chunk)
        finally:
            for sf in open_files.values():
                sf.close()
    tmp_path.replace(out_path)
    dt = max(time.time() - t0, 1e-3)
    print(f"[ncx_pack] wrote {out_path.name}: {len(entries)} tensors, {written / 1e9:.2f} GB in {dt:.1f}s ({written / 1e6 / dt:.0f} MB/s)")
    return len(entries), written


def stream_hf_and_pack(
    hf_repo: str,
    out_dir: pathlib.Path,
    packer_bin: pathlib.Path,
    keep_vision: bool,
    threads: int,
    token: str,
) -> Tuple[int, int, str]:
    """Stream safetensors shards one at a time from HF: extract dense tensors + pack experts2.ncx, deleting each shard immediately."""
    from huggingface_hub import hf_hub_download

    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    dense_chunks_dir = work_dir / "dense_parts"
    dense_chunks_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download lightweight metadata files
    for fname in ("params.json", "tekken.json", "LICENSE.md", "consolidated.safetensors.index.json"):
        try:
            p = hf_hub_download(repo_id=hf_repo, filename=fname, local_dir=str(work_dir), token=token or None)
            if fname != "consolidated.safetensors.index.json":
                shutil.copy2(p, out_dir / fname)
        except Exception as e:
            if fname in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
                raise
            print(f"[ncx_pack] note: optional {fname} skipped ({e})")

    idx = json.loads((work_dir / "consolidated.safetensors.index.json").read_text())
    wm: Dict[str, str] = idx["weight_map"]

    # Determine exact MoE ordinal ordering: numeric sort of trunk layer slot numbers, then mtp_layers.0 last
    trunk_slots = sorted({int(m.group(2)) for k in wm if (m := EXP_RE.match(k)) and m.group(2) is not None})
    has_mtp = any(k.startswith("mtp_layers.0.experts.") for k in wm)
    slot_to_ord = {slot: i for i, slot in enumerate(trunk_slots)}
    mtp_ord = len(trunk_slots)
    n_ord = len(trunk_slots) + (1 if has_mtp else 0)
    n_exp = 512
    print(f"[ncx_pack] detected {len(trunk_slots)} trunk MoE ordinals + MTP={has_mtp} => {n_ord * n_exp} experts")

    # Sort shards by lowest expert g first so contiguous writes flush early and minimize spool space
    shard_min_g: Dict[str, int] = {}
    for k, sh in wm.items():
        m = EXP_RE.match(k)
        if not m:
            shard_min_g.setdefault(sh, 1 << 30)
            continue
        ord_i = slot_to_ord[int(m.group(2))] if m.group(2) is not None else mtp_ord
        g = ord_i * n_exp + int(m.group(3))
        if sh not in shard_min_g or g < shard_min_g[sh]:
            shard_min_g[sh] = g
    shards = sorted(set(wm.values()), key=lambda sh: (shard_min_g.get(sh, 1 << 30), sh))
    ef2_out = out_dir / "experts2.ncx"
    cmd = [
        str(packer_bin),
        "--out", str(ef2_out),
        "--n-ord", str(n_ord),
        "--n-trunk", str(len(trunk_slots)),
        "--n-exp", str(n_exp),
        "--threads", str(threads),
    ]
    print(f"[ncx_pack] launching streaming packer: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    dense_part_paths: List[pathlib.Path] = []
    try:
        for si, shard_name in enumerate(shards, 1):
            print(f"\n[ncx_pack] [{si}/{len(shards)}] Downloading {shard_name} from {hf_repo}...")
            t0 = time.time()
            sp = pathlib.Path(hf_hub_download(repo_id=hf_repo, filename=shard_name, local_dir=str(work_dir), token=token or None))
            print(f"[ncx_pack] downloaded {shard_name} ({sp.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s")

            hdr, data0 = read_safetensors_header(sp)
            # Extract dense tensors from this shard into a compact dense part file
            part_path = dense_chunks_dir / f"dense_part_{si:02d}.safetensors"
            build_dense_safetensors_from_shards([sp], part_path, keep_vision=keep_vision)
            dense_part_paths.append(part_path)

            # Group routed expert tensors present in this shard by global ID g
            exps_in_shard: Dict[int, Dict[str, Tuple[int, int]]] = {}
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                m = EXP_RE.match(name)
                if not m:
                    continue
                slot_s = m.group(2)
                e_idx = int(m.group(3))
                leaf = m.group(4)
                ord_i = slot_to_ord[int(slot_s)] if slot_s is not None else mtp_ord
                g = ord_i * n_exp + e_idx
                b0, b1 = meta["data_offsets"]
                exps_in_shard.setdefault(g, {})[leaf] = (data0 + b0, b1 - b0)

            print(f"[ncx_pack] streaming {len(exps_in_shard)} experts from {shard_name} -> ncx_stream_pack...")
            with open(sp, "rb") as sf:
                for g in sorted(exps_in_shard):
                    leaves = exps_in_shard[g]
                    if len(leaves) != 4:
                        raise RuntimeError(f"Expert g={g} split across shards ({list(leaves.keys())})")
                    proc.stdin.write(struct.pack("<I", g))
                    for lf in LEAF_ORDER:
                        off, nb = leaves[lf]
                        sf.seek(off)
                        data = sf.read(nb)
                        if len(data) != nb:
                            raise IOError(f"Short read for g={g} {lf}")
                        proc.stdin.write(data)
            proc.stdin.flush()

            # Delete the 20 GB raw shard (+ HF cache blob if symlinked) immediately to keep Colab disk low!
            if sp.is_symlink():
                real_blob = sp.resolve()
                sp.unlink(missing_ok=True)
                real_blob.unlink(missing_ok=True)
            else:
                sp.unlink(missing_ok=True)
            print(f"[ncx_pack] freed raw {shard_name}")

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ncx_stream_pack exited with code {rc}")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        raise

    # Merge tiny dense parts into final single dense.safetensors
    n_dense, dense_bytes = build_dense_safetensors_from_shards(dense_part_paths, out_dir / "dense.safetensors", keep_vision=keep_vision)
    shutil.rmtree(work_dir, ignore_errors=True)
    ident_hex = read_experts2_ident(ef2_out)
    return n_dense, dense_bytes, ident_hex


def write_manifest_and_card(
    out_dir: pathlib.Path,
    model_name: str,
    source_repo: str,
    ident_hex: str,
    n_dense: int,
    dense_bytes: int,
    keep_vision: bool,
    repo_root: pathlib.Path,
):
    ef2_path = out_dir / "experts2.ncx"
    ef2_bytes = ef2_path.stat().st_size

    # Copy routing helpers (experts-topics.bin, experts-guess.bin) from NimbleChonk assets if available
    bundled_assets = []
    for fname in ("experts-topics.bin", "experts-guess.bin"):
        for cand in (repo_root / "assets" / fname, repo_root / "data" / fname):
            if cand.exists():
                shutil.copy2(cand, out_dir / fname)
                bundled_assets.append(fname)
                break

    manifest = {
        "format": "ncxmodel",
        "version": 1,
        "name": model_name,
        "source_model": source_repo,
        "ident_full": ident_hex,
        "dense": "dense.safetensors",
        "dense_tensors": n_dense,
        "dense_bytes": dense_bytes,
        "experts2": "experts2.ncx",
        "experts2_bytes": ef2_bytes,
        "has_vision": keep_vision,
        "assets": bundled_assets,
        "created_unix": int(time.time()),
    }
    (out_dir / "manifest.ncxmodel").write_text(json.dumps(manifest, indent=2) + "\n")

    card = f"""---
base_model: {source_repo}
base_model_relation: quantized
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
tags:
  - nimblechonk
  - ncxmodel
  - mistral
  - mistral5
  - nemochonk
  - mxfp4
  - moe
  - avx512
---

# {model_name} (NimbleChonkXModel `.ncxmodel`)

Pre-packed **NimbleChonkXModel (`.ncxmodel`)** release of [`{source_repo}`](https://huggingface.co/{source_repo}) for [**NimbleChonk**](https://github.com/hamb1y/nimblechonk) — download and run at **up to 202 tok/s** on 16 GB Blackwell GPUs with **zero local repacking step** and **zero 155 GB temporary disk overhead**.

## What's Inside

- **`dense.safetensors`** (`{dense_bytes / 1e9:.2f} GB`, `{n_dense}` tensors): All dense, attention, GDP, shared-expert, embedding, `lm_head`, and MTP non-expert weights in lossless original precision (`--dense-fp8 on/off` both supported at runtime).
- **`experts2.ncx`** (`{ef2_bytes / 1e9:.2f} GB`, `14,848` routed + MTP experts): Full **native MXFP4** experts pre-compacted into NimbleChonk's exact AVX-512 dead-unit-stripped + scale-palette format (feeds both RAM arena and GPU VRAM directly).
- **`manifest.ncxmodel`**, **`params.json`**, **`tekken.json`**, **`experts-topics.bin`**, **`experts-guess.bin`**, **`LICENSE.md`**.

## Quick Start

```bash
git clone https://github.com/hamb1y/nimblechonk.git
cd nimblechonk
./install.sh --setup-pi
nimblechonk serve
```

> **Note:** Only tested and maintained for NVIDIA Blackwell. PRs for support of others is welcome.
"""
    (out_dir / "README.md").write_text(card)
    print(f"[ncx_pack] wrote manifest.ncxmodel (ident={ident_hex}) + README.md")


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Pack a Mistral 5 Nano MXFP4 model into NimbleChonkXModel (.ncxmodel)")
    ap.add_argument("--local-dir", default="", help="Existing local safetensors checkpoint directory")
    ap.add_argument("--existing-experts2", default="", help="Reuse an already-built experts2.ncx")
    ap.add_argument("--move-experts2", action="store_true", help="Move (rename) existing experts2.ncx instead of copying")
    ap.add_argument("--hf-repo", default="", help="Source Hugging Face repo ID for streaming Colab CPU pack")
    ap.add_argument("--ncx-stream-pack", default="", help="Path to compiled ncx_stream_pack binary")
    ap.add_argument("--out", required=True, help="Output .ncxmodel directory")
    ap.add_argument("--name", default="mistral-5-nano-mxfp4", help="Model name in manifest/card")
    ap.add_argument("--source-repo", default="", help="Upstream HF repo ID for attribution in manifest/card")
    ap.add_argument("--keep-vision", action="store_true", help="Include Pixtral vision_encoder tensors in dense.safetensors")
    ap.add_argument("--threads", type=int, default=max(1, min(16, os.cpu_count() or 4)))
    ap.add_argument("--upload-repo", default="", help="Optional destination Hugging Face repo ID to upload the .ncxmodel bundle")
    ap.add_argument("--hf-token", default="", help="Hugging Face write token (or HF_TOKEN env var / ~/hftoken)")
    args = ap.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_dir = pathlib.Path(os.path.expanduser(args.out))
    out_dir.mkdir(parents=True, exist_ok=True)

    token = args.hf_token or os.environ.get("HF_TOKEN", "")
    if not token and pathlib.Path.home().joinpath("hftoken").exists():
        token = pathlib.Path.home().joinpath("hftoken").read_text().strip()

    if args.local_dir:
        src_dir = pathlib.Path(os.path.expanduser(args.local_dir))
        shards = sorted(src_dir.glob("*.safetensors"))
        if not shards:
            raise SystemExit(f"No *.safetensors found in {src_dir}")
        for fname in ("params.json", "tekken.json", "LICENSE.md"):
            if (src_dir / fname).exists():
                shutil.copy2(src_dir / fname, out_dir / fname)
        n_dense, dense_bytes = build_dense_safetensors_from_shards(shards, out_dir / "dense.safetensors", keep_vision=args.keep_vision)
        dst_ef2 = out_dir / "experts2.ncx"
        if args.existing_experts2:
            src_ef2 = pathlib.Path(os.path.expanduser(args.existing_experts2))
            if not src_ef2.exists():
                raise SystemExit(f"existing-experts2 not found: {src_ef2}")
            if args.move_experts2:
                shutil.move(str(src_ef2), str(dst_ef2))
                print(f"[ncx_pack] moved {src_ef2} -> {dst_ef2}")
            else:
                shutil.copy2(src_ef2, dst_ef2)
                print(f"[ncx_pack] copied {src_ef2} -> {dst_ef2}")
        else:
            raise SystemExit("Local mode without --existing-experts2: run xf_expfile2 first or pass --existing-experts2")
        ident_hex = read_experts2_ident(dst_ef2)
        src_repo = args.source_repo or args.name
    elif args.hf_repo:
        packer = pathlib.Path(args.ncx_stream_pack or (repo_root / "build" / "ncx_stream_pack"))
        if not packer.exists():
            raise SystemExit(f"ncx_stream_pack binary not found: {packer}")
        n_dense, dense_bytes, ident_hex = stream_hf_and_pack(
            args.hf_repo, out_dir, packer, args.keep_vision, args.threads, token
        )
        src_repo = args.source_repo or args.hf_repo
    else:
        raise SystemExit("Specify either --local-dir or --hf-repo")

    write_manifest_and_card(out_dir, args.name, src_repo, ident_hex, n_dense, dense_bytes, args.keep_vision, repo_root)

    if args.upload_repo:
        from huggingface_hub import HfApi
        if not token:
            raise SystemExit("HF write token required for --upload-repo (pass --hf-token or set HF_TOKEN)")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.upload_repo, repo_type="model", exist_ok=True)
        print(f"[ncx_pack] uploading {out_dir} -> https://huggingface.co/{args.upload_repo} ...")
        upload_fn = getattr(api, "upload_large_folder", None) or api.upload_folder
        upload_fn(
            folder_path=str(out_dir),
            repo_id=args.upload_repo,
            repo_type="model",
        )
        print(f"[ncx_pack] DONE! Published https://huggingface.co/{args.upload_repo}")


if __name__ == "__main__":
    main()
