#!/usr/bin/env bash
# install.sh — Single-command native Linux onboarding for NimbleChonk.
# Usage: ./install.sh [--setup-pi] [--tune] [--fastfiles] [--jobs N]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETUP_PI=0
RUN_TUNE=0
BUILD_FASTFILES=0
BUILD_JOBS=6

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup-pi)  SETUP_PI=1; shift ;;
    --tune)      RUN_TUNE=1; shift ;;
    --fastfiles) BUILD_FASTFILES=1; shift ;;
    --jobs|-j)   BUILD_JOBS="${2:-6}"; shift 2 ;;
    -h|--help)
      echo "Usage: ./install.sh [--setup-pi] [--tune] [--fastfiles] [--jobs N]"
      echo "  Builds nimblechonk + tools (-j6 safe default), links ~/.local/bin/nimblechonk,"
      echo "  and initializes ~/.config/nimblechonk/config.yaml if absent."
      echo "  --setup-pi   Configure Pi coding agent (~/.pi/agent/models.json) for http://127.0.0.1:4001/v1"
      echo "  --tune       Apply safe Linux low-latency limits, performance governor, and IRQ steering (sudo)"
      echo "  --fastfiles  Build compact AVX-512 experts2.ncx arena into data/ (requires ~95 GB temp space)"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

echo "==> Checking prerequisites..."
for cmd in g++ cmake ninja python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: missing required tool '$cmd'" >&2
    exit 1
  fi
  echo "  [ok] $cmd: $(command -v "$cmd")"
done

if pkg-config --exists liburing 2>/dev/null || [[ -f /usr/include/liburing.h ]]; then
  echo "  [ok] liburing detected"
else
  echo "ERROR: liburing headers not found (install liburing / liburing-dev)." >&2
  exit 1
fi

if grep -qw avx512f /proc/cpuinfo 2>/dev/null; then
  echo "  [ok] CPU AVX-512F detected"
else
  echo "  [warn] AVX-512F not detected — CPU experts will fall back to AVX2/scalar."
fi

if [[ -e /usr/lib/x86_64-linux-gnu/libcuda.so.1 || -e /usr/lib/libcuda.so.1 || -e /usr/lib64/libcuda.so.1 ]]; then
  echo "  [ok] CUDA driver (libcuda.so.1) detected"
else
  echo "  [warn] libcuda.so.1 not found in standard paths (CPU-only tests still work)."
fi

echo "==> Configuring & building NimbleChonk (CMake + Ninja, -j${BUILD_JOBS})..."
cmake -S "$ROOT" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build" -j"${BUILD_JOBS}"

echo "==> Installing symlink ~/.local/bin/nimblechonk..."
mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/build/nimblechonk" "$HOME/.local/bin/nimblechonk"

CFG_DIR="$HOME/.config/nimblechonk"
CFG_FILE="$CFG_DIR/config.yaml"
if [[ ! -f "$CFG_FILE" ]]; then
  echo "==> Writing default config to $CFG_FILE..."
  mkdir -p "$CFG_DIR"
  cp "$ROOT/config/nimblechonk.example.yaml" "$CFG_FILE"
else
  echo "  [ok] Keeping existing $CFG_FILE"
fi

if [[ "$RUN_TUNE" -eq 1 ]]; then
  echo "==> Running scripts/tune-linux.sh (sudo)..."
  sudo "$ROOT/scripts/tune-linux.sh"
fi

if [[ "$BUILD_FASTFILES" -eq 1 ]]; then
  echo "==> Building compact AVX-512 experts2.ncx arena..."
  mkdir -p "$ROOT/data"
  CKPT=$(python3 -c 'import os,re,pathlib; m=re.search(r"checkpoint:\s*\"([^\"]+)\"", pathlib.Path("'"$CFG_FILE"'").read_text()); print(os.path.expanduser(m.group(1) if m else "~/models/heretic-mxfp4"))')
  NC_CKPT="$CKPT" "$ROOT/build/xf_expfile" build --out "$ROOT/data/experts.ncx"
  NC_CKPT="$CKPT" "$ROOT/build/xf_expfile2" build --src "$ROOT/data/experts.ncx" --out "$ROOT/data/experts2.ncx"
  echo "  [ok] Built $ROOT/data/experts2.ncx"
fi

if [[ "$SETUP_PI" -eq 1 ]]; then
  PI_DIR="$HOME/.pi/agent"
  PI_MODELS="$PI_DIR/models.json"
  mkdir -p "$PI_DIR"
  echo "==> Configuring Pi agent provider for NimbleChonk (http://127.0.0.1:4001/v1)..."
  python3 - "$PI_MODELS" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
data = json.loads(p.read_text()) if p.exists() else {}
providers = data.setdefault("providers", {})
providers["nimblechonk"] = {
    "baseUrl": "http://127.0.0.1:4001/v1",
    "api": "openai-completions",
    "apiKey": "local",
    "models": [{
        "id": "mistral-5-nano-heretic-mxfp4",
        "name": "Mistral 5 Nano Heretic (NimbleChonk)",
        "reasoning": True,
        "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 262144,
        "maxTokens": 8192,
        "compat": {"supportsDeveloperRole": False},
    }],
}
p.write_text(json.dumps(data, indent=2) + "\n")
print(f"  [ok] Updated {p}")
PY
fi

echo ""
echo "NimbleChonk installed successfully!"
echo "  Binary: ~/.local/bin/nimblechonk -> $ROOT/build/nimblechonk"
echo "  Config: $CFG_FILE"
echo "  Check:  nimblechonk config"
echo "  Serve:  nimblechonk serve"
