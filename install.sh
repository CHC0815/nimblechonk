#!/usr/bin/env bash
# install.sh — Native Linux onboarding script for NimbleChonk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETUP_PI=0
for arg in "$@"; do
  case "$arg" in
    --setup-pi) SETUP_PI=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--setup-pi]"
      echo "  Builds nimblechonk + tools, symlinks ~/.local/bin/nimblechonk,"
      echo "  and initializes ~/.config/nimblechonk/config.yaml if absent."
      exit 0
      ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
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
  echo "ERROR: liburing headers not found (install liburing-dev / liburing)." >&2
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

echo "==> Configuring & building NimbleChonk (CMake + Ninja)..."
cmake -S "$ROOT" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build" -j"$(nproc)"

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
