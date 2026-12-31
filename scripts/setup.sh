#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

WITH_USB=0
if [[ "$(uname -s)" == "Darwin" || "${1:-}" == "--usb" ]]; then
  WITH_USB=1
fi

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Optional macOS / Chestnut ASM2464 USB4 backend (tinygrad USB+NV)
# Not needed on native Linux / Windows-WSL2 PCIe NVIDIA GPUs (uses libcuda.so.1 directly!).
if [[ "$WITH_USB" == "1" ]]; then
  if [[ ! -d tinygrad ]]; then
    git clone --depth 1 https://github.com/tinygrad/tinygrad.git
  fi
  pip install -e ./tinygrad
  python3 usb/patch_tg_b5060.py ./tinygrad
  python3 usb/patch_ip_b5060.py ./tinygrad
fi

# Compile cross-platform C++ SIMD host library
if [[ "$(uname -s)" == "Darwin" ]]; then
  if ! clang++ -O3 -std=c++17 -shared -fPIC host/qwen38_host.cpp -o host/libqwen38_host.dylib 2>/dev/null; then
    SDK="/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk"
    clang++ -O3 -std=c++17 -shared -fPIC -isysroot "$SDK" host/qwen38_host.cpp -o host/libqwen38_host.dylib
  fi
else
  ARCH_FLAGS=""
  if [[ "$(uname -m)" == "x86_64" ]]; then
    ARCH_FLAGS="-mavx2 -mf16c -mfma"
  fi
  g++ -O3 -std=c++17 -shared -fPIC -pthread $ARCH_FLAGS host/qwen38_host.cpp -o host/libqwen38_host.so
fi
echo "Setup complete!"
