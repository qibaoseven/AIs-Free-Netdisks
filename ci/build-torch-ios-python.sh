#!/bin/bash
# Build the torch_ios CPython extension (LibTorch-Lite + Metal) for iOS arm64.
# Requires dist/pytorch (PyTorch v2.8.0 iOS Metal) and dist/python (CPython 3.15).
set -euo pipefail
BASE="$(cd "$(dirname "$0")/.." && pwd)"
source "$BASE/toolchain/env.sh"
P="$BASE/dist/pytorch"
SRC="$BASE/src/torch-ios/torch_ios"
DEST="$BASE/dist/python/lib/python3.15/site-packages/torch_ios"
PYINC="$BASE/dist/python/Python.framework/Headers"
CXX="$BASE/toolchain/ios-clang++24"
[ -d "$P/lib" ] || { echo "missing $P (PyTorch iOS build)"; exit 1; }
[ -f "$PYINC/Python.h" ] || { echo "missing CPython headers in $PYINC"; exit 1; }
mkdir -p "$DEST"
cp "$SRC/__init__.py" "$DEST/__init__.py"
"$CXX" -std=c++17 -O2 -fPIC -dynamiclib \
  -I"$PYINC" -I"$P/include" -I"$P/include/torch/csrc/api/include" \
  "$SRC/_torch_ios.cpp" \
  "$P/lib/libtorch.a" -Wl,-force_load,"$P/lib/libtorch_cpu.a" \
  "$P/lib/libc10.a" "$P/lib/libpthreadpool.a" "$P/lib/libcpuinfo.a" \
  "$P/lib/libfmt.a" "$P/lib/libeigen_blas.a" \
  -F"$BASE/dist/python" -framework Python \
  -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph \
  -framework Foundation -framework Accelerate -framework CoreFoundation -framework QuartzCore -framework UIKit \
  -Wl,-install_name,@rpath/torch_ios/_torch_ios.cpython-315-iphoneos.so \
  -o "$DEST/_torch_ios.cpython-315-iphoneos.so" 2>&1 | grep -v 'does not support linking for platform iOS' || true
test -f "$DEST/_torch_ios.cpython-315-iphoneos.so"
echo "torch_ios built: $DEST/_torch_ios.cpython-315-iphoneos.so"
