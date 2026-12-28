#!/bin/bash
# Build MLX 0.33.0 for iOS arm64 (iPhoneOS 17+) with BOTH Metal GPU and CPU backends.
# Runs on Linux with the Nyxian iPhoneOS26.5 SDK + Clang 24 wrapper in toolchain/.
#
# How the Metal kernels are built without xcrun metal:
#   - MLX_METAL_JIT=ON + patch `mlx-0.33.0-ios.patch` makes the build JIT-only:
#     the 12 upstream precompiled .metal kernels (+ fence) are inlined into
#     `jit_extra_kernels.cpp` by `scripts/gen_mlx_jit_extra.py` and all Metal
#     shaders are compiled on device at runtime via newLibraryWithSource.
#   - `make_compiled_preamble.sh` is patched to preprocess with ios-clang24 and
#     tiny stub <metal_*> headers (toolchain/metal-stubs), instead of xcrun metal.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/toolchain/env.sh"
MLX_VERSION="${MLX_VERSION:-0.33.0}"
MLX_SRC="${MLX_SRC:-$ROOT/src/mlx-$MLX_VERSION}"
if [ ! -d "$MLX_SRC" ]; then
  mkdir -p "$ROOT/src"
  tar -xzf "$ROOT/src/mlx-$MLX_VERSION.tar.gz" -C "$ROOT/src"
fi
if ! grep -q "MLX_METAL_JIT_ONLY" "$MLX_SRC/mlx/backend/metal/CMakeLists.txt" 2>/dev/null; then
  (cd "$MLX_SRC" && patch -p1 < "$ROOT/patches/mlx-$MLX_VERSION-ios.patch")
fi
export MLX_METAL_STUB_DIR="${MLX_METAL_STUB_DIR:-$ROOT/toolchain/metal-stubs}"
export MLX_METAL_PREPROCESSOR="${MLX_METAL_PREPROCESSOR:-$ROOT/toolchain/ios-clang24}"
BUILD="${MLX_BUILD_DIR:-$ROOT/build/mlx-metal-jit}"
cmake -S "$MLX_SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ROOT/toolchain/ios-mlx.cmake" \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DMLX_BUILD_METAL=ON -DMLX_METAL_JIT=ON -DMLX_BUILD_CPU=ON \
  -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF \
  -DMLX_BUILD_PYTHON_BINDINGS=OFF -DMLX_BUILD_GGUF=OFF -DMLX_BUILD_SAFETENSORS=OFF \
  -DMLX_USE_CCACHE=OFF
cmake --build "$BUILD" -j"$(nproc)"
PREFIX="${MLX_INSTALL_DIR:-$ROOT/build/mlx-metal-jit-install}"
cmake --install "$BUILD" --prefix "$PREFIX"
mkdir -p "$ROOT/dist/lib"
cp -f "$PREFIX/lib/libmlx.a" "$ROOT/dist/lib/libmlx.a"
# Link note: frameworks Metal/Foundation/Accelerate/QuartzCore plus toolchain libclang_rt.ios
echo "Installed: $ROOT/dist/lib/libmlx.a"
