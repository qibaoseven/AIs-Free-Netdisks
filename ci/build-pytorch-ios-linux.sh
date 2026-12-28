#!/bin/bash
# Build PyTorch v2.8.0 for iOS arm64 (Lite interpreter + Metal/MPSCNN) on a Linux GitHub runner
# using Clang 24 + iPhoneOS 26.5 SDK + ld64.lld (same toolchain as the other iOS cross builds).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/ci/lib.sh"
setup_toolchain

export IOS_CLANG24 IOS_CLANG24XX IOS_LD IOS_SDK IOS_MIN_OS IOS_SDK_VERSION
export IOS_SWIFT_TC="$CIENV/clang24"
export IOS_TOOLCHAIN_LIB="$IOROOT/toolchain/lib"
export IOS_REAL_CLANG="$IOS_CLANG24"
export IOS_REAL_CLANGXX="$IOS_CLANG24XX"
export IOS_LLVM_AR="$(command -v llvm-ar || echo /usr/bin/ar)"
export IOS_LLVM_RANLIB="$(command -v llvm-ranlib || echo /usr/bin/ranlib)"
export PATH="$CIENV/bin:$IOROOT/toolchain:$PATH"
echo "=== host ==="; uname -a; nproc; cmake --version | head -1; ninja --version; python3 --version
echo "IOS_SDK=$IOS_SDK"; echo "IOS_CLANG24=$IOS_CLANG24"; echo "IOS_LD=$IOS_LD"

WORK="${WORK:-$ROOT/work}"; mkdir -p "$WORK"
PVDIR="${PYTORCH_DIR:-$WORK/pytorch-linux}"
VER="${PYTORCH_VER:-v2.8.0}"
PATCH="$ROOT/ci/patches/pytorch-$VER-ios.patch"
JOBS="${JOBS:-$(nproc)}"
BUILD_ROOT="${BUILD_ROOT:-$WORK/pytorch-linux-build_ios}"
INSTALL_PREFIX="$BUILD_ROOT/install"

if [ ! -d "$PVDIR/.git" ]; then
  echo "=== clone PyTorch $VER ==="
  git clone --depth 1 --branch "$VER" https://github.com/pytorch/pytorch.git "$PVDIR"
fi
git config --global --add safe.directory "$PVDIR" >/dev/null 2>&1 || true
cd "$PVDIR"
echo "=== reset source to $VER ==="
git reset --hard -q "$VER"
git clean -fdq -e third_party/eigen
if [ -f "$PATCH" ]; then echo "=== apply $PATCH ==="; git apply --whitespace=nowarn "$PATCH"; fi

if [ ! -f third_party/fmt/CMakeLists.txt ] || [ ! -f third_party/pybind11/CMakeLists.txt ]; then
  echo "=== init submodules ==="
  git submodule sync --recursive
  if ! git submodule update --init --recursive --jobs 4 --depth 1; then
    echo "shallow submodule update failed, retrying full"
    git submodule update --init --recursive --jobs 4
  fi
fi
if [ ! -f third_party/eigen/blas/single.cpp ]; then
  echo "=== checkout Eigen $(cat third_party/eigen_pin.txt) ==="
  rm -rf third_party/eigen
  git clone --depth 1 --branch "$(cat third_party/eigen_pin.txt)" https://gitlab.com/libeigen/eigen.git third_party/eigen
fi
[ -f third_party/eigen/blas/single.cpp ] || { echo "ERROR: Eigen checkout incomplete" >&2; exit 1; }

mkdir -p "$BUILD_ROOT"
cd "$BUILD_ROOT"
if [ ! -f CMakeCache.txt ]; then
  echo "=== cmake configure PyTorch $VER iOS arm64 (Linux clang24 cross, Metal ON, JOBS=$JOBS) ==="
  cmake -G Ninja -DCMAKE_MAKE_PROGRAM="$(command -v ninja)" "$PVDIR" \
    -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
    -DCMAKE_BUILD_TYPE=MinSizeRel \
    -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_SYSTEM_NAME=iOS \
    -DCMAKE_SYSTEM_PROCESSOR=arm64 \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$IOS_MIN_OS" \
    -DCMAKE_OSX_SYSROOT="$IOS_SDK" \
    -DCMAKE_C_COMPILER="$IOROOT/toolchain/ios-clang24" \
    -DCMAKE_CXX_COMPILER="$IOROOT/toolchain/ios-clang++24" \
    -DCMAKE_OBJC_COMPILER="$IOROOT/toolchain/ios-clang24" \
    -DCMAKE_OBJCXX_COMPILER="$IOROOT/toolchain/ios-clang++24" \
    -DCMAKE_AR="$IOROOT/toolchain/ios-ar" \
    -DCMAKE_RANLIB="$IOROOT/toolchain/ios-ranlib" \
    -DCMAKE_INSTALL_NAME_TOOL=/bin/true \
    -DCMAKE_STRIP=/bin/true \
    -DCMAKE_C_COMPILER_WORKS=TRUE \
    -DCMAKE_CXX_COMPILER_WORKS=TRUE \
    -DCMAKE_OBJC_COMPILER_WORKS=TRUE \
    -DCMAKE_OBJCXX_COMPILER_WORKS=TRUE \
    -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
    -DPython_EXECUTABLE="$(command -v python3)" \
    -DPython3_EXECUTABLE="$(command -v python3)" \
    -DBUILD_CUSTOM_PROTOBUF=OFF \
    -DBUILD_LITE_INTERPRETER=ON \
    -DTRACING_BASED=OFF \
    -DUSE_LIGHTWEIGHT_DISPATCH=OFF \
    -DUSE_LITE_INTERPRETER_PROFILER=OFF \
    -DBUILD_TEST=OFF \
    -DBUILD_BINARY=OFF \
    -DBUILD_PYTHON=OFF \
    -DUSE_CUDA=OFF \
    -DUSE_ROCM=OFF \
    -DUSE_ITT=OFF \
    -DUSE_GFLAGS=OFF \
    -DUSE_OPENCV=OFF \
    -DUSE_MPI=OFF \
    -DUSE_NUMPY=OFF \
    -DUSE_NNPACK=OFF \
    -DUSE_MKLDNN=OFF \
    -DUSE_DISTRIBUTED=OFF \
    -DUSE_PYTORCH_METAL=ON \
    -DCMAKE_THREAD_LIBS_INIT=-lpthread \
    -DCMAKE_HAVE_THREADS_LIBRARY=1 \
    -DCMAKE_USE_PTHREADS_INIT=1 \
    -DCMAKE_CXX_FLAGS=-fobjc-arc \
    "$@"
fi

echo "=== build (-j$JOBS) ==="
cmake --build . --target install --parallel "$JOBS"

echo "=== package output ==="
OUT_ROOT="$ROOT/build-out"
OUT="$OUT_ROOT/pytorch-dist"
rm -rf "$OUT_ROOT/pytorch-dist"
mkdir -p "$OUT_ROOT"
cp -a "$INSTALL_PREFIX" "$OUT"
{
  echo "=== PyTorch iOS arm64 Metal build (Linux clang24 cross) ==="
  echo "version=$VER lite=ON tracing=OFF metal=ON clang=24 sdk=$IOS_SDK_VERSION"
  echo "=== installed files ==="
  find "$OUT" -maxdepth 3 -type f -exec ls -lh {} \; | head -120
  echo "=== static libraries ==="
  find "$OUT/lib" -maxdepth 1 -type f -name '*.a' -exec file {} \; 2>/dev/null || true
  echo "=== Metal/MPSCNN symbols ==="
  for f in "$OUT"/lib/libtorch*.a; do
    [ -f "$f" ] || continue
    echo "--- $(basename "$f") ---"
    ( ! command -v llvm-nm >/dev/null || llvm-nm -gU "$f" 2>/dev/null || true ) | grep -Ei 'MPSCNN|MPSImage|MetalContext|metal' | head -20 || true
  done
} > "$OUT_ROOT/pytorch-verify.txt"
cat "$OUT_ROOT/pytorch-verify.txt"
echo "PYTORCH_BUILD_OK"
