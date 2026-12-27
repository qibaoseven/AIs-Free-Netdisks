#!/bin/bash
# Build PyTorch v2.8.0 for iOS arm64 with the iOS Metal (Metal Performance Shaders / MPSCNN) backend.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$ROOT/work}"
PVDIR="${PYTORCH_DIR:-$WORK/pytorch}"
VER="${PYTORCH_VER:-v2.8.0}"
PATCH="$ROOT/ci/patches/pytorch-$VER-ios.patch"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
mkdir -p "$WORK"

# Make sure Homebrew-provided build tools are on PATH (macOS runners vary).
if command -v brew >/dev/null 2>&1; then
  export PATH="$(brew --prefix 2>/dev/null)/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
fi
for p in "$(command -v brew >/dev/null 2>&1 && brew --prefix ninja 2>/dev/null || true)/bin"; do
  [ -d "$p" ] && export PATH="$p:$PATH"
done
echo "ninja: $(command -v ninja || echo NOT_FOUND)"
if ! command -v ninja >/dev/null 2>&1; then
  brew install ninja || true
  [ -x "$(brew --prefix 2>/dev/null)/bin/ninja" ] && export PATH="$(brew --prefix)/bin:$PATH"
fi
command -v ninja || { echo "ERROR: ninja not found on PATH=$PATH" >&2; exit 1; }

echo "=== host ==="
sw_vers || true
xcodebuild -version || true
cmake --version | head -1
python3 --version

if [ ! -d "$PVDIR/.git" ]; then
  echo "=== clone PyTorch $VER ==="
  git clone --depth 1 --branch "$VER" https://github.com/pytorch/pytorch.git "$PVDIR"
fi
git config --global --add safe.directory "$PVDIR" >/dev/null 2>&1 || true
cd "$PVDIR"
echo "=== reset source to $VER ==="
git reset --hard -q "$VER"
if [ -f "$PATCH" ]; then
  echo "=== apply $PATCH ==="
  git apply --whitespace=nowarn "$PATCH"
fi

if [ ! -f third_party/fmt/CMakeLists.txt ] || [ ! -f third_party/pybind11/CMakeLists.txt ]; then
  echo "=== init submodules ==="
  git submodule sync --recursive
  if ! git submodule update --init --recursive --jobs 4 --depth 1; then
    echo "shallow submodule update failed, retrying full"
    git submodule update --init --recursive --jobs 4
  fi
fi
# Eigen is NOT a git submodule in PyTorch v2.8.0; its tools/optional_submodules.py checks out tag 3.4.0.
if [ ! -f third_party/eigen/blas/single.cpp ]; then
  echo "=== checkout Eigen $(cat third_party/eigen_pin.txt) ==="
  rm -rf third_party/eigen
  git clone --depth 1 --branch "$(cat third_party/eigen_pin.txt)" https://gitlab.com/libeigen/eigen.git third_party/eigen
fi
[ -f third_party/eigen/blas/single.cpp ] || { echo "ERROR: Eigen checkout incomplete" >&2; exit 1; }

export IOS_PLATFORM=OS
export IOS_ARCH=arm64
export IOS_DEPLOYMENT_TARGET=17.0
export USE_PYTORCH_METAL=1
export BUILD_LITE_INTERPRETER="${BUILD_LITE_INTERPRETER:-1}"
export TRACING_BASED="${TRACING_BASED:-0}"
export USE_LIGHTWEIGHT_DISPATCH="${USE_LIGHTWEIGHT_DISPATCH:-0}"

if [ "$BUILD_LITE_INTERPRETER" = "0" ]; then LITE=OFF; else LITE=ON; fi
if [ "$TRACING_BASED" = "1" ]; then TRACING=ON; else TRACING=OFF; fi
if [ "$USE_LIGHTWEIGHT_DISPATCH" = "1" ]; then LWD=ON; else LWD=OFF; fi

BUILD_ROOT="${BUILD_ROOT:-$PVDIR/build_ios}"
INSTALL_PREFIX="$BUILD_ROOT/install"
mkdir -p "$BUILD_ROOT"
if [ -f "$BUILD_ROOT/CMakeCache.txt" ] && { ! grep -q 'CMAKE_GENERATOR:INTERNAL=Ninja' "$BUILD_ROOT/CMakeCache.txt" || ! grep -q '^CMAKE_OBJC_COMPILER:[A-Z]*=/' "$BUILD_ROOT/CMakeCache.txt"; }; then
  echo "=== reset build dir for clean ObjC/Ninja configure ==="
  rm -rf "$BUILD_ROOT/CMakeFiles" "$BUILD_ROOT/CMakeCache.txt"
fi
cd "$BUILD_ROOT"

echo "=== cmake configure PyTorch $VER iOS arm64 (Metal ON, LITE=$LITE, JOBS=$JOBS) ==="
cmake -G Ninja -DCMAKE_MAKE_PROGRAM="$(command -v ninja)" "$PVDIR" \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_TOOLCHAIN_FILE="$PVDIR/cmake/iOS.cmake" \
  -DCMAKE_OBJC_COMPILER="$(xcrun --find clang)" \
  -DCMAKE_OBJCXX_COMPILER="$(xcrun --find clang++)" \
  -DIOS_PLATFORM=OS \
  -DIOS_ARCH=arm64 \
  -DIOS_DEPLOYMENT_TARGET=17.0 \
  -DPython_EXECUTABLE="$(command -v python3)" \
  -DPython3_EXECUTABLE="$(command -v python3)" \
  -DBUILD_CUSTOM_PROTOBUF=OFF \
  -DBUILD_LITE_INTERPRETER="$LITE" \
  -DTRACING_BASED="$TRACING" \
  -DUSE_LIGHTWEIGHT_DISPATCH="$LWD" \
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

echo "=== build (-j$JOBS) ==="
cmake --build . --target install --parallel "$JOBS"

echo "=== package output ==="
OUT_ROOT="$ROOT/build-out"
OUT="$OUT_ROOT/pytorch-dist"
rm -rf "$OUT_ROOT/pytorch-dist"
mkdir -p "$OUT_ROOT"
cp -a "$INSTALL_PREFIX" "$OUT"

{
  echo "=== PyTorch iOS arm64 Metal build ==="
  echo "version=$VER lite=$LITE tracing=$TRACING metal=$USE_PYTORCH_METAL"
  echo "=== installed files ==="
  find "$OUT" -maxdepth 3 -type f -exec ls -lh {} \; | head -80
  echo "=== static libraries ==="
  find "$OUT/lib" -maxdepth 1 -type f -name '*.a' -exec file {} \; 2>/dev/null || true
  echo "=== lipo ==="
  for f in "$OUT"/lib/*.a; do [ -f "$f" ] && echo "--- $(basename "$f") ---" && lipo -info "$f" 2>&1 || true; done
  echo "=== Metal symbols (libtorch.a / libtorch_cpu.a) ==="
  for f in "$OUT"/lib/libtorch*.a; do
    [ -f "$f" ] || continue
    echo "--- $(basename "$f") ---"
    nm -gU "$f" 2>/dev/null | grep -Ei 'metal|MPSCNN|MPSImage|MPS"'"'"'s' | head -20 || true
  done
} > "$OUT_ROOT/pytorch-verify.txt"
cat "$OUT_ROOT/pytorch-verify.txt"
echo "PYTORCH_BUILD_OK"
