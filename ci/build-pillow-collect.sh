#!/bin/bash
# Build Pillow 13.0.0 (+ libjpeg-turbo 3.1.2) for iOS 17+ arm64 inside a GitHub Actions ubuntu runner.
# Output: build-out/pillow/PIL/*.cpython-315-iphoneos.so + pure python PIL/  -> ci-out/pillow.tar.gz
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/ci/lib.sh"
setup_toolchain

PILLOW_VER=13.0.0
JPEG_VER=3.1.2
mkdir -p "$IOROOT/dist"
if [ ! -d "$IOROOT/dist/python/lib/python3.15" ]; then
  rm -rf "$IOROOT/dist/python"
  tar -xzf "$INPUTS/dist-python.tar.gz" -C "$IOROOT/dist"
  if [ -d "$IOROOT/dist/dist/python" ]; then
    mv "$IOROOT/dist/dist/python" "$IOROOT/dist/python"; rm -rf "$IOROOT/dist/dist"
  fi
fi
[ -f "$IOROOT/dist/python/lib/python3.15/_sysconfigdata__ios_arm64-iphoneos.py" ] || { echo "target python dist missing"; exit 1; }

VENV="$ROOT/venv-pillow"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" -q install --upgrade pip wheel setuptools
  "$VENV/bin/pip" -q install 'pybind11==3.1.0' 'setuptools>=75'
fi

# 1) libjpeg-turbo static for iOS
JPEG_SRC="$WORK/libjpeg-turbo-$JPEG_VER"
if [ ! -d "$JPEG_SRC" ]; then
  mkdir -p "$WORK"
  curl -fL --retry 5 -sS "https://codeload.github.com/libjpeg-turbo/libjpeg-turbo/tar.gz/refs/tags/$JPEG_VER" -o "$WORK/jpeg.tar.gz"
  tar xzf "$WORK/jpeg.tar.gz" -C "$WORK"
fi
JPEG_PREFIX="$IOROOT/dist/jpeg-turbo"
export IOS_SDK IOS_CLANG24 IOS_CLANG24XX IOS_LD IOS_MIN_OS IOS_SDK_VERSION
export IOS_SWIFT_TC="$CIENV/clang24"
export IOS_TOOLCHAIN_LIB="$IOROOT/toolchain/lib"
export IOS_REAL_CLANG="$IOS_CLANG24"
rm -rf "$WORK/jpeg-build"
command -v cmake >/dev/null || echo "cmake not found" >&2
cmake -G Ninja -S "$JPEG_SRC" -B "$WORK/jpeg-build" \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_SYSTEM_PROCESSOR=arm64 -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$IOS_MIN_OS" -DCMAKE_OSX_SYSROOT="$IOS_SDK" \
  -DCMAKE_C_COMPILER="$IOROOT/toolchain/ios-clang24" \
  -DCMAKE_C_COMPILER_WORKS=TRUE -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_TURBOJPEG=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF \
  -DWITH_12BIT=OFF -DWITH_SIMD=OFF -DCMAKE_INSTALL_PREFIX="$JPEG_PREFIX" >/dev/null
ninja -C "$WORK/jpeg-build" -j4
cmake --install "$WORK/jpeg-build" >/dev/null
ls -lh "$JPEG_PREFIX/lib/libjpeg.a"

# 2) Pillow 13.0.0 source + cross patch
PIL_SRC="$WORK/pillow-$PILLOW_VER"
if [ ! -d "$PIL_SRC" ]; then
  curl -fL --retry 5 -sS "https://files.pythonhosted.org/packages/source/p/pillow/pillow-$PILLOW_VER.tar.gz" -o "$WORK/pillow.tar.gz"
  tar xzf "$WORK/pillow.tar.gz" -C "$WORK"
  ( cd "$PIL_SRC" && patch -p1 < "$ROOT/ci/patches/pillow-$PILLOW_VER-ios-cross.patch" )
fi

# 交叉编译包装：过滤宿主 /usr/include、/usr/lib；宿主 subprocess 在 shim 下仍可用
cat > "$CIENV/bin/ios-cc" <<'CC'
#!/bin/bash
REAL="${IOS_CC_REAL:?}"
args=()
for a in "$@"; do
  case "$a" in
    -I/usr/include|-I/usr/local/include|-L/usr/lib|-L/usr/local/lib|-I/usr/include/*|-I/usr/local/include/*) ;;
    *) args+=("$a") ;;
  esac
done
exec "$REAL" "${args[@]}"
CC
chmod +x "$CIENV/bin/ios-cc"
cat > "$WORK/run_setup.py" <<'PY'
import os, sys, runpy
_real = sys.platform
sys.platform = "linux"
import subprocess
sys.platform = _real
_orig = subprocess.Popen._execute_child
def _patched(self, *a, **k):
    old = sys.platform
    sys.platform = "darwin"
    try:
        return _orig(self, *a, **k)
    finally:
        sys.platform = old
subprocess.Popen._execute_child = _patched
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
PY

export IOS_TARGET_PYTHON=1
export PYTHONPATH="$IOROOT/scripts/ios-python-shim"
export IOS_HOST_PYTHON="$VENV/bin/python"
export PATH="$CIENV/bin:$IOROOT/toolchain:$PATH"
export IOS_CC_REAL="$IOROOT/toolchain/ios-clang24"
export CC="$CIENV/bin/ios-cc" CXX="$CIENV/bin/ios-cc"
# target sysconfig may bake a local-only llvm-ar path; use host binutils ar for Mach-O archives
export AR=ar RANLIB=ranlib
export LDSHARED="$CIENV/bin/ios-cc -dynamiclib -F$IOROOT/dist/python -framework Python"
export JPEG_ROOT="$JPEG_PREFIX" ZLIB_ROOT="$IOS_SDK/usr"
export CFLAGS="-O2 -I$JPEG_PREFIX/include -I$IOS_SDK/usr/include"
export LDFLAGS="-L$JPEG_PREFIX/lib -L$IOS_SDK/usr/lib"

cd "$PIL_SRC"
rm -rf build
"$VENV/bin/python" "$WORK/run_setup.py" setup.py build_clib
"$VENV/bin/python" "$WORK/run_setup.py" setup.py build_ext \
  --disable-freetype --disable-webp --disable-avif --disable-xcb --disable-lcms \
  --disable-tiff --disable-jpeg2000 --disable-imagequant

# build/ dir cache-tag follows the host Python (e.g. cpython-314 on the CI
# runner) whereas the extension suffix is always cpython-315-iphoneos.so.
BUILT="$(ls -d "$PIL_SRC"/build/lib.ios-*/PIL 2>/dev/null | head -n1)"
[ -n "$BUILT" ] && [ -d "$BUILT" ] || { echo "Pillow build output dir not found"; ls -la "$PIL_SRC/build" || true; exit 1; }
OUT="$ROOT/build-out/pillow"
rm -rf "$OUT"; mkdir -p "$OUT"
cp -R "$PIL_SRC/src/PIL" "$OUT/PIL"
cp "$BUILT"/*.so "$OUT/PIL/"
rm -f "$OUT/PIL/_imagingtk.cpython-315-iphoneos.so"
find "$OUT" -name '__pycache__' -type d -prune -exec rm -rf {} + || true
echo "=== Pillow built ==="
ls -lh "$OUT/PIL"/*.so
mkdir -p "$ROOT/build-out"
{
  echo "pillow=$PILLOW_VER libjpeg-turbo=$JPEG_VER"
  for f in "$OUT/PIL"/*.so; do file "$f"; done
  "$IOS_CLANG24" --version | head -1
} > "$ROOT/build-out/pillow-verify.txt" 2>&1 || true
cat "$ROOT/build-out/pillow-verify.txt"
mkdir -p "$ROOT/ci-out"
tar -czf "$ROOT/ci-out/pillow.tar.gz" -C "$ROOT/build-out/pillow" PIL
cp "$ROOT/build-out/pillow-verify.txt" "$ROOT/ci-out/" || true
echo DONE
