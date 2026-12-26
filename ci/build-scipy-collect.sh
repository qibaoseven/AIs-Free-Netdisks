#!/bin/bash
# Build SciPy 1.18.1 for iOS 17+ arm64 inside a GitHub Actions ubuntu runner.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/ci/lib.sh"
setup_toolchain

VER=1.18.1
mkdir -p "$IOROOT"
rm -rf "$IOROOT/dist"
tar -xzf "$INPUTS/dist-python.tar.gz" -C "$IOROOT"
SITE="$IOROOT/dist/python/lib/python3.15/site-packages"
[ -d "$SITE/numpy" ] || { echo "numpy missing from dist-python.tar.gz" >&2; exit 1; }

VENV="$ROOT/venv-scipy"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" -q install --upgrade pip wheel
  "$VENV/bin/pip" -q install \
    'Cython==3.2.9' 'pybind11==3.0.4' 'meson==1.12.1' 'meson-python==0.22.1' \
    'ninja==1.13.2' 'packaging==26.4' 'pkgconfig' 'numpy==2.5.5'
fi

SCIPY_SRC="$WORK/scipy-$VER"
if [ ! -d "$SCIPY_SRC" ]; then
  mkdir -p "$WORK"
  curl -fL --retry 5 -sS "https://files.pythonhosted.org/packages/source/s/scipy/scipy-$VER.tar.gz" -o "$WORK/scipy-$VER.tar.gz"
  tar xzf "$WORK/scipy-$VER.tar.gz" -C "$WORK"
  ( cd "$SCIPY_SRC" && patch -p1 < "$IOROOT/patches/scipy-$VER-ios.patch" )
fi

# xcrun stub for Meson's macOS/iOS SDK version check
cat > "$CIENV/bin/xcrun" <<'XC'
#!/bin/sh
echo "26.5"
exit 0
XC
chmod +x "$CIENV/bin/xcrun"

# pkg-config descriptor for Apple Accelerate (new LAPACK ABI)
mkdir -p "$IOROOT/dist/lib/pkgconfig"
cat > "$IOROOT/dist/lib/pkgconfig/apple_accel.pc" <<PC
prefix=$IOROOT/dist
Name: apple_accel
Description: Apple Accelerate framework (BLAS/LAPACK via ACCELERATE_NEW_LAPACK)
Version: 26.5
Libs: -framework Accelerate
Cflags: -DACCELERATE_NEW_LAPACK
PC

STRIP="$(command -v llvm-strip || true)"
[ -n "$STRIP" ] || STRIP=/usr/lib/llvm-21/bin/llvm-strip
[ -x "$STRIP" ] || STRIP=/bin/true

CROSS="$WORK/ios-scipy-cross.ini"
cat > "$CROSS" <<CROSSEOF
# Meson cross file for SciPy $VER on iOS 17 arm64 (Accelerate, no Fortran)
[binaries]
c = '$IOROOT/toolchain/ios-clang24'
cpp = '$IOROOT/toolchain/ios-clang++24'
objc = '$IOROOT/toolchain/ios-clang24'
objcpp = '$IOROOT/toolchain/ios-clang++24'
ar = '$IOROOT/toolchain/ios-ar'
ranlib = '$IOROOT/toolchain/ios-ranlib'
strip = '$STRIP'
python = '$IOROOT/scripts/ios-python-shim/ios-python'
pkg-config = '/usr/bin/pkg-config'

[host_machine]
system = 'ios'
subsystem = 'ios'
cpu_family = 'aarch64'
cpu = 'arm64'
endian = 'little'

[properties]
needs_exe_wrapper = true
longdouble_format = 'IEEE_DOUBLE_LE'
numpy-include-dir = '$SITE/numpy/_core/include'

[built-in options]
c_args = ['-I$IOROOT/dist/python/include/python3.15']
cpp_args = ['-I$IOROOT/dist/python/include/python3.15']
c_link_args = ['-F$IOROOT/dist/python']
cpp_link_args = ['-F$IOROOT/dist/python']
CROSSEOF

export PATH="$VENV/bin:$CIENV/bin:$IOROOT/toolchain:$PATH"
export IOS_HOST_PYTHON="$VENV/bin/python"
export PKG_CONFIG_PATH="$IOROOT/dist/lib/pkgconfig:$SITE/numpy/_core/lib/pkgconfig:$VENV/lib/python3.14/site-packages/pybind11/share/pkgconfig:$VENV/lib/python3.13/site-packages/pybind11/share/pkgconfig"
export IPHONEOS_DEPLOYMENT_TARGET=17.0
export IPHONEOS_SDK_VERSION=26.5
export JOBS="${JOBS:-4}"
# Add pybind11 pkgconfig dir for whichever Python version the runner uses
for d in "$VENV"/lib/python*/site-packages/pybind11/share/pkgconfig; do
  [ -d "$d" ] && export PKG_CONFIG_PATH="$PKG_CONFIG_PATH:$d"
done

BUILD="$ROOT/build-scipy"
rm -rf "$BUILD"; mkdir -p "$BUILD"
echo "=== SciPy configure on $(uname -a) cpus=$(nproc) ==="
"$VENV/bin/python" -m mesonbuild.mesonmain setup "$SCIPY_SRC" "$BUILD" \
  --cross-file "$CROSS" \
  -Dbuildtype=release -Dblas=accelerate -Dlapack=accelerate \
  -D_without-fortran=true -Duse-pythran=false -Duse-system-libraries=auto \
  --prefix="$IOROOT/dist/python"
echo "=== ninja (-j$JOBS) ==="
ninja -C "$BUILD" -j"$JOBS"
"$VENV/bin/python" -m mesonbuild.mesonmain install -C "$BUILD" --no-rebuild --destdir /

echo "=== installed SciPy ==="
ls -ld "$SITE"/scipy*
SO_COUNT="$(find "$SITE/scipy" -name '*.so' | wc -l)"
echo "so_count=$SO_COUNT"
mkdir -p "$ROOT/build-out"
{
  echo "scipy version: $VER"
  echo "so_count=$SO_COUNT"
  echo "--- sample Mach-O ---"
  find "$SITE/scipy" -name '*.so' | sort | head -20 | while read -r f; do file "$f"; done
} > "$ROOT/build-out/scipy-verify.txt"
cat "$ROOT/build-out/scipy-verify.txt"
