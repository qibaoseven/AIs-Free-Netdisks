#!/bin/bash
# Build psutil 7.1.3 native extension (_psutil_osx) for iOS 17+ arm64 on GitHub Actions ubuntu.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/ci/lib.sh"
setup_toolchain
VER=7.1.3
mkdir -p "$IOROOT/dist"
if [ ! -d "$IOROOT/dist/python/lib/python3.15" ]; then
  rm -rf "$IOROOT/dist/python"
  tar -xzf "$INPUTS/dist-python.tar.gz" -C "$IOROOT/dist"
  if [ -d "$IOROOT/dist/dist/python" ]; then mv "$IOROOT/dist/dist/python" "$IOROOT/dist/python"; rm -rf "$IOROOT/dist/dist"; fi
fi
VENV="$ROOT/venv-psutil"
if [ ! -x "$VENV/bin/python" ]; then python3 -m venv "$VENV"; "$VENV/bin/pip" -q install --upgrade pip wheel setuptools; fi

SRC="$WORK/psutil-$VER"
if [ ! -d "$SRC" ]; then
  mkdir -p "$WORK"
  curl -fL --retry 5 -sS "https://files.pythonhosted.org/packages/source/p/psutil/psutil-$VER.tar.gz" -o "$WORK/psutil.tar.gz"
  tar xzf "$WORK/psutil.tar.gz" -C "$WORK"
  ( cd "$SRC" && patch -p1 < "$ROOT/ci/patches/psutil-$VER-ios.patch" )
fi
SHIM="$ROOT/ci/patches/psutil-shim/include"
[ -d "$SHIM" ] || { echo "psutil shim headers missing"; exit 1; }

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
import sys, runpy
_real = sys.platform
sys.platform = "linux"
import subprocess
sys.platform = _real
_orig = subprocess.Popen._execute_child
def _patched(self, *a, **k):
    old = sys.platform
    sys.platform = "darwin"
    try: return _orig(self, *a, **k)
    finally: sys.platform = old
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
export LDSHARED="$CIENV/bin/ios-cc -dynamiclib -F$IOROOT/dist/python -framework Python"
export CFLAGS="-O2 -DPSUTIL_IOS=1 -I$SHIM -I$IOS_SDK/usr/include"
export LDFLAGS="-L$IOS_SDK/usr/lib"

cd "$SRC"
rm -rf build psutil/*.so
"$VENV/bin/python" "$WORK/run_setup.py" setup.py build_ext --inplace
SO="$(ls psutil/_psutil_osx*.so | head -n1)"
OUT="$ROOT/build-out/psutil"
rm -rf "$OUT"; mkdir -p "$OUT/psutil"
cp -R psutil/*.py "$OUT/psutil/"
# 统一为 CPython iOS 标准扩展后缀，确保 importlib 能发现
cp "$SO" "$OUT/psutil/_psutil_osx.cpython-315-iphoneos.so"
find "$OUT" -name '__pycache__' -type d -prune -exec rm -rf {} + || true
ls -lh "$OUT/psutil/_psutil_osx.cpython-315-iphoneos.so"
{
  echo "psutil=$VER"; file "$OUT/psutil/_psutil_osx.cpython-315-iphoneos.so"
  "$IOS_CLANG24" --version | head -1
} > "$ROOT/build-out/psutil-verify.txt" 2>&1 || true
cat "$ROOT/build-out/psutil-verify.txt"
mkdir -p "$ROOT/ci-out"
tar -czf "$ROOT/ci-out/psutil.tar.gz" -C "$ROOT/build-out/psutil" psutil
cp "$ROOT/build-out/psutil-verify.txt" "$ROOT/ci-out/" || true
echo DONE
