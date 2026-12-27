#!/bin/bash
# Build Node.js 26.15.1 for iOS 17+ arm64 inside a GitHub Actions ubuntu runner.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/ci/lib.sh"
setup_toolchain

cp "$IOROOT/toolchain/libtool" "$CIENV/bin/libtool"
chmod +x "$CIENV/bin/libtool"

VER=26.15.1
NODE_DIR="$WORK/node-v$VER"
if [ ! -f "$NODE_DIR/configure.py" ]; then
  curl -fL --retry 5 -sS "https://nodejs.org/dist/v$VER/node-v$VER.tar.gz" -o "$WORK/node-v$VER.tar.gz"
  tar xzf "$WORK/node-v$VER.tar.gz" -C "$WORK"
  ( cd "$NODE_DIR" && patch -p1 < "$IOROOT/patches/node-v$VER-ios.patch" )
fi

export CC="$IOROOT/toolchain/ios-clang24"
export CXX="$IOROOT/toolchain/ios-clang++24"
export CC_target="$CC" CXX_target="$CXX" CC_host="$ROOT/ci/host-cc-group.sh" CXX_host="$ROOT/ci/host-cxx-group.sh"
export AR="$IOROOT/toolchain/ios-ar" RANLIB="$IOROOT/toolchain/ios-ranlib" LD="$CC"
export IPHONEOS_DEPLOYMENT_TARGET=17.0
export GYP_DEFINES="target_arch=arm64 host_arch=x64 host_os=linux target_os=ios v8_enable_turbofan=0 v8_enable_maglev=0 v8_enable_sparkplug=0 v8_enable_webassembly=0 v8_enable_lite_mode=1"
export JOBS="${JOBS:-4}"

cd "$NODE_DIR"
echo "=== configure Node $VER on $(uname -a) cpus=$(nproc) ==="
python3 configure.py \
  --dest-os=ios --dest-cpu=arm64 --with-intl=none --cross-compiling \
  --openssl-no-asm --v8-lite-mode --v8-disable-maglev --v8-options=--jitless \
  --without-node-code-cache --without-node-snapshot --ninja

# Keep cached objects valid across runs: the source tarball, iOS patch, and
# configure-generated headers are freshly written on every runner, but the
# cached out/Release objects already reflect the same contents. Give all
# non-output inputs an older timestamp so ninja only rebuilds the objects that
# are actually missing (e.g. crypto_context.cc) and links node.
find "$NODE_DIR" -path "$NODE_DIR/out" -prune -o -type f -exec touch -h -d '2025-01-01T00:00:00Z' {} +
find "$NODE_DIR/out/Release/gen" -type f -exec touch -h -d '2025-01-01T00:00:00Z' {} + 2>/dev/null || true

echo "=== ninja node target (-j$JOBS) ==="
ninja -C out/Release -j"$JOBS" node

OUT="$ROOT/build-out/node-dist"
rm -rf "$ROOT/build-out"
mkdir -p "$OUT/bin" "$OUT/lib" "$OUT/include/node/uv"

cp out/Release/node "$OUT/bin/node"
cp out/Release/obj/libnode.a "$OUT/lib/"
[ -f out/Release/obj/libnode_base.a ] && cp out/Release/obj/libnode_base.a "$OUT/lib/"
find out/Release/obj -name '*.a' -not -path 'out/Release/obj.host/*' -exec cp -n {} "$OUT/lib/" \;

cp src/*.h "$OUT/include/node/" 2>/dev/null || true
cp deps/v8/include/v8*.h "$OUT/include/node/" 2>/dev/null || true
cp deps/uv/include/uv.h "$OUT/include/node/" 2>/dev/null || true
cp deps/uv/include/*.h "$OUT/include/node/uv/" 2>/dev/null || true
cp deps/uv/include/uv/*.h "$OUT/include/node/uv/" 2>/dev/null || true
cp -r deps/openssl/openssl/include/openssl "$OUT/include/node/" 2>/dev/null || true
cp deps/zlib/zlib.h deps/zlib/zconf.h "$OUT/include/node/" 2>/dev/null || true

{
  echo "=== node executable ==="
  file out/Release/node
  ls -lh out/Release/node
  echo "=== static libraries ==="
  echo "count=$(find "$OUT/lib" -name '*.a' | wc -l)"
  ls -lh "$OUT/lib" | head -40
  echo "=== libnode.a ==="
  file out/Release/obj/libnode.a
  ls -lh out/Release/obj/libnode.a
  echo "=== version ==="
  (out/Release/node --version || true) 2>&1 | head -5
} > "$ROOT/build-out/node-verify.txt"
cat "$ROOT/build-out/node-verify.txt"
