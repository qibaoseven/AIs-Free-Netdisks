#!/bin/bash
# Cross-compile ANEForge 0.5.0 native pieces (libane_e5rt_dispatch.dylib + 4 invokers) for iOS 17+ arm64.
# Requires an iOS clang++ wrapper via IOS_CXX (e.g. ios-native/toolchain/ios-clang++24 on Linux or xcrun clang++ on macOS).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IOS_CXX="${IOS_CXX:-$ROOT/ios-native/toolchain/ios-clang++24}"
SRC="${ANEFORGE_SRC:-$ROOT/ios-native/python-packages/aneforge}"
OUT="${ANEFORGE_OUT:-$ROOT/build-out/aneforge-ios}"
INC="$ROOT/ci/patches/aneforge-ios"
mkdir -p "$OUT/bin"
"$IOS_CXX" -O2 -Wall -Wextra -dynamiclib -fPIC -fobjc-arc -framework Foundation \
  -I "$SRC/_lib" "$SRC/_lib/ane_e5rt_dispatch.mm" -o "$OUT/libane_e5rt_dispatch.dylib"
for n in layer_invoker rank_invoker sdpa_invoker persistent_worker; do
  "$IOS_CXX" -O2 -fobjc-arc -std=gnu++17 -I "$INC" -framework Foundation -framework IOSurface \
    "$SRC/_invokers/$n.mm" -o "$OUT/bin/$n"
done
file "$OUT/libane_e5rt_dispatch.dylib" "$OUT"/bin/*
echo "ANEFORGE_IOS_BUILD_OK -> $OUT"
