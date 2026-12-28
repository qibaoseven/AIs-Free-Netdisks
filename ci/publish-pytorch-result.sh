#!/bin/bash
# Publish PyTorch CI result (logs or split artifact) to an orphan branch.
# usage: publish-pytorch-result.sh <success|failure|cancelled|skipped> [log] [branch]
set -euo pipefail
OUTCOME="${1:-failure}"
LOG="${2:-pytorch-build.log}"
BRANCH="${3:-ci-output-pytorch}"
mkdir -p ci-out
if [ -f "$LOG" ]; then
  gzip -9 -c "$LOG" > ci-out/build.log.gz || true
  tail -300 "$LOG" > ci-out/tail.txt || true
fi
if [ -f host-deps.log ]; then cp host-deps.log ci-out/host-deps.log || true; fi
if [ "$OUTCOME" = "success" ] && [ -d build-out/pytorch-dist ]; then
  cp build-out/pytorch-verify.txt ci-out/ 2>/dev/null || true
  tar -C build-out -czf ci-out/pytorch-ios-arm64-metal.tar.gz pytorch-dist
  python3 - <<'PY'
import os
src = 'ci-out/pytorch-ios-arm64-metal.tar.gz'
size = os.path.getsize(src)
chunk = 85 * 1024 * 1024
with open(src, 'rb') as f:
    i = 0
    while True:
        b = f.read(chunk)
        if not b:
            break
        open(f'{src}.part-{i:02d}', 'wb').write(b)
        i += 1
os.remove(src)
print('split into', i, 'parts, total', size)
PY
  echo PASS > ci-out/status.txt
else
  echo FAIL > ci-out/status.txt
  if [ -f ci-out/tail.txt ]; then
    python3 - <<'PY2' || true
import pathlib
lines = pathlib.Path('ci-out/tail.txt').read_text(errors='replace').splitlines()
msg = ' | '.join(l.strip() for l in lines[-12:] if l.strip())
print('::error title=PyTorch build failed tail::' + msg[:1500])
PY2
  fi
fi
ls -lh ci-out/* > ci-out/listing.txt || true
bash ci/push-result.sh "$BRANCH" ci-out
