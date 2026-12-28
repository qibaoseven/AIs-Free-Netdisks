#!/bin/bash
# Commit a result directory to a dedicated orphan branch using GitHub Actions token.
set -euo pipefail
BRANCH="$1"
SRC="$2"
TMP="$(mktemp -d)"
cp -a "$SRC"/. "$TMP"/
cd "$TMP"
git init -q
git checkout -q -b "$BRANCH"
git config user.name "ci-bot"
git config user.email "ci-bot@users.noreply.github.com"
git add -A
git commit -q -m "CI result: $BRANCH $(date -u +%FT%TZ)"
for attempt in 1 2 3 4 5; do
  if git push --force "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" "HEAD:refs/heads/${BRANCH}"; then
    echo "Pushed result to $BRANCH (attempt $attempt)"
    exit 0
  fi
  echo "push attempt $attempt failed, retrying in 5s..." >&2
  sleep 5
done
echo "ERROR: failed to push result to $BRANCH after retries" >&2
exit 1
