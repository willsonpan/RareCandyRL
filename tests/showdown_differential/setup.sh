#!/usr/bin/env bash
# Download and build the pinned Pokemon Showdown commit used by the differential harness.
# Needs git-less network access to codeload.github.com and registry.npmjs.org, Node >= 22.
# The Docker image (Dockerfile next to this file) runs it with SHOWDOWN_DEST=/opt/pokemon-showdown.
# SHOWDOWN_COMMIT below is the single source of truth for the pinned version.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT="${SHOWDOWN_COMMIT:-3661ce40bf9001d185ce078b8920e12304204609}"
DEST="${SHOWDOWN_DEST:-$HERE/pokemon-showdown}"
WORK="$(dirname "$DEST")"
if [ ! -d "$DEST/dist/sim" ]; then
  mkdir -p "$WORK"
  rm -rf "$DEST" "$WORK/ps.tar.gz"
  curl -sSL -o "$WORK/ps.tar.gz" "https://codeload.github.com/smogon/pokemon-showdown/tar.gz/$COMMIT"
  tar xzf "$WORK/ps.tar.gz" -C "$WORK"
  mv "$WORK"/pokemon-showdown-"$COMMIT"* "$DEST"
  rm "$WORK/ps.tar.gz"
  echo "$COMMIT" > "$DEST/.showdown-commit"
  cd "$DEST"
  npm install --no-audit --no-fund esbuild ts-chacha20 preact preact-render-to-string sockjs
  node build || {
    # sandboxes that block install scripts: fetch esbuild's platform binary explicitly, then retry
    V="$(node -p "require('esbuild/package.json').version")"
    npm install --no-save --no-audit --no-fund "@esbuild/$(node -p 'process.platform + "-" + process.arch')@$V"
    node build
  }
fi
echo "Showdown $COMMIT ready in $DEST"
