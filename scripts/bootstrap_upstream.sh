#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$ROOT/third_party/compose-cl"
REV="6139ba35d8fe14a21a0a7ec8ebfa15e0ddd3df30"
mkdir -p "$ROOT/third_party"
if [[ ! -d "$UPSTREAM/.git" ]]; then
  git clone https://github.com/cozheyuanzhangde/compose-cl.git "$UPSTREAM"
fi
git -C "$UPSTREAM" fetch origin "$REV"
git -C "$UPSTREAM" checkout --detach "$REV"
printf 'Pinned ComposeCL at %s\n' "$(git -C "$UPSTREAM" rev-parse HEAD)"
echo 'Next: python -m pip install -r third_party/compose-cl/requirements.txt'
