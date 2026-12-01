#!/usr/bin/env bash
set -euo pipefail
TARGET='git@github.com:Manikrishneshwar/Non-additive-LoRA-analysis-.git'
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
command -v git >/dev/null || { echo 'git required' >&2; exit 1; }
command -v python3 >/dev/null || { echo 'python3 required' >&2; exit 1; }
git clone "$TARGET" "$WORK/repo"
cd "$WORK/repo"
[ "$(git branch --show-current)" = main ] || { echo 'Expected main branch' >&2; exit 1; }
# Copy only tracked research scaffold and docs; do not copy cache or transient output.
python3 - "$SRC" "$WORK/repo" <<'PY'
from pathlib import Path
import shutil, sys
src, dst = (Path(x) for x in sys.argv[1:])
folders = ['adapter_ops', 'hooks', 'scripts', 'configs', 'docs', 'slurm', 'tests']
files = ['README.md', 'requirements-dev.txt', 'SETUP_GITHUB.md', 'publish_to_github.sh']
for folder in folders:
    for item in (src / folder).rglob('*'):
        if not item.is_file() or '__pycache__' in item.parts or '.pytest_cache' in item.parts or item.suffix in {'.pyc', '.pyo'}:
            continue
        target = dst / item.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
for file in files:
    shutil.copy2(src / file, dst / file)
PY
# Retire precisely identified old AIME-era paths; no other user files are touched.
git rm -r --ignore-unmatch -- 'download_dataset.py' 'data/MathArena__aime_2025' 'Beyond_Additive_LoRA_Overleaf_REGENERATED.pdf' || true
# Extend rather than replace user-existing ignore configuration.
for pattern in 'third_party/compose-cl/' 'runs/' 'logs/' 'results/comparison.csv'; do
  grep -Fxq "$pattern" .gitignore 2>/dev/null || printf '\n%s\n' "$pattern" >> .gitignore
done
git add README.md requirements-dev.txt SETUP_GITHUB.md publish_to_github.sh .gitignore adapter_ops hooks scripts configs docs slurm tests
printf '\nStaged change summary:\n'
git diff --cached --stat
printf '\nGit status:\n'
git status --short
printf '\nPublish to %s? Type YES to confirm: ' "$TARGET"
read -r approval
[ "$approval" = YES ] || { echo 'Canceled; remote unchanged.'; exit 1; }
if git diff --cached --quiet; then
  echo 'No changes to commit.'
  exit 0
fi
git commit -m 'Set up ComposeCL non-additive LoRA continual learning research'
git push origin main
printf 'Published: https://github.com/Manikrishneshwar/Non-additive-LoRA-analysis-\n'
