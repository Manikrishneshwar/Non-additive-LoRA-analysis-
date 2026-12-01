# Publish this ComposeCL project to GitHub

Target: `git@github.com:Manikrishneshwar/Non-additive-LoRA-analysis-.git`

The connected GitHub integration was able to read the target repository but returned HTTP 403 for both tree creation and a single-file write. **This package has not been uploaded or committed to GitHub.**

## One-command publish from a workstation with your GitHub SSH access

From the directory containing this README and `publish_to_github.sh`:

```bash
bash publish_to_github.sh
```

The script will clone the existing repository, preserve its existing `.gitignore` and other unrelated files, copy these ComposeCL source files into the clone, remove *only* the three known legacy AIME-era paths (`download_dataset.py`, `data/MathArena__aime_2025`, and `Beyond_Additive_LoRA_Overleaf_REGENERATED.pdf`), and make one commit on `main`. It shows a `git status` and asks for approval before pushing. Review the staged changes before confirming.

If you prefer to execute manually:

```bash
git clone git@github.com:Manikrishneshwar/Non-additive-LoRA-analysis-.git
cd Non-additive-LoRA-analysis-
# Copy all files from the extracted ComposeCL package into this directory,
# except publish_to_github.sh (only needed on the workstation).
git rm -r --ignore-unmatch download_dataset.py data/MathArena__aime_2025 Beyond_Additive_LoRA_Overleaf_REGENERATED.pdf
git add -A
git diff --cached --stat
git commit -m "Set up ComposeCL non-additive LoRA research"
git push origin main
```

## After pushing

```bash
bash scripts/bootstrap_upstream.sh
python -m pip install -r third_party/compose-cl/requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/run_experiment.py --dataset symbol_qa --method vanilla --operator additive --rank 8 --n-tasks 10 --dry-run
```

`third_party/compose-cl` is intentionally downloaded separately at a pinned commit and is excluded from Git. Custom PEFT adapter integration remains experimental and must pass GPU smoke tests.
