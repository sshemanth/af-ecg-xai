# results/

This directory is intentionally empty in the repository.

Every script in `scripts/` writes its output here: Markdown reports, label
tables, model checkpoints and evaluation locks. Those files are generated from
the source datasets, which are not redistributable, so they are not committed.

To populate it, run the pipeline in order from the project root:

```bash
python scripts/01_build_labels.py
python scripts/02_preprocess.py
# ... see the Pipeline section of the main README for the full order
```

Model weights (`results/*.pt`) are ignored by `.gitignore`. Evaluation locks
(`results/eval/LOCK_<dataset>.json`) are written once per model and dataset and
are the record that a held-out set was used only once — see the
"Evaluation discipline" section of the main README.

If you only want to check the reported numbers without re-running training,
the per-dataset reports named in the main README's results table are the
authoritative outputs.
