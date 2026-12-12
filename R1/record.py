"""Write R1 results: one row per run in runs.csv, and one file of per-post predictions per run."""

import csv

from huggingface_hub import hf_hub_download

from data_and_model_repos import LABELS, PREDS_DIR, RUNS_CSV


def hub_revision(repo_id, filename, repo_type=None):
    """Version (commit id) of the downloaded file, read from its cache folder name. Works offline."""
    path = hf_hub_download(repo_id, filename, repo_type=repo_type)
    return path.split("/snapshots/")[1].split("/")[0]


def log_run(row, path=RUNS_CSV):
    """Add one row to runs.csv. Stops if the columns differ from the rows already there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
        assert header == list(row), f"columns differ from {path.name}: {header} vs {list(row)}"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def save_preds(run_id, labels, preds, n_tokens, times, folder=PREDS_DIR):
    """Per-post results of one run: for paired tests, error analysis and latency percentiles."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{run_id}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "label", "pred", "n_tokens", "latency_ms"])
        for i, (y, p, n, t) in enumerate(zip(labels, preds, n_tokens, times)):
            w.writerow([i, LABELS[y], LABELS[p], n, f"{t:.2f}"])
