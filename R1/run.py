"""R1: run the thesis classifier at one precision on the test split, and log the results.

python3 R1/run.py --quant fp32
python3 R1/run.py --quant int8
python3 R1/run.py --quant int8-emb
python3 R1/run.py --quant int8 --limit 50     # smoke test on the first 50 posts

"""

import argparse
import gc
import platform
from datetime import datetime, timezone

import numpy as np
import torch
import transformers

from data_and_model_repos import (
    BATCH_SIZE,
    DATASET_FILE,
    DATASET_REPO,
    FINETUNED_MODEL_FILE,
    HARDWARE,
    MODEL_REPO,
    QUANT_METHODS,
    SEED,
    SEQ_LEN,
    SPLIT,
    THREADS,
)
from loader import add_label_ids, encode, load_model, load_split, load_tokenizer
from measure import model_size_mb, peak_ram_mb, predict, print_scores, rss_mb, scores
from progress import ORANGE, progress
from quantize import quantize
from record import hub_revision, log_run, save_preds


def run(quant, limit=None):
    """One full R1 run. Returns the predictions (and logs nothing when limit is set)."""
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)

    # data: the test split
    df = add_label_ids(load_split(SPLIT))
    if limit:
        df = df.head(limit)
    tok = load_tokenizer()
    encoded = [
        encode(tok, text) for text in progress(list(df["content"]), "encode", ORANGE)
    ]
    labels = df["label_id"].to_numpy()

    # model: load, quantize, measure memory and size
    gc.collect()
    ram_base = rss_mb()  # before the model: Python, torch and the data
    model = quantize(load_model(), quant)  # the fp32 model is freed after this line
    gc.collect()
    ram_ready = rss_mb()
    size = model_size_mb(model)

    # predict every post, one at a time, timed
    preds, times = predict(model, encoded)
    s = scores(labels, preds)
    peak = peak_ram_mb()

    print_scores(labels, preds, s)
    print(f"size on disk    {size} MB")
    print(
        f"RAM base {ram_base} MB   after load {ram_ready} MB   model share {ram_ready - ram_base:.1f} MB"
    )
    print(f"peak RAM (incl. loading) {peak} MB")
    print(
        f"latency/post    median {np.median(times):.1f} ms    p90 {np.percentile(times, 90):.1f} ms"
    )

    if limit:
        print("(smoke test, not logged)")
        return preds

    run_id = f"r1-{quant}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    save_preds(run_id, labels, preds, [n for _, _, n in encoded], times)
    # same columns, in the same order, as the runs already in runs.csv
    log_run(
        {
            "run_id": run_id,
            "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "experiment": "R1",
            "model": f"{MODEL_REPO}/{FINETUNED_MODEL_FILE}",
            "model_revision": hub_revision(MODEL_REPO, FINETUNED_MODEL_FILE),
            "dataset": DATASET_REPO,
            "dataset_revision": hub_revision(
                DATASET_REPO, DATASET_FILE.format(split=SPLIT), "dataset"
            ),
            "split": SPLIT,
            "n": len(labels),
            "quant": quant,
            "accuracy": round(s["accuracy"], 4),
            "weighted_f1": round(s["weighted_f1"], 4),
            "macro_f1": round(s["macro_f1"], 4),
            "size_mb": size,
            "ram_base_mb": ram_base,
            "ram_ready_mb": ram_ready,
            "peak_ram_mb": peak,
            "latency_median_ms": round(float(np.median(times)), 2),
            "latency_p90_ms": round(float(np.percentile(times, 90)), 2),
            "batch_size": BATCH_SIZE,
            "seq_len": SEQ_LEN,
            "threads": THREADS,
            "hardware": HARDWARE,
            "software": f"python {platform.python_version()}, torch {torch.__version__}, "
            f"transformers {transformers.__version__}",
            "seed": SEED,
        }
    )
    print("logged", run_id)
    return preds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=QUANT_METHODS, default="fp32")
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="smoke test on the first N posts; not logged",
    )
    args = ap.parse_args()
    run(args.quant, args.limit)
