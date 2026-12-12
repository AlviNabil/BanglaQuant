"""What R1 measures: predictions with per-post latency, accuracy scores, size on disk and memory."""

import os
import resource
import time

import numpy as np
import psutil
import torch
from sklearn import metrics

from data_and_model_repos import LABELS, TMP_MODEL, WARMUP
from progress import PINK, progress

# XLM-RoBERTa's test results in the thesis paper (Nabil et al., IEEE EICT 2023), for comparison
PAPER = {
    "accuracy": 0.9538,
    "weighted_precision": 0.9522,
    "weighted_recall": 0.9538,
    "weighted_f1": 0.9525,
}


# ---------------- predictions and latency ----------------


def predict(model, encoded, warmup=WARMUP):
    """Predict one post at a time (batch size 1). Returns predicted ids and milliseconds per post.

    The first `warmup` posts run once untimed, so one-time setup is not counted (Q6).
    Then every post is run and timed.
    """
    preds, times = [], []
    with torch.inference_mode():
        for ids, mask, _ in encoded[:warmup]:
            model(
                ids[None], mask[None]
            )  # [None] adds the batch dimension: (100,) -> (1, 100)
        # the bar updates between posts
        for ids, mask, _ in progress(encoded, "predict", PINK):
            t0 = time.perf_counter()
            logits = model(ids[None], mask[None])
            times.append((time.perf_counter() - t0) * 1000)
            preds.append(int(logits.argmax(-1)))
    return np.array(preds), np.array(times)


# ---------------- accuracy ----------------


def scores(labels, preds):
    """Accuracy, weighted precision/recall/F1 and macro F1."""
    p_w, r_w, f1_w, _ = metrics.precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {
        "accuracy": metrics.accuracy_score(labels, preds),
        "weighted_precision": p_w,
        "weighted_recall": r_w,  # equals accuracy, by definition
        "weighted_f1": f1_w,
        "macro_f1": metrics.f1_score(labels, preds, average="macro", zero_division=0),
    }


def print_scores(labels, preds, s):
    print(f"accuracy   {s['accuracy']:.4f}   (paper {PAPER['accuracy']})")
    print(
        f"weighted   P {s['weighted_precision']:.4f}  R {s['weighted_recall']:.4f}  F1 {s['weighted_f1']:.4f}"
        f"   (paper {PAPER['weighted_precision']} / {PAPER['weighted_recall']} / {PAPER['weighted_f1']})"
    )
    print(f"macro F1   {s['macro_f1']:.4f}")
    print(
        metrics.classification_report(
            labels,
            preds,
            labels=range(len(LABELS)),
            target_names=LABELS,
            digits=4,
            zero_division=0,
        )
    )


# ---------------- size and memory ----------------


def mb(n_bytes):
    """Bytes -> MB."""
    return round(n_bytes / 2**20, 1)


def rss_mb():
    """Memory the process holds right now."""
    return mb(psutil.Process().memory_info().rss)


def peak_ram_mb():
    """Most memory the process has held since it started d."""
    return mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def model_size_mb(model, path=TMP_MODEL):
    """Size on disk: save the weights, measure the file, delete it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    size = mb(os.path.getsize(path))
    os.remove(path)
    return size
