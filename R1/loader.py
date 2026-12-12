import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import XLMRobertaConfig, XLMRobertaTokenizer

from data_and_model_repos import (
    DATASET_FILE,
    DATASET_REPO,
    FINETUNED_MODEL_FILE,
    LABEL_TO_ID,
    LABELS,
    MODEL_REPO,
    PAD_ID,
    SEQ_LEN,
    SPLIT,
    XLM_ROBERTA_BACKBONE_MODEL,
)
from thesis_model import TextRoBERTa

# The one entry in the checkpoint the model does not need: position ids 0..513, which
# newer transformers versions compute instead of storing.
EXPECTED_LEFTOVER = {"bert.roberta.embeddings.position_ids"}


# ---------------- data ----------------


def load_split(split=SPLIT):
    """One split of the thesis dataset as a table with columns content (the post) and label (class name)."""
    path = hf_hub_download(
        DATASET_REPO, DATASET_FILE.format(split=split), repo_type="dataset"
    )
    return pd.read_csv(path)


def add_label_ids(df):
    """Add label_id: each class name as the number the model outputs (accident = 0 ... weather = 8)."""
    df = df.copy()
    df["label_id"] = df["label"].map(LABEL_TO_ID)
    assert df["label_id"].notna().all(), "a label in the data is missing from LABELS"
    return df


# ---------------- tokenizer ----------------


def load_tokenizer():
    """The original XLM-R tokenizer. The thesis did not change the vocabulary."""
    return XLMRobertaTokenizer.from_pretrained(XLM_ROBERTA_BACKBONE_MODEL)


def encode(tokenizer, text, seq_len=SEQ_LEN):
    """Thesis encoding (bert_dataset.py): <s> + pieces + </s>, padded or cut to seq_len tokens.
    Tried to keep it similar to my thesis code.

    Returns input_ids [seq_len], attention_mask [seq_len] (1 = real token, 0 = <pad>),
    and n_tokens, the length before padding or cutting.
    """
    tokens = ["<s>"] + tokenizer.tokenize(text) + ["</s>"]
    n_tokens = len(tokens)
    if n_tokens < seq_len:
        tokens = tokens + ["<pad>"] * (seq_len - n_tokens)
    else:
        tokens = tokens[: seq_len - 1] + [
            "</s>"
        ]  # cut, but keep </s> as the last token
    ids = torch.tensor(tokenizer.convert_tokens_to_ids(tokens))
    mask = (ids != PAD_ID).long()
    return ids, mask, n_tokens


# ---------------- model ----------------


def load_checkpoint():
    """The thesis weights file: an ordered dict of weight name -> tensor. This loads our trained model's weights."""
    path = hf_hub_download(MODEL_REPO, FINETUNED_MODEL_FILE)
    return torch.load(path, map_location="cpu", weights_only=True)


def build_model():
    """The thesis model's shape, from XLM-R's config (layer sizes only). Its weights are random."""
    config = XLMRobertaConfig.from_pretrained(XLM_ROBERTA_BACKBONE_MODEL)
    return TextRoBERTa(config, num_class=len(LABELS))


def load_weights(model, state):
    """Copy the thesis weights into the model. Stops if any weight is missing."""
    result = model.load_state_dict(state, strict=False)
    assert (
        not result.missing_keys
    ), f"weights missing from the checkpoint: {result.missing_keys}"
    assert (
        set(result.unexpected_keys) <= EXPECTED_LEFTOVER
    ), f"unknown entries: {result.unexpected_keys}"
    return result


def load_model(state=None):
    """Build the model, copy our finetuned weights in, switch dropout off. Ready to predict."""
    model = build_model()
    load_weights(model, state if state is not None else load_checkpoint())
    return model.eval()
