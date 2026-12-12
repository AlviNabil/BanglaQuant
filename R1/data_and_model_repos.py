from pathlib import Path

# The thesis dataset: Bangla emergency posts, 9 classes, split into train/validation/test. (Hosted on HuggingFace)
DATASET_REPO = "NightRaven/bangla-emergency-posts"
DATASET_FILE = "data/{split}.csv"  # (split="train/test/validation")

# The thesis model: our fine-tuned XLM-RoBERTa weights (Nabil et al., IEEE EICT 2023). (Hosted on HuggingFace)
MODEL_REPO = "NightRaven/bangla-emergency-post-classification"
FINETUNED_MODEL_FILE = "Transformer/XLM-RoBERTa/social-media_weights.pt"

# The base model the thesis fine-tuned. We take only its tokenizer and its config
# (layer sizes) from here; the weights come from FINETUNED_MODEL_FILE above.
XLM_ROBERTA_BACKBONE_MODEL = "FacebookAI/xlm-roberta-base"

# ---------------- dataset ----------------

# The 9 classes, in the order the thesis model's output layer uses them
# (output 0 = accident, output 1 = blood, ...). Changing the order breaks the model.
LABELS = [
    "accident",
    "blood",
    "crime",
    "fire",
    "natural_disaster",
    "pandemic",
    "suicide",
    "war",
    "weather",
]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

SPLIT = "test"  # We will only be checking the test split after quantization

# ---------------- Model Configuration(Hyperparameters) ----------------
# ---------------- input encoding (same as the thesis's bert_dataset.py) ----------------

SEQ_LEN = 100  # every post becomes exactly 100 tokens: longer posts are cut, shorter ones padded
PAD_ID = (
    1  # id of <pad> in XLM-R's vocabulary (<s> = 0, <pad> = 1, </s> = 2, <unk> = 3)
)

# ---------------- quantization ----------------

# fp32      the model as trained (32-bit floats)
# int8      every linear layer stores 8-bit weights; activations converted per input
# int8-emb  int8, plus the embedding tables stored as 8-bit (one scale per row)
QUANT_METHODS = ["fp32", "int8", "int8-emb"]
QUANT_ENGINE = "qnnpack"  # PyTorch's int8 kernels for ARM CPUs such as the M1

# ---------------- measurement ----------------

THREADS = 4  # the M1's 4 performance cores
SEED = 1
BATCH_SIZE = 1  # one post at a time, like a phone answering one request
WARMUP = 20  # posts run before timing starts, so first-call setup is not timed
HARDWARE = "Apple M1, 16 GB, CPU"

# ---------------- where results go ----------------

R1_DIR = Path(__file__).resolve().parent
RESULTS_DIR = R1_DIR / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"  # one row per run
PREDS_DIR = RESULTS_DIR / "preds"  # per-post predictions, one file per run
TMP_MODEL = RESULTS_DIR / "tmp_model.pt"  # saved briefly to measure the size on disk
