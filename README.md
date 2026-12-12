# BanglaQuant: does quantization hurt Bangla more than English?

Post-training quantization stores a model's weights in fewer bits so it fits on
phones and laptops. Most quantization results are reported on English. This
repository measures what quantization costs for **Bangla** on an edge device (an
Apple M1 laptop, 16 GB):

|               | Research question                                                                                                                                   | Status                                  |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| **[R1](R1/)** | How much do accuracy, size, memory and speed change when my thesis's Bangla text classifier (XLM-RoBERTa) is quantized?                             | Done; results below                     |
| **[R2](R2/)** | Do small LLMs (Gemma 3 4B, Qwen3 1.7B) lose more in Bangla than in English when quantized, on the same questions, and what does Bangla cost to run? | In Progress; results will be added here |

## R1: quantizing a Bangla emergency-post classifier

**Result:** quantizing the model to 8-bit, embeddings included, makes it 75%
smaller and holds two thirds less memory. It costs 0.9 points of accuracy. On
the M1 CPU it runs 1.5× slower, not faster.

![Size, memory, time per post and accuracy for FP32, INT8 and INT8 + embeddings](R1/results/figures/r1_tradeoff.png)

### Setup

|          |                                                                                                                                                                                                                                                                                                                                                                                               |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model    | The XLM-RoBERTa base classifier from my undergraduate thesis ([Nabil et al., IEEE EICT 2023](https://doi.org/10.1109/EICT61409.2023.10427900)), weights on Hugging Face: [`NightRaven/bangla-emergency-post-classification`](https://huggingface.co/NightRaven/bangla-emergency-post-classification). 278.6M weights, 69% of them in the embedding tables (a 250,002-token vocabulary × 768). |
| Data     | Test split of [`NightRaven/bangla-emergency-posts`](https://huggingface.co/datasets/NightRaven/bangla-emergency-posts): 1,750 Bangla social-media posts in 9 classes (crime, accident, weather, natural disaster, fire, blood, suicide, war, pandemic). Encoded as in the thesis: XLM-R tokenizer, padded or cut to 100 tokens.                                                               |
| Settings | **FP32**: the model as trained. **INT8**: PyTorch dynamic quantization of all 75 linear layers (8-bit weights; each input's activations converted to 8-bit on the fly). **INT8 + emb**: INT8 plus the three embedding tables stored as 8-bit with one scale per row. No retraining, no calibration data.                                                                                      |
| Device   | Apple M1, 16 GB, CPU, 4 threads, one post at a time (batch size 1), 20 warm-up posts before timing                                                                                                                                                                                                                                                                                            |
| Software | Python 3.12.16, torch 2.8.0 (qnnpack engine), transformers 4.57.6                                                                                                                                                                                                                                                                                                                             |

### Results

|                                  |        FP32 |         INT8 |   INT8 + emb |
| -------------------------------- | ----------: | -----------: | -----------: |
| Accuracy (%)                     |       95.71 |        95.09 |        94.80 |
| Weighted F1 (%)                  |       95.66 |        95.06 |        94.78 |
| Macro F1 (%)                     |       93.71 |        93.06 |        92.85 |
| Size on disk (MB)                |     1,063.0 | 816.7 (−23%) | 268.1 (−75%) |
| RAM held by the model (MB)       |     1,151.3 | 972.3 (−16%) | 379.7 (−67%) |
| Time per post, median / p90 (ms) | 45.8 / 46.9 |  71.3 / 72.4 |  69.8 / 75.3 |

<!-- The thesis paper reported 95.38% test accuracy for this model. Every number
comes from `R1/results/` and is regenerated by the scripts below (full tables in
[`R1/results/R1_tables.md`](R1/results/R1_tables.md)). -->

![Posts that changed from right to wrong and from wrong to right after quantization](R1/figures/r1_flips.png)

![F1 per class in each setting](R1/figures/r1_per_class_f1.png)

![Time per post by kind of operation](R1/figures/r1_time_breakdown.png)

### Findings

1. **The thesis result reproduces.** FP32 reaches 95.71% on the public test
   split.
2. **For a multilingual model, the vocabulary is the size problem.** The
   embedding tables hold 69% of the weights. Quantizing only the linear layers
   shrinks the file by 23%; quantizing the embeddings too shrinks it by 75% and
   the model's memory by 67%.
3. **The accuracy cost is small.**
   - INT8 loses 0.6 points: 23 posts went right → wrong and 12 went wrong →
     right.
   - INT8 + emb loses 0.9 points: 28 posts went right → wrong and 12 went wrong
     → right.
   - The most common new error is accident → crime (7 posts). Accident and fire
     lose the most F1 (−0.024 and −0.022).
4. **On the M1 CPU, 8-bit is slower, not faster.** INT8 takes 71.3 ms per post
   and INT8 + emb 69.8 ms, against 45.8 ms for FP32.
   - The profiler shows why: the 75 linear layers take 59 ms with qnnpack's
     8-bit kernels, against 34 ms with PyTorch's float32 path, which uses
     Apple's Accelerate library.
   - Converting each input to 8-bit adds only 5 ms.
   - On this hardware and software, quantization buys memory, not speed.

### Limitations

- **Scope:** one device (an M1 CPU) and one method (PyTorch dynamic
  quantization). Static quantization, quantization-aware training, other 8-bit
  and 4-bit libraries, GPUs and phone NPUs are not tested.
- **One language:** R1 covers Bangla only. The Bangla vs English comparison is
  R2.
- **Input length:** posts are cut at 100 tokens, as in the thesis; 293 of the
  1,750 test posts are longer.
- **Repeat runs:** each setting was run once, except INT8, which was run twice
  with identical predictions. Timing and RAM vary a little between runs;
  accuracy does not.
- **Peak RAM:** it rises with quantization (2,265 → 2,966 MB), because the FP32
  model is loaded before the quantized copy is made. "RAM held by the model" is
  the figure that matters for serving.
- **Profiler overhead:** the time breakdown comes from PyTorch's profiler on 200
  posts, which adds a little overhead (its totals are 44 / 72 / 71 ms).

### Reproduce

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt

python3 R1/run.py --quant fp32          # one process per setting, 2-3 minutes each
python3 R1/run.py --quant int8
python3 R1/run.py --quant int8-emb
python3 R1/analyze.py                   # tables -> R1/results/R1_tables.md
python3 R1/profile_ops.py               # time per operation -> R1/results/profile.csv
python3 R1/plots.py                     # charts -> R1/results/figures/
```

`python3 R1/run.py --quant int8 --limit 50` runs a quick smoke test on 50 posts
without logging anything.

## Author

Alvi Ahmmed Nabil. The R1 model and data come from the thesis repository:
[Bangla-Emergency-Post-From-Social-Media](https://github.com/AlviNabil/Bangla-Emergency-Post-From-Social-Media).
