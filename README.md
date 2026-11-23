# TinyStories-LM

A 24.83M-parameter language model trained from scratch for a TinyStories leaderboard.

## Setup

Python 3.11, Linux, and an NVIDIA GPU for training. Dependencies use the PyTorch CUDA 12.8 build.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the commands below from the project root.

## Data

Dataset download links: **TODO**.

Place the original files under this layout:

```text
dataset/
├── Children-Stories-Collection/
│   └── Children-Stories-{0..9}-Final.json
├── SimpleStories/
│   ├── test-00000-of-00001.parquet
│   └── train-0000{0..6}-of-00007.parquet
├── Stories-by-Complexity/
│   └── data/train/train.json
├── Synthetic-Childrens-Stories/
│   └── synthetic_stories_30k-datasetviewer.jsonl
└── TinyStoriesV2-GPT4/
    ├── TinyStoriesV2-GPT4-train.txt
    └── TinyStoriesV2-GPT4-valid.txt
```

The ranges above represent separate files. All supplied splits of these five training sources are merged. Preprocessing normalizes whitespace, filters damaged or non-story records, and excludes normalized exact matches with the public practice stories. Duplicates within the training sources are retained. The original processed corpus contains 5,836,873 stories.

```bash
python preprocess.py
python -m lm tokenizer
python -m lm cache
```

`preprocess.py` writes `processed/train.parquet` with one normalized story per row. Only its `text` column is used for tokenizer and model training. The practice set is used for evaluation and the overlap exclusion check.

The bundled 8,192-token byte-level BPE tokenizer preserves the token IDs used by the final checkpoint. `tokenizer` verifies and reuses it. To retrain BPE and regenerate the token cache:

```bash
python -m lm tokenizer --force
python -m lm cache --force
```

Use the bundled tokenizer with an existing Epoch 46 checkpoint. A newly trained tokenizer may assign different token IDs.

## Model and training

| Setting | Value |
| --- | --- |
| Parameters | 24,832,896 |
| Blocks / width / FFN width | 14 / 384 / 960 |
| Query / KV heads | 6 / 3, head dimension 64 |
| Context length | 1,024 |
| Architecture | RMSNorm, SwiGLU, RoPE, tied embeddings |
| Optimizers | Muon for transformer matrices; AdamW for embeddings and norms |
| Learning rate | 0.001 to 0.00005, cosine decay, 1% warmup |
| Microbatch / accumulation | 16 / 2, 32,768 target tokens per full step |
| Gradient clipping / EMA decay | 1.0 / 0.999 |
| Planned epochs / seed | 48 / 42 |

The stream is shuffled by story each epoch and joined with one space, without BOS/EOS tokens. After 35% of the planned optimizer steps, blocks 6 and 7 are applied twice, giving 16 effective blocks without adding parameters. EMA is reset at that transition.

```bash
python -m lm train --run runs/main
```

Resume an interrupted run:

```bash
python -m lm train --run runs/main --resume runs/main/latest.pt
```

The final model uses the EMA weights from **Epoch 46 of the 48-epoch schedule**. Keep `epochs = 48`: changing it to 46 changes the learning-rate schedule and recurrence transition. Settings are in `lm/config.toml`.

Checkpoints contain raw weights, EMA weights, both optimizer states, scheduler state, RNG states, and the stream position. Training also records raw/EMA practice BPB and exports unscaled per-epoch bundles. Training and these evaluations use T=1.

## Export and evaluation

```bash
python -m lm export --checkpoint runs/main/epoch_46.pt --output submissions/final --ema --temperature 1.1
python leaderboard-kit/score.py submissions/final leaderboard-kit/practice.txt --device cpu
```

Standalone export defaults to T=1.1. It divides the output logits by the chosen temperature without changing model weights. The submission directory contains `model.ts`, `tokenizer.json`, and `meta.json`.

The official scorer uses context 1,024 and stride 256. It scores every token after the first once and divides total negative log2-likelihood by the normalized text's UTF-8 byte count.

Recorded public practice results for Epoch 46 EMA:

| Temperature | BPB |
| --- | --- |
| 1.0 | 0.90546 |
| 1.1 | 0.89819 |

These are practice scores, not private leaderboard results. Raw datasets, token caches, checkpoints, and generated submissions are excluded from the repository.

## Leaderboard submission

Run the local submission check, then upload manually with your own token:

```bash
python leaderboard-kit/submit.py check submissions/final
python leaderboard-kit/submit.py upload submissions/final --token YOUR_TOKEN
```

The leaderboard kit is included unchanged. The limits are 25M parameters and 100 MiB for the three submission files.
