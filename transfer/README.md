# Frozen workspace transfer

Run from the repository root with CUDA, the main requirements and
`tabular/requirements.txt`. Prepare a directory containing these inputs.

| Path | Input |
| --- | --- |
| `data/` | Four [Fashion-MNIST](../vision/README.md) IDX gzip files |
| `scaling/pets/adaptive-{17,29,41}.pt` | [Pet reference checkpoints](../vision/segmentation/README.md) |
| `matrix_data/digits.zip` | [Free Spoken Digit Dataset v1.0.10](https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/tags/v1.0.10) |
| `matrix_data/text.zip` | [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip) |

```sh
python -m transfer.matrix runs/vision runs/vision/matrix
```

The output path must be new. It receives source weights and `scores.jsonl`.
Each of three seeds produces 12 directed transfers between Fashion-MNIST,
Wine, spoken digits and review sentiment, four Pet transfers to Wine, Iris,
Breast Cancer and Diabetes, and two controls per target.

Transfer freezes Transition and Population. The target encoder, slot vote
and linear head always start fresh. All runs use four rounds with split
and merge, without learned exits. Compare with `random` (same frozen modules
before training) and `scratch` (full target training). Each pair shares
adapter initialization and batches. AdamW runs 100 steps at 0.002, full
batch for tabular data and 256 examples sampled with replacement elsewhere.

Fashion uses its official split. Speech holds out successive pairs of
alphabetically sorted speakers. Reviews are deduplicated before splitting
and use training-only word TF-IDF. Reviews and tabular data use 80/20
splits, stratified for classification. Splits can overlap between seeds.

Compare paired accuracy (`correct / n`) and cross-entropy, or MAE and RMSE
in original units for Diabetes. Check `idle`, the fraction of test examples
without any slot update. A collapsed control can inflate a transfer gain.
These are separate single-input tasks. No joint multimodal training occurs.
