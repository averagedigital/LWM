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

## Held-out digit readouts

Run on CPU with the main requirements. Put the FSDD archive above at
`DATA/digits.zip` and the original MNIST files under `DATA/mnist/`. Download
[training images](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz),
[training labels](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz),
[test images](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz)
and [test labels](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz).
Keep the gzip files intact and use a new output directory.

```sh
python -m transfer.multimodal DATA OUTPUT
```

Each seed trains two models from identical initial weights on identical batches.
A word ID, a handwritten digit, a spoken digit or two ordered MNIST frames
with a first/last query feed a shared two-round dynamic workspace. The frame
adapter combines the query and both frames before the workspace. All inputs
predict one of ten English words. Only words and images train the pixel head.
Only words and recordings train the log-magnitude head. The aligned variant
also pulls states toward the matching word state using cosine distance.
Digit identities are supervised throughout. Only input–readout combinations
are held out.

Each run saves weights, example frames and predictions, two synthesized
8 kHz WAV files and scores. The waveform uses 16 iterations of phase recovery
on a 4096-sample window. Separate CNNs trained on real training data score
the pixels and reconstructed sound. Check their calibration on real MNIST
test images and held-out speakers. Audio accuracy measures machine recognition,
not human intelligibility. Pair scores require both queries on a clip to be
correct across 180 clips covering all ordered pairs of distinct digits twice.
The `via_word_pair` control routes each predicted word through the word encoder
and acoustic head. The direct audio path never consumes text predictions.
