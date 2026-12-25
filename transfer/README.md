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

### Alignment, voice and workspace controls

Run `python -m transfer.ablation DATA OUTPUT` with the same inputs and a new
directory. Each of three seeds uses identical batches for six models.

- `anchor` reproduces the word-aligned model. `symmetric` averages cosine
  distance over all six modality pairs with gradients on both sides.
- `nonverbal` removes word inputs and text prediction. `contrastive` also
  separates different digits across modalities using a temperature of 0.1.
  Both still use digit labels for pairing and binary first/last queries.
- `voice` adds speaker-specific scaling and bias to the symmetric model
  immediately before the acoustic head. Each query is rendered in all four
  training voices. Voice IDs follow alphabetical order within the split.
- `mlp` replaces the symmetric model's workspace with a 458-unit GELU
  network. It matches parameter count within four weights and keeps the
  same input adapters and readouts. Compute budgets can differ.

Scores cover both questions per clip. For voice conditioning, pair accuracy
is averaged across speakers. `joint` requires the right speaker and digit
on one answer. `all_voices` requires the right digit in every voice.
Speaker calibration uses every fifth recording of each training speaker
held out from the speaker classifier. Digit calibration uses unseen speakers.

### Spoken motion questions

Run `python -m transfer.motion DATA OUTPUT` with the digit inputs above and a
new output directory. In `DATA/questions/`, provide mono 8 kHz PCM16 files
named `VOICE-RATE-SIDE.wav` for six distinct voices, five rates (145, 160,
175, 190, 205) and both sides (left, right). Each recording asks
“Which digit moves left?” or “Which digit moves right?”. The encoder reads
the last 600 ms of active speech. Two question voices per seed are held out
independently of the four answer voices.

Each clip contains nine frames of two digits moving in opposite directions.
The adapter uses the known two-lane layout, tracks horizontal intensity
centroids and reads digit appearance at the centered middle frame.
The network matches the spoken query to a track. It supports this fixed
geometry and vocabulary only.

Both runs use symmetric alignment between image, audio and queried video.
The contrastive run also separates different digits. Only detached image
states train the ten-word readout. Pixel and speaker-conditioned acoustic
heads train on image and sound states respectively. All three read the same
queried video state at evaluation. `triple` requires all three answers to be
correct on a query. `joint_pair` requires this on both questions with the
same output voice, averaged over four voices. `joint` measures speaker and
spoken digit recognition together. Controls reverse time, repeat the middle
frame or repeat the left question while retaining both original targets for
the repeated-input controls.

### Tracking across crossings

With a trained [motion reference](#spoken-motion-questions), run
`python -m transfer.tracking DATA REFERENCE OUTPUT` on CPU with a new output
directory. The reference directory must contain the three contrastive
checkpoints. The standalone command trains only the tracker and the scoring
classifiers. See the [baseline](../baseline/README.md) for training from scratch.

A CNN predicts two direction-indexed tracks from all nine frames at once.
Training uses synthetic coordinates and squared position error. Inference
aligns 28 × 28 crops at the predicted positions and takes a temporal median.
The frozen question encoder, workspace and readouts receive no target positions.

Each split covers 180 clips and two spoken queries per clip. Compare both
models on the same lanes, crossings and three-frame disappearances.
The shifted test moves the crossing from frame five to frame four or six.
Localization uses a four-pixel Euclidean tolerance on the crop origin.
The round comparison reads the first update with the same vote and text
head used at the second update. It counts corrected and regressed answers.
