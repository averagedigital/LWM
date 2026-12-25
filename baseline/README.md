# TESSERA baselines

## Operator workspace

Train the numeric [workspace](../loops/workspace.py) and four planner controls
on CUDA. Each command creates a new directory. The second isolates the effects
of allowing two sources per update and exposing the model to such tasks.

```sh
python -m loops.workspace_bench runs/workspace
python -m loops.workspace_bench runs/workspace_ablation --ablate
```

Use a trained checkpoint on CPU. Demonstrations are matching finite float32
tensors of shape `[examples, 4]` with at least two rows. Inputs in training
are uniform on [-1, 1]. The synthetic generator supplies targets only for
evaluation and demonstrations.

```python
from baseline.operators import from_checkpoint, load
from loops.workspace import episode

x, y, q, target = episode(1, 16, 902, "chain", True)
bank = from_checkpoint("runs/workspace/17-dynamic.pt")
info = bank.remember("A", x[0, :8], y[0, :8])
bank.save("runs/bank.pt")
bank = load("runs/bank.pt")
key = bank.identify(q[0, :2], target[0, :2])
prediction = bank.recall(key, q[0, 2:])
```

Use unique names. An optional `request=lambda: (x[0, 8:], y[0, 8:])` in
`remember` provides one additional batch if no round reaches the confidence
threshold (default 0.9). The bank stores the processor once and 64 coefficients
plus an execution depth per name. Identification always picks a known program
by mean squared error. It cannot reject a novel task. Load only trusted files.
For the Transformer planner use `from_checkpoint("runs/workspace/17-transformer.pt", kind="transformer")`.

The model fits one or two sources per candidate using differentiable ridge
regression on learned features. Each of four outputs mixes candidates over
initial and updated values. Dynamic slots organize planning. Repeated application
propagates dependencies for up to three rounds. Verification uses all three
rounds on demonstrations before selecting a depth for new inputs. The learned
basis, planner, routing and verifier train together. The candidate family,
threshold policy and bank lookup are fixed.

JSON results report accuracy within 0.1 in every coordinate, success on all
32 queries per task, RMSE and depth. Comparisons change the planner only.
Training examples and update counts are matched. Parameter counts and compute
vary. This synthetic protocol uses separate weights from spoken motion.

## Spoken motion

The spoken motion reference is [Tracked](../transfer/tracking.py) with the contrastive
[Motion](../transfer/motion.py) core, two workspace rounds and independent
text, image and voice readouts. See the [evidence table](evidence.md). The [segmentation reference](../docs/modules.md#reference-architecture)
has its own dataset, readouts and evaluation criteria.

Use Python 3.12 and the root requirements on CPU. Prepare the [digit data](../transfer/README.md#held-out-digit-readouts)
and [spoken questions](../transfer/README.md#spoken-motion-questions). Run from
the repository root with a new output directory.

```sh
python -m baseline.train DATA OUTPUT
```

The first stage trains the contrastive model and symmetric control for
seeds 17, 29 and 41. The second trains a position predictor and evaluates
[paired video adapters](../transfer/README.md#tracking-across-crossings).
Keep each `SEED-contrastive.pt` together with `tracking/tracker-SEED.pt`.
Training data, checkpoints and generated examples stay local. To query one saved test clip with a recorded question:

```python
from pathlib import Path
import torch
from baseline import answer, load, question

folder = Path("OUTPUT")
model = load(folder, 17)
clip = torch.load(folder/"tracking"/"17-crossing-tracked"/"example.pt", weights_only=True)["video"]
prompt = question(Path("question.wav"))
word, image, waveform = answer(model, clip, prompt, voice=0)
```

Inputs are nine grayscale frames of shape 56 × 60 in [0, 1] and a mono
8 kHz PCM16 question about leftward or rightward motion. The tracker expects
two 28 × 28 digit crops moving in opposite horizontal directions. It can
use future frames to estimate a digit position during an occlusion. Returns one English
digit word, a 28 × 28 image and 4096 samples at 8 kHz. Voice IDs 0–3 follow
alphabetically sorted training speakers within the chosen split.

Change the active model, its training entry point, tests and instructions
together. Preserve old protocols under their original import paths.
