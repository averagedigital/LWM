# Spoken motion baseline

The reference is the contrastive [Motion](../transfer/motion.py) model with
two workspace rounds. The [segmentation reference](../docs/modules.md#reference-architecture)
has its own dataset, readouts and evaluation criteria.

Use Python 3.12 and the root requirements on CPU. Prepare the [digit data](../transfer/README.md#held-out-digit-readouts)
and [spoken questions](../transfer/README.md#spoken-motion-questions). Run from
the repository root with a new output directory.

```sh
python -m baseline.train DATA OUTPUT
```

Training includes the symmetric control for seeds 17, 29 and 41. Checkpoints
stay local. To query one saved test clip with a recorded question:

```python
from pathlib import Path
import torch
from baseline import answer, load, question

folder = Path("OUTPUT")
model = load(folder, 17)
clip = torch.load(folder/"17-contrastive"/"example.pt", weights_only=True)["video"]
prompt = question(Path("question.wav"))
word, image, waveform = answer(model, clip, prompt, voice=0)
```

Inputs are nine grayscale frames of shape 56 × 60 in [0, 1] and a mono
8 kHz PCM16 question about leftward or rightward motion. The two lanes and
centered middle frame must match the training protocol. Returns one English
digit word, a 28 × 28 image and 4096 samples at 8 kHz. Voice IDs 0–3 follow
alphabetically sorted training speakers within the chosen split.

Change the active model, its training entry point, tests and instructions
together. Preserve old protocols under their original import paths.
