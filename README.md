[![TESSERA — one round of the adaptive core](docs/tessera.svg)](docs/modules.md#reference-architecture)

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/modules.md#reference-architecture">Architecture</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="docs/manifesto.md">Manifesto</a>
</p>

**TESSERA explores how a shared workspace can process several inputs and
let each output decide when it is ready.**

The [multimodal design](docs/manifesto.md#one-core-interchangeable-inputs-and-outputs)
pairs interchangeable encoders and decoders with one recurrent core.
The [image-question model](vision/reasoning.py) combines text and images
in a fixed workspace. The [adaptive reference](vision/segmentation/model.py)
uses one image and three independent outputs. The [spoken motion baseline](baseline/README.md#spoken-motion)
answers digit questions with a word, an image and a synthesized waveform.
The [operator workspace](baseline/README.md#operator-workspace) learns reusable
numeric transformations from input/output pairs.
See the [comparison table](baseline/evidence.md) for measured tradeoffs.

## Inside the core

1. **Read.** Each slot attends to encoded inputs conditioned on the tasks still open.
2. **Route.** A learned router selects directed links between slots. A separate gate
   selects which slots to update.
3. **Update.** A shared GRU combines the input read and incoming messages with
   the previous state. Inactive slots stay available to other slots.
4. **Read out.** Each task weights the slots and decides whether to decode.
   If any task remains open, the workspace can split or merge slots before
   the next round. Predictions never feed back into the core.

The diagram shows inference in the reference configuration. It starts with
four slots, allows up to sixteen and forces unfinished tasks to exit on round eight.

[Core API](docs/modules.md#interfaces) · [Value and Selector heads](docs/modules.md#decision-heads-and-controls) · [Training protocol](vision/segmentation/README.md#matched-training-steps)

## Quick start

Use Python 3.12. Run commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Unit tests and the spoken motion baseline run on CPU. The graph benchmark uses CUDA.
To train the graph workspace with one seed and evaluate its checkpoints, run

```sh
python -m v3.benchmark --models anchored --seeds 17 --skips --out runs/graphs
python -m v3.validate runs/graphs
```

The graph benchmark generates synthetic data locally. Use a new output directory
for each run. Checkpoints and metrics are local outputs. No pretrained
weights are included.

## Experiments

Each benchmark tests a different part of the architecture. The scaling and
image-question experiments use a fixed population of 16 slots.

| Task | What the benchmark tests | Guide |
| --- | --- | --- |
| Segmentation | Dynamic slots and independent task exits | [Oxford-IIIT Pet](vision/segmentation/README.md) |
| Classification | Learned routing and early exits | [Fashion-MNIST](vision/README.md) |
| Scaling | Model width and recurrent depth | [CIFAR-100](vision/README.md#cifar-100-scaling) |
| Image questions | Dependence on visual evidence | [COCO and VQA](vision/README.md#image-questions) |
| Tabular data | Regression with adaptive slots and classical controls | [Regression](tabular/README.md) |
| Text | Character generation and prompt compression with autoregressive decoders | [Text models](latent/README.md) |
| Arithmetic | Parallel decoding and carry propagation | [Addition](arithmetic/README.md) |
| Graph execution | Explicit references with intermediate labels or a single answer bit | [v3](v3/README.md) · [v4](v4/README.md) |
| Loops | Shared layers, scheduling and controlled Russian queries | [Examples](loops/README.md) |

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE) is a source-available license. Section 2 excludes Anthropic and related parties and applies to redistribution and derivatives.
