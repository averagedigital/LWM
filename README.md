[![TESSERA — Adaptive latent workspace with a shared recurrent core and independent species, breed and mask outputs](docs/tessera.svg)](docs/modules.md#reference-architecture)

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/modules.md#reference-architecture">Architecture</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="docs/manifesto.md">Manifesto</a>
</p>

**TESSERA is a neural architecture that learns which hidden states to update,
how they exchange information and when each output is ready.**

In the [Oxford-IIIT Pet model](vision/segmentation/model.py), a single photo
can produce a foreground mask while the network continues to refine its breed
prediction. Each task reads from the same workspace and exits independently.
The next round receives the hidden states and the list of unfinished tasks.
Predictions never feed back into the workspace.

| What changes | How it works |
| --- | --- |
| **Width** | Four initial slots can split or merge, with up to 16 live slots. |
| **Connections** | Each slot reads image features and receives messages over learned links. |
| **Depth** | A shared GRU updates selected slots for up to eight rounds. Each task learns its own stopping rule. |

[Core API](docs/modules.md#interfaces) · [Value and Selector heads](docs/modules.md#decision-heads-and-controls) · [Training protocol](vision/segmentation/README.md#matched-training-steps)

## Quick start

Use Python 3.12. Run commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Unit tests run on CPU. The training and evaluation scripts require CUDA.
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
