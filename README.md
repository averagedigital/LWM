# LWM — Latent Workspace Model

**Can a neural network learn to organize its own computation?**

LWM explores how a network can develop and revise a solution in a shared
workspace of hidden states. A separate readout turns the current state into
an answer. The experiments below test individual parts of this architecture.

Start with the [reference architecture](docs/modules.md#reference-architecture)
for the adaptive workspace, independent task exits and the
[Value and Selector controls](docs/modules.md#decision-heads-and-controls).
The [matched training protocol](vision/segmentation/README.md#matched-training-steps)
defines the quality comparison for species, breed and segmentation.

[Research manifesto](docs/manifesto.md) · [Module map and core API](docs/modules.md)

| Experiment | Task | Guide |
| --- | --- | --- |
| Vision | Classification, learned routing and early exits | [Fashion-MNIST](vision/README.md) |
| Segmentation | Dynamic states and independent species, breed and mask outputs | [Oxford-IIIT Pet](vision/segmentation/README.md) |
| Tabular | Regression with adaptive slots and classical controls | [Regression](tabular/README.md) |
| Text | Character generation and prompt memory compression | [Text experiments](latent/README.md) |
| Arithmetic | Addition, parallel decoding and carry propagation | [Training and evaluation](arithmetic/README.md) |
| Graphs | Pointer chasing, reachability, Boolean circuits, aliases and small programs | [Benchmark and validation](v3/README.md) |
| Answer-only graphs | Learn from one queried bit with optional reference encoding | [Training and validation](v4/README.md) |
| Loops | Shared layers, scheduling and controlled Russian queries | [Comparison and CPU example](loops/README.md) |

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

## Scope

Graph inputs contain operation codes and explicit references. The v3 recurrent
models use intermediate execution labels. The v4 objective uses only the queried answer. The graph benchmark measures execution
on structured inputs. The separate text experiments use autoregressive decoders.

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE) is a source-available license. Section 2 excludes Anthropic and related parties and applies to redistribution and derivatives.
