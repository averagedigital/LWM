[![TESSERA — one round of the adaptive core](docs/tessera.svg)](docs/modules.md#reference-architecture)

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/modules.md#reference-architecture">Architecture</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="docs/manifesto.md">Manifesto</a>
</p>

**Can a model infer a computation from examples and reuse it on new inputs?**
TESSERA studies this question with small recurrent models. The diagram above shows
one round of the adaptive segmentation model. The operator and spoken motion
models have separate training protocols and checkpoints.

## Inside the core

The [operator workspace](baseline/README.md#operator-workspace) separates
learning a transformation from applying it. Given demonstrations of an
unknown function, it fits a program before seeing the next argument.
The same program can process many queries without rereading the examples.

- [Graph discovery](loops/README.md#variable-width-operator-discovery)
  infers which coordinates affect each other and revisits updated values.
- [Program selection](loops/README.md#operator-hypotheses) tests competing
  graphs on reserved examples before choosing how to fit the final program.
- [The scalar benchmark](loops/README.md#scalar-operator-generation) compares
  a shared basis with features generated for each task. It
  isolates one transformation from the graph that might use it.

The [spoken motion model](baseline/README.md#spoken-motion) answers questions
about moving digits with three readouts. The [segmentation model](docs/modules.md#reference-architecture)
tests how slots change between rounds and when each output can exit.
See the [comparison table](baseline/evidence.md) for task-specific controls.

[Core API](docs/modules.md#interfaces) · [Decision heads](docs/modules.md#decision-heads-and-controls) · [Training protocol](vision/segmentation/README.md#matched-training-steps)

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
| Operator induction | Fit, store and reuse a program | [Numeric baseline](baseline/README.md#operator-workspace) |
| Spoken motion | Answer spoken questions about moving digits | [Motion baseline](baseline/README.md#spoken-motion) |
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
