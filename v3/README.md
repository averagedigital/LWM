# TESSERA v3 graph benchmark

Run from the repository root with the dependencies in the top-level README
and a CUDA device. Each output directory must be new.

```sh
python -m pytest -q
python -m v3.benchmark --models workspace transformer gru recurrent --out runs/base
python -m v3.benchmark --models anchored addressed --out runs/paired
python -m v3.benchmark --models anchored addressed --skips --out runs/skips
python -m v3.validate runs/base runs/paired
python -m v3.validate runs/paired --offset 813
python -m v3.validate runs/skips --offset 813
```

Each model trains on 800 batches of 80 generated graphs per seed at depths
1–8. Instances have two nodes per level in random order. Inputs concatenate
a 32-dimensional random key, two reference keys and a seven-way opcode.
The prediction is a bit at a randomly selected node on the last level.
An unresolved prediction counts as an error. Reference keys are supplied
in the input. No parsing of natural language is involved.

- Pointer chasing follows one of two permuted paths to a terminal bit.
- Reachability adds an optional bridge and uses OR to propagate reachability.
- Boolean circuits combine NOT, XOR, AND and OR.
- Binding resolves aliases of two binary variables across nested scopes.
- Programs update one of two one-bit registers and forward the other.

The workspace reads two messages via weighted key matches. Each message
contains probabilities of zero, one and pending. The anchored variant uses
the original operation embedding as the GRU cell's hidden input each round.
Other workspace variants carry the previous hidden state forward. Training
supervises the entire execution trace in both workspaces and recurrent
Transformers. The bidirectional GRU and four-layer Transformer see final
labels for every node. The addressed Transformer has an exact lookup mask.

Fixed execution updates all nodes. Adaptive execution freezes completed
nodes. Compact execution also omits their GRU cell computations. Attention
and readout still run over the whole graph. Identity validation replaces
the learned address projection with raw key matching at inference time.
The training option --skips allows one operand to refer to an earlier level.

Metrics are JSON lines. Accuracy is per query. Validation also checks all
nodes jointly on 512 irregular graphs with 128 nodes for adaptive workspaces.
Reported milliseconds use synchronized single-graph runs at depth eight.
FLOPs estimate forward matrix products only, counting two operations per
multiply-add. The models differ in work per example and supervision.
The first95_nodes field samples final node accuracy on a training batch
every 80 steps and reports examples seen at the first qualifying sample.
