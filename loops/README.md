# Recurrent graph comparison and controlled Russian queries

From the repository root, with the project dependencies and CUDA:

```sh
python -m loops.train runs/paired
python -m loops.evaluate runs/paired
python -m loops.frontier runs/paired
python -m loops.policy runs/paired
python -m loops.language runs/paired --direct --arity
```

Training requires a fresh directory. Use a separate directory per seed. The four models
receive the same shuffled graphs with explicit references, operation codes and one
queried bit. The v4 control uses open references. Dynamic adjusts attention each round.
Loop reuses a full Transformer layer. Hybrid feeds routed messages and operation
embeddings into a shared Transformer layer.

Evaluation uses known depths 8 through 1024. Rows with fewer or more steps use the
largest integer round count within the v4 forward matrix FLOP estimate. This excludes
elementwise work, scheduling and training. Counts refer to correct queries, completely
correct graphs and correct final node values. Each graph has 2 × (depth + 1) nodes.
At depths 512 and 1024 the five examples cover one graph per family. Timing is the
median of three synchronized calls on the first graph after warmup. Peak allocated
CUDA memory includes the resident input batch. Controller rows report the round
budget as depth plus one initialization step, outside the FLOP comparison.

The additional schedulers use supervised local action tables and fixed slots.
Frontier compares once-only updates with a second root update. Policy traces the
query dependencies using hard addresses from the initial dynamic read, then schedules
selected nodes until the query completes. Its rounds exclude dependency selection.
Unresolved queries raise an error. Neither scheduler learns from answer loss alone.

## CPU example

After the commands above:

```sh
python -m loops.ask runs/paired 'Лампа 4 горит. Лампа 1 погасла. Лампа 9 инвертирует лампу 4. Лампа 3 повторяет лампу 9. Горит ли лампа 3?'
```

Use one statement per lamp (0–31), separated by a period and space. Facts use
«горит» or «погасла». References use «повторяет» or «инвертирует» followed by
«лампу» and a different number. Use acyclic dependencies. The first number
identifies the subject. The second identifies the source. The question selects
one lamp. Only the generated grammar is supported.

The adapter learns word scores from answers with a frozen v4 executor. --direct
includes depth-zero questions. --arity restricts the available operations by the
number of distinct IDs. Training evaluates paired flips with a known round count.
The CPU example transfers the vocabulary to the query policy and dynamic executor.
The bag of words ignores word order and untrained filler words have zero embeddings.

## Depth diagnostics on CPU

For the [spoken motion baseline](../baseline/README.md), run

```sh
python -m loops.depth DATA WEIGHTS OUTPUT
```

Use the baseline data directory and trained checkpoint directory, and a
new output directory. The test uses crossing clips from MNIST test rows
outside the original motion pairs, with the same held-out question voices.
Each of 180 clips per seed receives two questions. Pair accuracy requires
both text answers. The native model was trained for two rounds. Rounds
three through eight extrapolate the existing update and population rules.

The diagnostic removes population changes or inter-slot messages for a
single transition and counts lost answers recovered by each intervention.
The perfect-selection control uses the requested direction to choose a
predicted crop. It isolates the effect of replacing the learned track choice.
The fixed control disables population changes throughout.

Adaptation trains only the core, population and voting on 10,000 training
images with a frozen text head. Compare one or eight final updates, uniform
supervision over eight outputs, a penalty for increasing cross-entropy
relative to the detached previous loss, and a uniformly sampled depth per
batch. All use 160 updates on identical batches. The correctness estimator
trains on another 2,000 images. Compare its best-scoring answer with maximum
confidence and a fixed depth chosen on separate training clips. The oracle
uses true labels and is unavailable during inference.

## Graph depth and compute controls

```sh
python -m loops.chain OUTPUT
```

Each model trains on 400 batches of 50 [shuffled graphs](../v3/README.md)
with eight dependency levels. Training provides final labels for every
node, without intermediate execution traces. All models receive exact
reference matches. The global MLP sees the whole adjacency matrix.
Local updates read both parents and the original opcode. Compare a wide
single update, eight independent blocks, eight applications of one MLP,
and a shared [Transition](../core/adaptive.py) with one slot per node,
an initial update bias of +1 and a learned projection of the two parents
and opcode. This last model has no dynamic population.

Forward matrix multiply-accumulate counts include reference matching and
one terminal readout. They exclude indexing, nonlinearities and training.
Timing uses a batch of 128 after reference matching. The separate diagnostic
reads every step. A query eight edges from the terminals cannot depend on
their values before the eighth local update. Extrapolation uses fresh graphs
at depths 1–8, 12 and 16 with the same shared weights.
