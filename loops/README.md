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

## Binding motion, speech and order

Run on CPU from the repository root with the [tracking weights](../baseline/README.md)
in `baseline/weights` and the MNIST and spoken question folders under
`runs/multimodal`. Supply a new output directory.

```sh
python -m loops.binding runs/binding
```

A nine-frame clip contains two digits moving in opposite directions and
four distinct colored markers. Speech specifies left or right. A text token
specifies first or last in travel order. The target is the color crossed
by the selected crop center. Each clip has all four queries. The task
uses fixed lanes, an exact RGB detector and two text tokens. It tests color
classification, with no free speech generation or learned collision detection.

The frozen tracker reads grayscale pixels. The frozen speech and motion
projections already encode direction. The reader selects a track, then a
marker, before each state update. Both selections can happen in one round.
The fixed controls reuse the first attention weights, so the recurrent
block only receives one fused observation. The dynamic controls readdress
the original features. The same choice of access is used in training and
evaluation. Compare these two conditions within MLP and single-slot
Transition. The flat one-pass MLP has a different input layout.

Each seed uses 768 training clips and 240 test clips from separate MNIST
splits, four training voices and two held-out voices. All models use the same
400 batches of 64 questions and final cross-entropy at one or four rounds.
The JSON files contain individual and four-of-four accuracy by round.
Rounds five through eight extrapolate beyond training. Speech, text and
palette interventions report accuracy against the original and changed
targets. Shifts measure changes in the top track and marker from round one
to four. Repairs and breaks count individual answers between those rounds.

GRU controls include freezing either or both addresses after training,
masking color values for eight rounds or revealing them from round two.
The reveal schedule is external. History uses a learned score and exponential
decay over candidate states inspired by [InfiLoop](https://arxiv.org/abs/2610.11570).
The inference-only [TAPS](https://arxiv.org/abs/2609.36653) variant rescales
each example's update from round two using running moments of state changes.

## Transition components

```sh
python -m loops.components runs/components
```

Use the graph protocol above with identical edge lookup, eight-dimensional
states, message projection, attention, readout and minibatches. Replace the
GRU with a two-layer MLP of equal matrix cost, force all updates, disable
the self-link or remove LayerNorm individually. The simple variant combines
all four changes. Frozen projections still execute and count toward MACs.
The graph determines communication between nodes. The single-slot router
only controls feedback from a node to itself. The JSON reports total and
trainable parameter counts separately.

## Online packet routing

Run on CPU with three fresh output directories.

```sh
python -m loops.packets runs/packet-stages
python -m loops.packets runs/packet-coupled --coupled
python -m loops.packet_stop runs/packet-coupled runs/packet-diagnostics
```

A packet starts at one of 32 nodes with value zero. At each step select a
record by source and version, move to its destination and XOR the two-bit
update into the value. The models see one shuffled frame at a time.

| Protocol | Evidence |
| --- | --- |
| S1 | Known source lookup on a random cycle |
| S2 | Source names mapped by one fixed unknown permutation |
| S3 | Two conflicting records per node, distinguished by a version bit |
| S4 | New cycles, updates and sampled version on each step |
| S4+ | S4 with version selection and stopping dependent on accumulated state |

S1–S4 share one training run per architecture and seed. They receive an
explicit last-step flag. Train S4+ separately without that flag. Its target
version is the observed bit XOR the previous value's low bit. Signal stop
if the previous value was three and the observed bit is one. Return the
destination and updated value at the first event, or at expiry if none occurs.

All models use a differentiable cursor over node IDs. The reader learns a
32-by-32 address map and a scalar preference for matching the version.
In S4+ the previous pooled state sets this preference after the first step.
The workspace gets the weighted update and one signal. Source and version
fields are explicit. This tests structured lookup with a stable naming
convention. It does not require discovery of a graph from raw observations.

Compare fixed recurrent MLPs of hidden width 128 and 312 with two adaptive
variants starting at two slots and capped at four. Both use routing, gates,
voting and Population. The full model uses GRU and LayerNorm. The controlled
variant substitutes an MLP and removes LayerNorm. Width 312 approximates
the four-slot upper matrix budget. Actual slot counts and latency differ.

Each seed uses 640 batches of 48 streams with lengths increasing from one
to a maximum of eight. Supervise final destination and value plus a stop
label at every step. Evaluate 512 fresh streams at each cap of 8, 16 and
24. Joint accuracy requires correct stop time (including expiry), destination
and value. Path and value diagnostics use the reference time. Full traces
continue after predicted stops for measurement, so timing includes all rounds.

The last command fits two identical stop classifiers on frozen pooled
states and the current version. Compare the previous state (zero initially)
with the updated state. Offset 4024 replays the original test. Offset 6000
uses fresh streams and tests the native model with a fixed version preference,
disabled slot links, fixed population or shifted source names separately.
