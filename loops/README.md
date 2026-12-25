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

## Branching route sets

```sh
python -m loops.branches runs/branches runs/binding
```

The second argument contains the one-round checkpoints from motion
binding. S5 supplies a fresh shuffled dictionary of all 16 source names
in each episode. The adapter joins these pairs explicitly. S6 starts
four simultaneous routes. S7 allows forks and collisions. S8 adds three
sources with calibration counts, one always perfect. S9 hides each row
with probability 0.55 and charges for reads. The policy sees membership
in the predicted active set. Compare selective, all and no requests.
S10 uses frozen motion binding to select the starting group from video,
a spoken direction and a text token. Its oracle supplies the true group.

Train on S5–S9 at depths one through four with labels for every active set.
Compare the same adaptive core with fixed or variable slot count and a
wide recurrent MLP. Exact requires the entire final set, path requires
every set. The known join and intermediate supervision limit what this
test establishes about discovering relations from unstructured data.

## Extractive multi-hop QA

Use [MuSiQue-Ans](https://huggingface.co/datasets/dgslibisey/MuSiQue)
with the unmodified training and development JSONL files. Use new output
directories for each command.

```sh
hf download dgslibisey/MuSiQue musique_ans_v1.0_dev.jsonl musique_ans_v1.0_train.jsonl --repo-type dataset --revision c8f4f8c9465fb69d31a8eae894c3fd509c4ca321 --local-dir runs/musique
python -m loops.musique runs/musique runs/qa1
python -m loops.qa_controls runs/musique runs/qa1 runs/qa-controls
python -m loops.musique runs/musique runs/qa-four --force-four
```

The reader consumes a question and all supplied titles and paragraphs.
It receives no decompositions, supporting labels, answer candidates or
hop counts. Training marginalizes over matching answer and alias spans
of up to 16 word tokens in a single title and body pair. Unmatched training
rows are skipped. Evaluation retains every development question and
takes the best normalized exact match and token F1 over accepted answers.

Each scratch reader trains for one epoch on CPU with the same batches,
word hashing, pooled question and paragraph vectors, local token scores
and span decoder. The Transformer attends over paragraph vectors, not
individual words. Question order is lost during pooling. The adaptive
model mixes states by soft stopping during training and selects the first
hard stop at evaluation. Dense tracing still computes all four rounds.
The fixed and one-round readers are independently trained. The controls
modify frozen full-model weights or reads only at evaluation. The
`--force-four` command retrains with the final state selected throughout.

For a single request with a local checkpoint:

```python
from pathlib import Path
from loops.musique import predict, restore

reader = restore(Path("runs/qa1/17-full.pt"), "full")
text = predict(reader, {"question": question, "paragraphs": paragraphs})
```

Each paragraph must supply `title` and `paragraph_text`. Maximum 20
paragraphs. This reader always selects a span and has no abstention mode.

Optional external reference using Transformers 4.57.3 in a separate
environment with PyTorch. The [pretrained BERT-tiny](https://huggingface.co/mrm8488/bert-tiny-finetuned-squadv2)
scores every paragraph in overlapping windows, using up to 16 WordPieces
per answer. Its pretraining, parameter count and tokenizer differ.

```sh
hf download mrm8488/bert-tiny-finetuned-squadv2 --revision 89ff7e027bc8f66536628ebe6b51c43bbc56f8a2 --include '*.json' --include 'model.safetensors' --include 'vocab.txt' --local-dir runs/bert-tiny
python -m loops.qa_reference runs/musique runs/bert-tiny runs/qa1/bert.json
```

### Shared frozen encoder on MuSiQue-Ans

Use the train and dev files above, CUDA with BF16 support, PyTorch 2.9.1
and Transformers 4.57.3. Download the [MiniLM checkpoint](https://huggingface.co/deepset/minilm-uncased-squad2)
including its uncased fast tokenizer. Use fresh output directories.

```sh
hf download deepset/minilm-uncased-squad2 --revision 934656cdda79824eabf503ed56e15c01ddbdbe3f --include 'model.safetensors' --include '*.json' --include 'vocab.txt' --local-dir runs/minilm
python -m loops.contextual runs/musique runs/minilm runs/cache
python -m loops.contextual runs/musique runs/minilm runs/swapped --shuffle
python -m loops.context_reader runs/musique runs/cache runs/minilm runs/raw
python -m loops.context_reader runs/musique runs/cache runs/minilm runs/norm --normalize
for run in runs/raw runs/norm; do
  python -m loops.context_reader runs/musique runs/swapped runs/minilm "$run" --evaluate "$run/shuffle"
  python -m loops.context_reader runs/musique runs/cache runs/minilm "$run" --evaluate "$run/depths" --depths
done
```

Every passage is paired with the question independently in overlapping
512-token windows. The frozen encoder was fine-tuned on SQuAD2. Its QA
head is discarded. All readers share the contextual states of every
passage token in each batch. No supporting facts, retrieval or intermediate
answers enter the model. The cache stores tokenized inputs and separate
labels. Rebuild it when changing the data or tokenizer.

The base reader uses a token projection, GELU and a span head. Other
readers add a residual to the projection using 128 contiguous mean-pooled
blocks per question. MLP processes blocks independently. Transformer uses
two self-attention layers. TESSERA starts with four slots and four rounds.
Successive variants add variable population (1–8), learned stopping and
selective rereading of 32 blocks after the first read. Stopping selects an
output while the dense trace still computes all rounds. `--normalize`
applies parameter-free LayerNorm to each residual before addition.

All readers use the same three seeds, shared-layer initialization, batch
order and 3 × 592 AdamW updates. Select the epoch by marginal span loss
on the last 32 shuffled training batches. Exclude overlapping IDs and
questions from fitting. Train on matching spans up to 16 WordPieces,
score every dev question against its aliases. Output rows contain ID,
prediction, exact match, token F1 and selected rounds. Depth zero disables
the residual on existing weights. Depths 1–4 override the stop decision.
The substitution control rotates dev questions before tokenization and
keeps documents and labels fixed. Equal updates do not imply equal FLOPs.

For matched recurrent depth controls, keep the same cache and optimizer.

```sh
python -m loops.context_reader runs/musique runs/cache runs/minilm runs/controls --normalize --controls
python -m loops.context_reader runs/musique runs/cache runs/minilm runs/controls --evaluate runs/controls/depths --depths
python -m loops.context_reader runs/musique runs/swapped runs/minilm runs/controls --evaluate runs/controls/shuffle
```

This trains separate MLPs at depths 1, 2 and 4 and workspace readers at
depths 1 and 2. Compare with the four-round dynamic reader in `runs/norm`.
Each MLP starts with `h = MLP(x)` and reuses its weights for
`h = h + MLP(LayerNorm(x + h))` within each block. There is no exchange
between blocks. Population acts between workspace rounds, so the one-round
reader never splits or merges. Only the final answer is supervised.
Forced intermediate exits test the same weights at different depths.

### Frozen answer verification

Use the normalized four-round checkpoints and their `depths` outputs
above. Keep the same tokenizer, data order and CUDA precision. Use new
directories for the replay cache, trajectories and verifier weights.

```sh
python -m loops.contextual runs/musique runs/minilm runs/replay --replay
python -m loops.verifier runs/musique runs/replay runs/minilm runs/norm runs/traces
python -m loops.revisions runs/musique runs/traces runs/revisions
```

Replay checks every development answer and score against the original
forced exits for the dynamic and stopping readers. Training trajectories
retain source text and offsets for decoding. The verifier sees slot
summaries, contextual span endpoints, span log probability, the margin
over the next distinct start, length and round index. Labels are used
only for learning and evaluation. Protect the caches as dataset copies.

Each verifier regresses signed token F1 changes for all six ordered
earlier/later comparisons per question. Three folds grouped by normalized
question select the epoch count. The internal holdout selects the update
threshold and a reference among fixed exits and maximum span confidence.
The holdout may share answer strings with training. The scorer updates
its saved answer only on a distinct prediction above threshold.
All four rounds run even after a rejected update. Output JSON contains
zero-based retained indices at each round, keyed by question order.

### Answer-disjoint verifier controls

Use the same trajectories, normalized weights and replay cache. The
first command encodes the original inputs again and checks row order
against the trajectories. It stores 128 pooled BF16 blocks per question.

```sh
python -m loops.verifier runs/musique runs/replay runs/minilm runs/norm runs/evidence --evidence-for runs/traces
python -m loops.verifier_controls runs/musique runs/traces runs/evidence runs/controls-verifier
```

The internal holdout stays fixed. Connect training and holdout examples
by matching questions or shared answer strings, including aliases, after
trimming and lowercasing. Exclude components touching the holdout from
verifier fitting and keep components together for cross-validation.
The frozen readers retain their original training data.

- `matched` samples the same number of training rows without excluding
  shared answers and uses question-grouped folds.
- `v2` uses the full verifier on the restricted split.
- `v3` removes the two contextual span endpoints. Slot summaries, score
  statistics, span length and round remain.
- `v4` adds candidate-conditioned attention over frozen input blocks to
  the full verifier. The `swapped` evaluation rotates only this additional
  memory by half the development set, keeping the candidate stream fixed.

Each JSON records the selected threshold, reference rule and retained
indices. The split manifest includes a development mask excluding answer
strings shared with either the restricted fit set or holdout. The mask
does not affect fitting or threshold selection.

## Recurrent graph diagnostics

Use fresh output directories. Training requires CUDA. The graph generator
supplies parent references. Each model sees the same shuffled nodes and
binary prediction targets. The adaptive loss uses known node depths during
training. Evaluation needs only operations, edges and query indices.

```sh
python -m loops.reasoning runs/p0
python -m loops.reasoning runs/confirm --confirm
python -m loops.processors runs/processors
python -m loops.processors runs/masked --supervision adaptive
python -m loops.graph_memory runs/memory
python -m loops.graph_exit runs/p0 runs/exits
python -m loops.graph_observe data runs/inputs.pt
python -m loops.graph_observe runs/p0 runs/inputs.pt runs/observe
```

The two-argument observation command packs MNIST files under
`data/mnist` and the spoken-digit archive `data/digits.zip` using the
transfer readers. The three-argument command fits classifiers for operation
IDs, evaluates frozen checkpoints and measures one-observation policies.
The sensitivity policy requires a backward pass. The exit benchmark
times batches with completed examples physically removed.

JSON files contain per-seed metrics. Compare `query` at index depth minus
one for matched inference depth. Each entry of `repairs` and `breaks`
counts answer changes between adjacent rounds. The gradient diagnostic
uses a fresh full backward pass on the final query. Processor comparisons
match examples and optimizer updates. Parameter counts and runtime vary.

## Delayed arguments and operator composition

Use the packed digit inputs from the graph diagnostics and a new directory
for each CUDA run.

```sh
python -m loops.operator_bench runs/inputs.pt runs/operators
python -m loops.operator_bench runs/inputs.pt runs/consistent --regularize
```

Six signed coordinate transformations act on four real values. The training
generator excludes adjacent operations 0 then 1. Tests force this pair,
except for the in-distribution control `seen8`. The held pair can represent
the same function as a different program.

`Workspace.prepare(ids)` runs before arguments arrive. `answer(slot, x)`
receives only the saved tensor and new arguments. The repeat control keeps
the IDs, the Transformer caches encoder states and the remaining models
store 16 floats. The conditional MLP uses zero padding up to 64 positions.
Positions beyond eight are unused during training.

The operator learns a bilinear composition and a linear map from its slot
to a four-by-four transformation. The matrix control learns the primitives
with a fixed product rule. Both use a balanced reduction tree.
`--regularize` trains only the operator and adds squared error between
composed and sequential application of the two halves.

Accuracy requires maximum absolute coordinate error at most 0.1.
`all32` requires all arguments to pass. Donor scores include only targets
separated by more than 0.2 and are null for empty comparisons.
`primitive_replay` bypasses composition with the same weights.
Timing includes preparation in both batched and sequential totals.
Bytes measure only the retained tensor. Digit classifiers supply individual
argument coordinates for the frozen input-transfer test.

## Composition and storage controls

```sh
python -m loops.composition runs/operators runs/composition
python -m loops.operator_policy runs/composition runs/policy
```

Use the unregularized checkpoints from the delayed-argument experiment.
The linear continuation runs compare joint updates, frozen primitive
embeddings and decoder, and an additional associativity loss. Structured
controls fit individual actions by least squares on single-action data.
The nonlinear task adds or subtracts the hyperbolic tangent of one
coordinate from its neighbor.

Each nonlinear slot implements `x A + tanh(x) B`. The approximate product
substitutes the original nonlinear features for the intermediate ones.
The hybrid adds a learned correction to the coefficients. The bounded
control assumes input coordinates in [-1, 1] and tests an analytical
local error bound before extending a segment. It also measures uniform
segments with the same per-program count. The local threshold does not
guarantee a bound on the final answer.

The policy learns from eight-operation programs. It scores balanced,
left and right reductions at one, two, four and eight retained segments.
It receives eight preliminary operator states before any arguments.
The dynamic variant applies Population to the planning states. Only the
chosen ordered segments are retained for execution. The number of planning
states differs from the number of executable segments. Policy utility
subtracts a per-segment penalty from accuracy. The oracle and best fixed
utilities are retrospective diagnostics.

## Learned operator boundaries

Run both suites in fresh directories on CUDA.

```sh
python -m loops.boundary_bench runs/boundaries
python -m loops.boundary_bench runs/boundary_transfer --transfer
```

A primitive is a signed matrix B acting as `x + f(x) B`. The controller
observes only the accumulated and incoming matrices. A cut saves the
current segment. A merge adds the matrices. Arguments arrive after
compilation. All training chains have length eight.

The analytical teacher supplies training decisions. The policy executes
independently at test time. Classification metrics use teacher prefixes,
while answer metrics use the policy's own decisions. The shared controllers
pool per-coordinate scores by maximum or log-sum-exp. Reward training
uses final accuracy minus 0.05 per retained segment, with either a fresh
model or an imitation checkpoint. The transfer suite permutes coordinate
names during imitation or provides individual coordinate conflict labels
to the shared classifier.

The fixed-budget comparison forces exactly half as many segments as
operations. The MLP, two-token GRU and two-token Transformer use 1,570
matrix multiply-accumulates per boundary each. This count excludes
elementwise operations, biases and normalization. Latency covers
compilation and batched application. Free-budget execution pads storage
to input length, so segment counts measure logical usage only.

Tests include a withheld ordered pair, reversed coordinates, sine in
place of tanh and branching paths with new coefficients. The activation
is supplied to the executor. These tests evaluate controller transfer
given primitive matrices and a fixed merge rule.

Use `python -m loops.boundary_bench runs/boundary_confirm --confirm` to
repeat reward-only training of the smooth shared policy on five additional
seeds. The paired branching tests change only coefficient magnitudes.
A CPU precision probe compares full and sign-only planning inputs with
float32 and float64 execution. It keeps the original coefficients for
execution and recomputes the reference in each precision.

## Inducing an operator from examples

Use fresh output directories on CUDA. The second command also requires
the packed digit inputs from the graph diagnostics.

```sh
python -m loops.induction runs/induced
python -m loops.induction_bench runs/induced runs/inputs.pt runs/induction_eval
```

A training task changes one of four coordinates by a signed linear and
quadratic function of another coordinate. Evaluation holds out directed
edges and a range of coefficient magnitudes. Only demonstration inputs
and outputs enter `Generator.induce(x, y)`. Its result can be passed
repeatedly to `apply_slot(slot, queries)` without the demonstrations.

Both generators pool unordered examples. The edge model scores all
coordinate pairs with shared weights and learns a basis for the update.
The pooled control reads whole vectors. The least-squares reference knows
the polynomial basis. Accuracy requires all coordinates within 0.1.
Noise affects demonstration outputs only. Dense perturbations also change
the target transformation.

Separate heads estimate whether an induced operator will answer at least
90% of a query batch correctly and whether parallel updates agree with
sequential execution on at least 95% of queries. Compatible operators
share a single sum of coefficients. Inverse evaluation uses the known
residual form with a reversed sign.

The digit transfer test restricts operations to signed addition on a
seven-value grid. Image and speech classifiers convert demonstrations
and new arguments into coordinates. Reported outputs are numeric.
Swapped controls rotate the inferred slots between tasks.

## Variable-width operator discovery

Prepare the [numeric workspace checkpoints](../baseline/README.md#operator-workspace)
and the digit adapter inputs. Run on CUDA with a new output directory.

```sh
python -m loops.graph_observe data runs/inputs.pt
python -m loops.discovery_bench runs/workspace runs/inputs.pt runs/discovery
```

[Discovery](discovery.py) fits residual updates on learned scalar features.
It starts with every off-diagonal connection between coordinates, without
enumerating subsets of sources. A shared network reweights a ridge fit
three times. A learned threshold masks groups of coefficients. The dense
control trains separately with one fit and the same threshold mechanism.
The ridge intervention uses one fit on the evaluated model's own features
without pruning. Compute differs between variants.

Training uses widths 4–6 and single updates, chains, forks and two-parent
joins. Tests include parallel updates, diamonds, many-to-one joins, widths
8 and 12, and two held-out function families. Only demonstration pairs
enter induction. Execution starts from fresh queries and uses width minus
one rounds. Each query must be within 0.1 on every coordinate. The graph
trace is used only for metrics. Slot counts group initial and recurrent
coefficients by ordered source and destination. Exact edge recovery also
requires the correct endpoints. Storage and execution remain dense.

The digit test uses the same discrete signed-addition protocol as operator
induction. The frozen processor receives classifier predictions and returns
numeric answers. Check clean inputs and shuffled programs before attributing
errors to a modality.

## Operator hypotheses

Use the CUDA checkpoints from [variable-width discovery](#variable-width-operator-discovery).
Each command below takes an existing checkpoint directory and a new output directory.

```sh
python -m loops.hypotheses runs/discovery runs/hypotheses
```

[Pruner](hypotheses.py) learns to remove links from frozen programs using
synthetic edge labels during training. At inference, the last quarter of
the demonstrations scores three fits by mean squared error. The alternatives
are learned pruning, the original sparse fit and a dense regression on the
same features. The chosen rule is applied to all examples. The fixed 0.05
threshold is a separate control. Oracle accuracy selects by true query
accuracy per task and serves only as an upper bound for selection.

## Scalar operator generation

```sh
python -m loops.primitive_bench runs/discovery runs/primitives
```

This [benchmark](primitive_bench.py) isolates one scalar transformation.
Training uses smooth residuals, waves and piecewise linear functions. Tests
add chirps, localized peaks and rational cubic functions. All models receive
the same examples and updates. Sizes, computation and stored state differ.

[Primitive](primitives.py) fits coefficients on twelve sinusoidal features.
Frequencies and phases can be shared, generated from examples or adjusted
relative to a shared initialization. The hypernetwork predicts coefficients
directly. The Transformer and Perceiver controls use attention to answer
queries from encoded demonstrations or latent states.

The adaptive policy tests the frozen two-feature Discovery basis on the last
quarter of the examples. If any absolute error exceeds 0.1, it builds a
twelve-feature program for that task. The threshold is fixed. The compact
and expanded programs are fitted separately. Misses and false alarms are
fractions of all tasks, using any error above 0.1 on 32 queries as failure.
The refit control exchanges features between tasks and refits coefficients
on the original examples. No graph labels enter this benchmark.

## Composing scalar operations

Run the [program benchmark](library_bench.py) on CUDA in a new directory.

```sh
python -m loops.library_bench runs/library
python -m loops.library_bench runs/library --memory-only
```

The second command reevaluates saved expansion models. [Library](library.py)
builds a four-coordinate residual program from demonstration pairs. Training
chains cycle through smooth, sinusoidal and piecewise linear updates.
Evaluation reverses the family order and also tests forks. Coordinates are
randomly permuted and the graph is hidden. Each query is correct if every
absolute coordinate error is at most 0.1.

The compact fit learns two features. The shared fit learns twelve sinusoidal
features. Expansion uses a verification fit on three quarters of the examples
and predicts a gated thirteenth feature from error and update statistics.
The gate is soft in training and hard in evaluation. Storage remains dense.
Memory stores coefficients fitted from separate single-operation examples.
Retrieval assumes at most one parent per output. The integrated path checks a
recalled program against demonstrations before deciding whether to fit anew.

The direct MLP and attention controls learn to predict residuals on the same
data. They have no regression solver. Forward cost estimates count matrix
products and approximate LU solves for 24 pairs and 32 queries. They omit
elementwise work, backward passes and offline bank construction.

## Classification across domains

Use Python 3.12 with the root dependencies and install the data readers.
Place the following files under a local input directory such as `runs/domains`.
Keep the source splits except where indicated.

| Source | Local files | Evaluation |
| --- | --- | --- |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | Rename the two data shards to `text-train.parquet`, `text-test.parquet` | Topic from the first 48 hashed words |
| [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) | Rename the plain_text shards to `image-train.parquet`, `image-test.parquet` | Class from 16 RGB patches |
| [Covertype](https://huggingface.co/datasets/mstz/covertype) | `covtype.data` | Seven classes, random 20% holdout with seed 717. Read 54 features and the last field as label, skipping the header |
| [ESC-50](https://huggingface.co/datasets/ashraq/esc50) | Rename the ordered shards to `esc0.parquet`, `esc1.parquet` | All five folds, excluding training clips whose source recording occurs in the held-out fold |
| [GRID](https://huggingface.co/datasets/ceaglex/VisualTTS_GRID) | `train.txt`, `test.txt`, rename videos.tar.gz to `grid.tar.gz` | Pool the lists, remove SP pauses and hold out speakers with IDs divisible by five |

```sh
python -m pip install numpy pyarrow pillow av
python -m loops.domains runs/domains numbers text image audio grid
python -m loops.tournament runs/domains runs/scores text numbers image audio
python -m loops.tournament runs/domains runs/speech joint speech video aligned
```

[Preparation](domains.py) decodes the GRID archive without extracting files.
Use a host with sufficient RAM for stacked video frames. Video uses 32
centered grayscale frames per utterance. Audio uses log spectral magnitudes.
[Training](tournament.py) fits separate classifiers and normalizes continuous
channels using training samples only. The joint model receives four tokens
per channel. The aligned variant instead averages both projected channels
at each of eight temporal positions. Each single-channel model receives eight. Report both the
fraction of completely correct sentences and mean accuracy across six words.
Swapping one channel, reversing frames or masking normalized inputs tests
whether predictions depend on each stream.

The five readers share input and output adapters within a task. Transition
runs two rounds with four fixed slots. The operator variant learns a shared
sinusoidal update with gated routing. These classifiers do not receive
demonstrations or use the numeric program bank. Cost estimates count core
matrix operations only, with one multiply and add counted as two FLOPs.
Parameter counts, wall time and non-matrix operations vary.

### Operators on continuous evidence

Use CUDA and a fresh output directory for each run. For the binary GQA
protocol, put the first four training shards and first validation shard of
[vikhyatk/gqa](https://huggingface.co/datasets/vikhyatk/gqa) in
`runs/gqa` under their original names. Supply a locally cached DINOv3
ConvNeXt Tiny checkpoint. Preparation requires Transformers with DINOv3
support, PyArrow, NumPy and Pillow. GRID uses the tensors and single-stream
MLP checkpoints from the classification commands above.

```sh
python -c 'from pathlib import Path; from loops.real_operators import prepare; prepare(Path("runs/gqa"), "facebook/dinov3-convnext-tiny-pretrain-lvd1689m")'
python -m loops.real_bench runs/gqa runs/gqa-programs
python -m loops.reliability runs/domains runs/speech runs/grid-programs
python -c 'from pathlib import Path; from loops.real_operators import compare_graph; compare_graph(Path("runs/graph-routers"))'
```

[Binary episodes](real_bench.py) group yes/no questions by initial word
(is, are, do, does). A supervised adapter maps pooled image features and
hashed question tokens to three coordinates. Each solver sees the same
frozen coordinates. Eight labeled demonstrations identify a program or
fit a new one. Observation adds sixteen more labeled examples. The policy
predicts accuracy from a four-example holdout within the initial eight,
with penalties of 0, 0.005 and 0.02 respectively. Evaluation computes all
actions for comparison, so action counts do not measure runtime savings.
Memory grows by one fitted program and its sign reversal per group.
Retention uses prefixes of this bank with frozen weights.

Scores average balanced episodes sampled with replacement across episodes.
The separate conjunction task uses the first two eligible questions per
image, known group indices and a second fitted operation on their scores.
These are derived tasks, not official GQA metrics. The scalar output has
no feedback into itself. Multi-step graph execution is tested separately.

[GRID calibration](reliability.py) trains a gate on training-set logits
using centered masks of 0, 8 or 24 audio frames and 0 or 12 video frames.
Evaluation uses unseen speakers and includes 16-frame masks. The separate
transfer test partitions each four-class word into two pairs and passes
video probabilities to a frozen speech program. Both classifiers already
share a supervised label order. This does not test unaligned latent spaces.

[Router controls](real_operators.py) keep the sinusoidal basis, ridge
solver, pruning, executor and memory protocol fixed. The Transformer
attends over candidate sources for each destination. It has a different
parameter count and compute cost. Dense binary induction skips iterative
feature reweighting.

To compare equally sized calibration sets drawn from seen or reserved
training recordings, retrain the two MLP readers on the remaining 80%.
The recording split may share training speakers. Test speakers stay separate.

```sh
python -c 'from pathlib import Path; from loops.reliability import compare_calibration; compare_calibration(Path("runs/domains"),Path("runs/calibration"))'
```
