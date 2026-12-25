# TESSERA module map

## Reference architecture

The [operator workspace](../baseline/README.md#operator-workspace) fits numeric
programs from demonstrations. Its [CPU memory API](../baseline/operators.py)
stores programs for reuse on new arguments. The [training benchmark](../loops/workspace_bench.py)
compares planners with a shared operator generator and executor.

The [spoken motion baseline](../baseline/README.md#spoken-motion) uses learned tracks and two rounds.
The segmentation reference is the multi-output adaptive workspace implemented by
[Pets](../vision/segmentation/model.py). Use the `adaptive` configuration of
[convergence](../vision/segmentation/convergence.py) for the
[matched training protocol](../vision/segmentation/README.md#matched-training-steps).
The [pinned implementation](https://github.com/averagedigital/TESSERA/tree/c45ebf4cd37ba9749bdad8a17e2b4b9891b63283)
defines the segmentation baseline. Its encoder and output shapes are specific to Oxford-IIIT Pet.

![One round of the adaptive segmentation core](tessera.svg)

1. **Read.** Each slot attends to encoded inputs conditioned on the tasks still open.
2. **Route.** A learned router selects directed links between slots. A separate gate
   selects which slots to update.
3. **Update.** A shared GRU combines the input read and incoming messages with
   the previous state. Inactive slots stay available to other slots.
4. **Read out.** Each task weights the slots and decides whether to decode.
   If any task remains open, the workspace can split or merge slots before
   the next round. Predictions never feed back into the core.

```text
64×64 RGB → CNN → 256 evidence vectors of width 64
                         ↓ + pending task embeddings
four learned slots → Transition → weighted summary per task
                        ↑                ↓
                        │         independent stop decisions
                        │                ├─ ready → decode once
                        └─ Population ←──┘  pending → another round
```

- [Transition](../core/adaptive.py) reads evidence with four attention heads.
  It selects directed links and slot updates, aggregates messages and applies
  a shared GRU cell with layer normalization. Skipped slots remain readable.
- [Population](../core/dynamic.py) keeps, splits or merges live slots between
  rounds. At least one survives. Capacity is 16. The same transition weights
  apply for up to eight rounds.
- Each task has its own slot weights, stop logit and decoder. Once a task
  exits, its prediction is final. Remaining tasks change the evidence through
  their pending flags. Decoded outputs never enter the recurrence. The mask
  decoder also reads the original spatial features.
- Train a `model = Pets()` instance with `model.loss(x, targets, rounds=8, price=0.)`. Each task's loss is
  weighted by its probability of reaching and exiting that round. Training
  uses soft survival probabilities. At inference `model.eval().predict(x, 8)`
  uses binary pending flags and forces any remaining exits on round eight.
  The separate six-epoch training command uses a different compute penalty.

### Decision heads and controls

[Value and Selector](../vision/segmentation/decisions.py) provide alternative
readouts for a frozen, uniformly supervised workspace. Value predicts the
next round's reduction in task loss. Selector ranks prior contexts per task.
Together they choose the highest-ranked context seen before or at the stop.
These heads use an all-tasks-pending trajectory. Attaching their checkpoints
to the independent-exit model changes the input distribution.

Use the matching `paired{seed}.pt` from the linked decision-head protocol.
Load `base` into `Pets` and each of `value` and `selector` into its own
`Scores` instance. With all modules in evaluation mode,
`route(base, x, 8, value=value)` uses learned stopping and
`route(base, x, 8, selector=selector)` uses the full history.
Passing both enables joint stopping and selection. The return values
are predictions, chosen rounds and stopping rounds.

Compare the native exits with a forced first round on the same weights.
For the [decision-head protocol](../vision/segmentation/README.md#joint-stopping-selection-and-depth-distillation),
compare against validation-selected fixed exits on its own backbone.
Compare distillation with a copy given the same fine-tuning without the
teacher loss. Report global foreground IoU, species and breed accuracy
separately across paired seeds. Latency is outside the quality criterion.

[Width scaling](../vision/scaling.py) and [image questions](../vision/reasoning.py)
use the fixed 16-slot `LatentWorkspace` with attention between slots.
Their measurements do not establish how the dynamic population scales.
The [tabular transfer](../transfer/classification.py) and adaptive
classification experiments use a separate `Adaptive` policy.

## Interfaces

The shared core takes encoded evidence shaped `[batch, items, features]`.
The task adapter decides what an item means. A visual item can be a patch
and a tabular item can be a feature. The transfer benchmark reuses frozen visual weights.

| Component | Source | Interface |
| --- | --- | --- |
| Fixed workspace | [core/workspace.py](../core/workspace.py) | `LatentWorkspace.iterate` yields states at every round. An optional boolean mask excludes padded evidence. |
| Adaptive computation | [core/adaptive.py](../core/adaptive.py) | `Adaptive.iterate` exposes per-slot predictions, gates and stop scores. `predict` removes finished samples. |
| Visual classification | [vision](../vision/README.md) | Image data, encoder, paired training and evaluation. |
| Adaptive classification | [vision/policy.py](../vision/policy.py) | Compare learned stopping, fixed passes, uniform voting and reassigned exit times. |
| Tabular regression | [tabular](../tabular/README.md) | Feature encoder, regression task and baselines. |
| Variable state count | [core/dynamic.py](../core/dynamic.py) | Split and merge states between recurrent updates. |
| Joint visual tasks | [vision/segmentation](../vision/segmentation/README.md) | Species, breed and foreground with separate exits. |
| Frozen transfer | [transfer/vision_tabular.py](../transfer/vision_tabular.py) | Compare visual and random cores with fresh tabular adapters. |
| Text experiments | [latent](../latent/README.md) | Character generation and optional frozen decoder experiments. |
| Earlier task-specific models | [arithmetic](../arithmetic/README.md), [v3](../v3/README.md), [v4](../v4/README.md), [loops](../loops/README.md) | Standalone benchmarks with their original import paths. |

## Single-output Adaptive policy

Slots read from the evidence at each round. Learned binary decisions select
incoming edges and GRU updates. An inactive slot retains its previous value
and remains readable. A learned scalar per slot weights its candidate output.
The stop head uses the weighted center and spread of the hidden states.
Output predictions never enter the next update.

Training uses the task label and an optional work penalty. The forward pass
uses discrete update and edge choices with softmax gradients. Stop probabilities
weight each round's loss by the probability of reaching and exiting that round.
The last allowed round takes any remaining probability. Inference uses the
higher-scoring stop action. The slot capacity, round limit and work price are
external settings. The work estimate adds one per round plus fractions of
updated slots and used edges. Routing scores and message products are dense.
Reduced update counts do not guarantee lower latency.

## Layout

Keep task-specific input adapters, training and evaluation together. Put
reusable computation in `core/`, tests in `tests/` and local data, metrics
and checkpoints under `runs/<task>/`. The [manifesto](manifesto.md)
describes the research goals and criteria for cross-modal transfer.
