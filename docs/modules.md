# LWM module map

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

## Learned decisions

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
