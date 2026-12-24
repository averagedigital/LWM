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
