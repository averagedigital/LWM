# LWM research manifesto

**Can a neural network learn to organize its own computation?**

A question may take ten words to ask and a hundred steps to solve. A long
document may require a single decision. We want the model to learn how much
work an input deserves, which pieces of evidence belong together, and when
a tentative answer needs another check.

Latent Workspace Model (LWM) explores a simple separation. The model develops
a solution in a shared space of continuous states. A readout turns that
solution into a prediction, a number, an action or a sequence of words.

## The architectural commitment

An encoder makes evidence available to the workspace. A controller chooses
which states to update and how they exchange information. A shared update
rule can run repeatedly with the same weights.

```text
evidence = encode(input)
state    = initialize(evidence)

while budget remains:
    action = control(state, evidence, budget)
    if action.halt: break
    state  = update(state, evidence, action)
    budget = budget - cost(action)

answer = readout(state)
```

**Reading a solution must not change it.** A preview may inspect any round.
With the same inputs, randomness and update budget, disabling previews must
leave the final state unchanged. Generated words never feed back into the
workspace. The cost of previews still counts when measuring latency.

## Seven principles to test

1. **Shared workspace.** Let a small set of states read from many input
   elements. Vary the number of states independently of input length.
2. **Latent reasoning.** Refine the states without emitting intermediate
   tokens. Check whether more rounds improve the solution on unseen inputs.
3. **Competing hypotheses.** Allow alternatives to coexist. Test whether
   they make different errors and whether choosing or combining them helps.
4. **Adaptive computation.** Learn depth, active width and connectivity.
   Count the cost of deciding what to compute, including routing and memory
   movement.
5. **Internal verification.** Let the model revisit uncertain decisions.
   Count both mistakes it corrects and correct answers it overturns. Check
   whether predicted confidence agrees with observed accuracy.
6. **Progressive readout.** Measure the quality available after each round.
   An early answer is provisional. Agreement across rounds alone cannot
   establish correctness.
7. **Parallel decoding.** For language, predict output length and let all
   positions read a common solution without requiring a generated prefix.
   Test coherence, factual fidelity and end-to-end speed against an
   autoregressive control.

## What would count as evidence?

Change the workspace while keeping the encoder, training data and readout
as comparable as possible. Compare one state with many, isolated states with
communicating states, and a single pass with repeated updates. Report both
matched parameter and matched compute comparisons. Measure wall time and
memory on the same hardware across multiple training seeds.

For image classification, compare the same visual features with simple
pooling and with a workspace. Include tasks where the answer depends on the
relationship between objects. For tabular regression, include a strong
tree-based baseline. For text and audio, check whether predictions change
when the relevant evidence changes.

Success on separate tasks establishes how well the architecture travels.
A stronger test of multimodality keeps the same learned core and requires
evidence from more than one modality. Remove or swap a source and measure
what the model loses.

Open-ended language generation is a long-term test. A convincing result
would preserve meaning and exact details, respond to changes in the prompt,
and produce coherent text at a competitive cost.

## What exists today

The [arithmetic](../arithmetic/README.md) and [graph](../v3/README.md)
experiments test specific forms of parallel computation. The
[answer-only benchmark](../v4/README.md) supplies operations and references
as input. The [scheduling experiments](../loops/README.md) use supervision
for local decisions. These experiments test parts of the design. Learning
the full policy from final outcomes, transferring one core across modalities
and generating unrestricted text in parallel remain open questions.
