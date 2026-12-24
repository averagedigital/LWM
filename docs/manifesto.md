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
    action = control(state, evidence, quality_target, budget)
    if action.halt: break
    if action.request:
        evidence = extend(evidence, encode(retrieve(action.request)))
    state  = update(state, evidence, action)
    budget = budget - cost(action)

answer = readout(state)
```

**Reading a solution must not change it.** A preview may inspect any round.
With the same evidence, randomness and update budget, disabling previews must
leave the final state unchanged. Generated words never feed back into the
workspace. The cost of previews still counts when measuring latency.

## One core, interchangeable inputs and outputs

We aim to train a workspace that can keep its weights when the input or
output changes. An image encoder could supply evidence for a spoken answer.
An audio encoder could supply evidence for a text response. A spoken
question about a photograph could activate both encoders and a single
text readout.

```text
image encoder  ─┐                        ┌─ text readout
audio encoder  ─┼─ shared workspace ─────┼─ speech readout
text encoder   ─┘                        └─ segmentation mask
```

Each adapter must learn how to communicate with the core. To test transfer,
freeze a core trained on images and train an audio encoder and classifier
around it. Compare against a frozen random core and a model trained end to
end on the same audio data. Then hold out an input–output pairing during
training and test whether the learned adapters work together.

Modularity and sparsity are separate claims. A sparse implementation should
skip unused modules and inactive states. Measure the work actually avoided
and the cost of routing.

## A first answer and a reason to continue

The user may need a quick estimate, a verified answer or a precise boundary.
The controller should weigh the expected benefit of another step against
the requested quality, remaining time and cost. It can stop, spend more
computation on uncertain states, or seek missing evidence.

- **Refine with the same evidence.** For image segmentation, show a coarse
  mask first. A thumbnail may already be good enough. A cutout for print
  may justify more work around hair and thin edges. Recompute the mask
  from the updated workspace. The preview itself stays outside the loop.
- **Revise with new evidence.** For a question about a recent change, give
  a provisional answer only if useful. If a lookup is needed and available,
  report when it starts. Encode the retrieved material as new evidence,
  then show what changed and cite the source. If verification fails, make
  the remaining uncertainty explicit.

Measure time to the first useful result and time to the requested quality.
For masks, track both area overlap and boundary accuracy. For factual
answers, track whether the evidence supports each revision. Report how
often the budget runs out before the target is met.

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
