# Latent workspace arithmetic pilot

Run all commands from the repository root.

Train a recurrent workspace to add two nonnegative integers below 100,000,000.
The decoder emits nine decimal digits, least significant first, including leading zeros.
Training and evaluation require CUDA. Unit tests run on CPU.

```sh
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
python -m arithmetic.experiment
python -m arithmetic.experiment --paired
python -m arithmetic.experiment --paired --decay
python -m arithmetic.critic
python -m arithmetic.adaptive
```

Each training command runs three seeds and three architectures. Checkpoints in
`runs/` are replaced on repeated runs of the same configuration. Metrics append
to `runs/results.jsonl`. Names encode paired input, seed, slot count and interaction.
The decay prefix denotes cosine learning rate decay.

One slot runs 16 updates. Eight slots run two rounds with shared weights.
Each paired slot gets a cyclic view of all digit pairs. Interaction adds a fixed
fraction of the preceding slot before each update. This matches the main
linear layer work but changes memory, input alignment and sequential depth.

The shared decoder uses either a blank embedding or the preceding digit.
The critic combines parallel scores with the generator's top two logits at
each step. It cannot restore an excluded candidate. Reported latencies use a
single example with synchronized CUDA timing. These tasks do not measure text
generation.

The adaptive evaluation reuses the same workspace and reads it serially
when any parallel digit has a maximum softmax score below 0.99. This threshold
is fixed. The score is not a calibrated probability. The carry stress set
forces a carry through the seven least significant positions.

## Learned controller

Run `python -m arithmetic.experiment --paired --decay` first for the comparison weights.

```sh
python -m arithmetic.train_controller
python -m arithmetic.train_controller --answer-only
python -m arithmetic.train_controller --answer-only --evaluate
```

The first command supervises dependencies and carries. The second trains
using only final sum digits and a penalty for requesting a message.
Both save three checkpoints in `runs/`. Use `--evaluate` to reuse them.
Evaluation prints one JSON record per seed and input group.

The controller has eight fixed column encodings. Each predicts a binary
message or opens a temporary lookup that follows learned source links until
it receives a binary value. Links are fixed after training. The active set
and lookup depth depend on the input. The zero boundary resolves immediately.
An unresolved dependency after seven hops raises an error.

`Controller(x)` takes an int64 tensor of shape (batch, 2) in the range
0 through 99,999,999. It returns nine digits and three counters per sample
for temporary lookups, maximum depth and total source reads. The counters
exclude encoding, final decoding and routing overhead. Use `dense=True` to
run all seven rounds for every column.
