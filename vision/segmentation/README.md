# Oxford-IIIT Pet

Extract the [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)
images and annotations archives into the same directory. Run from the
repository root with CUDA and the main PyTorch dependency.

```sh
python -m pip install -r vision/segmentation/requirements.txt
python -m vision.segmentation.train runs/pets runs/pets/model.pt --seed 17
```

Use a new checkpoint path. Training uses the official trainval split for six
epochs at 64×64. Evaluation reports species accuracy, breed accuracy and
global foreground IoU on the test split. Trimap borders are ignored.
The one-round control uses the same weights as the eight-round budget.

Four initial states can grow to sixteen. Between rounds a learned action
keeps a state, adds a projected child, or merges it into a learned recipient
by averaging. The least merge-prone state survives and split scores break
capacity conflicts. Batches use padding up to the largest live population.

Each task has a separate stop logit. Training weights task errors by exit
probability and charges 0.002 per pending task times one plus the fraction
of occupied slots. Training conditions the next round on soft survival
probabilities. Inference uses binary pending flags, decodes each task once,
and drops finished images. Shared attention and voting still run for all
remaining images. No prediction feeds back into the workspace.

The report includes mean exit steps, forced exit fractions at the cap,
mean births and merges per image, and the number of images with different
exit times across tasks. Forced exits do not indicate learned readiness.

## Depth and population controls

Use the same seed across controls and a separate path per run.

```sh
python -m vision.segmentation.train runs/pets runs/pets/free.pt --seed 17 --free
python -m vision.segmentation.train runs/pets runs/pets/fixed.pt --seed 17 --free --fixed
python -m vision.segmentation.depth runs/pets runs/pets/model.pt runs/pets/free.pt
python -m vision.segmentation.depth runs/pets runs/pets/fixed.pt --fixed
```

`--free` removes the work charge. `--fixed` keeps four states throughout.
Specify the same memory mode when probing a checkpoint, since weight files
contain tensors only. Training uses equal epochs and batches. The depth
probe holds all tasks open, pads both models to 16 slots and evaluates
all GRU rows and population proposals in both models. Only the dynamic
model accepts proposals. This matches dense matrix work during evaluation.
Packing costs, elapsed time and training compute can differ.

Each line reports species, breed and mask metrics at one forced depth.
`fixed` and `broken` count improvements and regressions relative to round
one. Mask changes use per-image IoU while the reported score uses global
IoU. `width` counts live states on average. A second pass uses soft pending
probabilities to estimate mean probability of reaching each round
(`reach`) with the final weights in evaluation mode.

## Uniform training and independent decision heads

Run these commands in order with a new output directory.

```sh
python -m vision.segmentation.refinement runs/pets runs/pets/uniform
python -m vision.segmentation.depth runs/pets runs/pets/uniform/uniform*.pt
python -m vision.segmentation.decisions runs/pets runs/pets/uniform
```

Uniform training keeps all three tasks pending and averages their losses
across eight rounds. Only final task labels are needed. The original stop
heads remain untrained. Ignore the soft reach field of the depth probe for
these checkpoints and use the decision heads for inference.

Each seed fits two independent sets of heads on frozen training contexts.
The value heads regress the current loss minus the next loss, scaled by the
training root mean square per task. A nonpositive estimate ends that task.
Images leave the batch once every task has finished. The selector minimizes
expected task loss under a softmax over rounds. At inference it retains each
task's highest-scoring context and always runs eight rounds. Both controls
keep the same task inputs to the core and decode the selected contexts once.

The report gives mean selected indices per task and mean executed rounds
per image. The first-round control uses the same frozen weights. The
`heads*.pt` files contain the value and selector state dictionaries.

## Joint stopping, selection and depth distillation

Use a fresh directory for the paired checkpoints. Both commands require CUDA.

```sh
python -m vision.segmentation.distill runs/pets runs/pets/paired
python -m vision.segmentation.budget runs/pets runs/pets/paired
```

The training command reserves about 20% of trainval within each breed
using seed 113. Each of three uniform models trains on the remaining images,
as do its value and selection heads. Two copies then receive two epochs of
one-round fine-tuning with identical batches and learning rate 0.0002.
The student adds mean squared error to the frozen teacher's lowest-loss
context per image and task, only when it improves on the first round.
The control uses task labels alone.

The benchmark picks a fixed round per task on the reserved validation set
using accuracy for species and breed and global foreground IoU for masks.
Ties favor earlier rounds. It evaluates these exits, first and last rounds,
both one-round copies, the individual heads and their combination on test.
Combined inference retains the highest-ranked context up to and including
each task's stopping round. The core continues until all tasks have stopped.

Each JSON line includes scores and mean chosen rounds in species, breed,
mask order. Work is mean executed rounds per image. The ms1 and ms128 pairs
give median and 95th percentile milliseconds per resident batch, with CUDA
synchronization around each call, 10 warmups and 100 timed calls. Images
are shuffled once with seed 113. Timings exclude loading and host transfers.

## Matched training steps

```sh
python -m vision.segmentation.convergence runs/pets runs/pets/comparison
```

Use a fresh output directory. CNN, Transformer and one-, four-, eight-round
and adaptive workspaces share the encoder design, data order and learning
rate schedule for each seed. Fixed depths supervise every round. Adaptive
training uses per-task stopping with zero compute penalty. After epoch 24
training stops when every model's validation IoU has improved by at most
0.005 over its prior peak in the last five epochs, or at epoch 40.
Final test scores use equal updates within each seed. Parameter counts and
compute differ. Adaptive records include mean exit rounds, mean shared
depth and forced first-round scores on the same weights.

## Recurrent depth and state diagnostics

Use two new output directories. Run training before the analysis command.

```sh
python -m vision.segmentation.rounds runs/pets runs/pets/rounds
python -m vision.segmentation.round_analysis runs/pets runs/pets/rounds runs/pets/heads
```

The seven configurations share the same train/validation partition, batch
order and 30, 26 and 29 epochs for seeds 17, 29 and 41. Only the terminal
round receives the task loss. Equal updates allow different amounts of work.

| Mode | Training depth |
| --- | --- |
| one, eight | Fixed at one or eight rounds |
| mixed | Uniform draw from one to eight per batch |
| conditioned | Mixed with a learned input shift from round, progress and budget |
| staged | Conditioned with the first half of epochs at one round |
| residual | Staged with a learned gate retaining the previous slot state |
| fixed | Staged with four slots and no population changes |

The analysis fits separate stopping, value and selection heads on frozen
training contexts. It replays exits on full traces with all tasks held open.
Selection can only access the prefix up to the chosen stop. The joint policy
uses value for stopping. Fixed task exits are selected on validation.
The heads are separate from the backbone's unused native stop modules.

Each JSON line gives species accuracy, breed accuracy and global mask IoU.
`budgets` runs the model at limits 1, 2, 4 and 8. `prefix` reads each step
of a single eight-round run. These differ when the model knows the budget.
`oracle_gap` uses per-image scores and ground truth for diagnosis only.
`probe` covers 128 validation images. Changes are measured before repacking,
births and merges refer to the transition into each round, and gradient
norms use the final task loss. Effective rank uses singular-value entropy.
Cosine similarity excludes padding and images with fewer than two live slots.

## Population and solution memory

Use three new output directories. The two population commands must use the
same mode flag. The last command needs the trained backbones only.

```sh
python -m vision.segmentation.rounds runs/pets runs/pets/pop --population
python -m vision.segmentation.round_analysis runs/pets runs/pets/pop runs/pets/heads --population
python -m vision.segmentation.solution_memory runs/pets runs/pets/pop runs/pets/memory
```

All modes use the staged depth schedule. Compare four fixed slots, keep
with split only, keep with merge only and unrestricted actions (`staged`).
Disabled actions are masked before the softmax. Two additional unrestricted
runs add 0.01 times the mean squared cosine between distinct live states
(`decorrelate`) or between task voting distributions (`votes`) on the
terminal round. Singleton workspaces incur no penalty.

The solution memory trains a separate write gate per task on pairs of
earlier and later training contexts. The lower task loss determines the
preferred context and the absolute loss difference weights each pair.
Inference starts with the first context. Each gate compares its saved
context to the current one and may replace it. The working slots evolve
independently for eight rounds. Only the saved contexts are decoded.
Each JSON line reports accuracy, global mask IoU and mean selected rounds
on validation and test.
