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
