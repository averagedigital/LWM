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
