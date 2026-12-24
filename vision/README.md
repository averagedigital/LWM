# Fashion-MNIST classification

Use the main PyTorch environment with CUDA. From the project root, download
the official [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
archives and check the published checksums before training.

```sh
mkdir -p runs/vision/data
for file in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fL "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/$file" -o "runs/vision/data/$file"
done
python -m vision.train runs/vision/data runs/vision/fixed
python -m vision.evaluate runs/vision/data runs/vision/fixed
python -m vision.train runs/vision/data runs/vision/adaptive --policy
python -m vision.policy runs/vision/data runs/vision/adaptive
```

Training requires new output folders. All variants use the same convolutional
architecture and paired shuffles for six epochs over the training split,
with seeds 17, 29 and 41. The encoder is trained separately for each model.
The fixed comparison includes global pooling, a patch MLP, a Transformer
layer and workspaces trained for one or four passes. The four-pass run
averages classification losses across passes. Evaluation beyond four
passes tests extrapolation. A 90% confidence exit serves as a separate
control in the fixed comparison.

The learned models use 16 slots and up to four passes. The free and priced
variants use work prices 0 and 0.002. Neither receives target actions.
See the [core interface](../docs/modules.md) for the objective.

Each evaluation line reports counts over 10,000 test images. Perturbations
include Gaussian noise, blur, a central black square, contrast reduction
and removal of the rightmost quarter. The clean timing is median milliseconds
per batch of 256 resident images across five groups of ten passes after
warmup. Memory is incremental peak allocated MB. The policy report includes
exit counts, mean steps, updates and active links, plus the fraction that
requested another step at the cap. The random control computes expected
correct predictions over permutations of the measured exit rounds. It
preserves the round histogram, not necessarily the same number of slot updates.
