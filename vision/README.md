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

## CIFAR-100 scaling

Extract the [binary archive](https://www.cs.toronto.edu/~kriz/cifar.html)
under `runs/vision`. Training requires CUDA with BF16 support.

```sh
python -m vision.scaling runs/vision/cifar-100-binary runs/vision/cifar
python -m vision.scaling runs/vision/cifar-100-binary runs/vision/cifar --measure
```

Use a fresh output directory for training. At each width a Transformer and
16-slot workspaces with one or four rounds train for 12 epochs with matched
batches and flips across three seeds. Only the final round is supervised.
The JSON lines include correct fine labels out of 10,000. Run measurement
separately on an idle GPU for FP32 batch timings and incremental memory
as defined above. Equal updates do not imply equal FLOPs.

## Image questions

Place the original [COCO](https://cocodataset.org/#download) archives
`val2017.zip`, `annotations_trainval2017.zip` and [VQA v2](https://visualqa.org/download.html)
archives `v2_Questions_Val_mscoco.zip`, `v2_Annotations_Val_mscoco.zip`
in one directory. Use CUDA and a fresh output directory.

```sh
python -m pip install -r vision/segmentation/requirements.txt
python -m vision.reasoning runs/vision/coco runs/vision/reasoning
```

The custom split uses 4,000 training and 1,000 held-out images at 64×64.
Each split balances labels by family. Generated questions use non-crowd
object counts (1, 2, 3+), unequal count comparisons, horizontal order of
single instances and box centers in quadrants. Human yes/no questions use
exact match against the VQA `multiple_choice_answer` field. Scores are specific to this
split. Compare each family against question-only accuracy and the same
model with cyclically permuted test images to check for language bias.
