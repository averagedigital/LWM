# Tabular regression

Run from the root with the main PyTorch environment and CUDA.

```sh
python -m pip install -r tabular/requirements.txt
python -m tabular.regression
```

The benchmark uses the scikit-learn diabetes regression dataset. Three
80/20 splits use seeds 17, 29 and 41. Scaling is fitted on training rows
only. Predictions are scored in original units with MAE and RMSE.
Ridge regression, histogram gradient boosting and an MLP provide controls.

The feature encoder learns a separate vector offset and slope per column.
The [adaptive core](../docs/modules.md) uses eight slots with up to four
rounds. Each neural model gets 100 full-batch optimizer steps. The core
is trained from scratch here. This measures reuse of the architecture,
not transfer of vision weights.

## Frozen transfer

Run `python -m transfer.vision_tabular runs/vision/adaptive` after training
the [priced classifiers](../vision/README.md). Each pair shares initial input
and regression adapters. The frozen 16-slot core uses either random weights
or the corresponding visual checkpoint, including its stop policy. The
report includes forced fourth-round errors as a depth control.

## Classification transfer

Run `python -m transfer.classification runs/vision/adaptive` with the same
dependencies and priced checkpoints. Iris, Wine and Breast Cancer Wisconsin
use stratified 80/20 splits with seeds 17, 29 and 41. Fit feature scaling
on training rows. Both frozen cores receive matching fresh adapters and
100 full-batch AdamW steps. Training and evaluation read round four without
early exits. Each line gives the test count, correct count and mean cross
entropy. Splits within a dataset may overlap across seeds.
