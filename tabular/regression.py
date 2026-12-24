"""Small-data regression check using the same adaptive core as vision."""
import json

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Adaptive, objective


def standardize(train, test):
    mean, std = train.mean(0), train.std(0, unbiased=False)
    if (std == 0).any():
        raise ValueError("constant training feature")
    return (train-mean)/std, (test-mean)/std


class Regressor(nn.Module):
    def __init__(self, columns):
        super().__init__()
        self.offset = nn.Parameter(torch.randn(columns, 32)*.2)
        self.slope = nn.Parameter(torch.randn(columns, 32)*.2)
        self.core = Adaptive(32, 1, slots=8)

    def features(self, x):
        return self.offset + self.slope*x[..., None]

    def forward(self, x):
        return list(self.core.iterate(self.features(x), 4))


def benchmark(seed):
    from sklearn.datasets import load_diabetes
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split

    x, y = load_diabetes(return_X_y=True, scaled=False)
    train, test, y, target = train_test_split(x, y, test_size=.2, random_state=seed)
    train, test = standardize(torch.tensor(train).float(), torch.tensor(test).float())
    y, target = torch.tensor(y).float(), torch.tensor(target).float()
    avg, scale = y.mean(), y.std()
    y = (y-avg)/scale
    for kind in ("ridge", "trees", "mlp", "free", "priced"):
        torch.manual_seed(seed)
        stats = {}
        if kind in ("trees", "ridge"):
            base = Ridge() if kind == "ridge" else HistGradientBoostingRegressor(random_state=seed)
            pred = torch.tensor(base.fit(train.numpy(), y.numpy()).predict(test.numpy()))
        else:
            n = train.size(1)
            model = nn.Sequential(nn.Linear(n, 96), nn.GELU(), nn.Linear(96, 96),
                                  nn.GELU(), nn.Linear(96, 1)) if kind == "mlp" else Regressor(n)
            model.cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            inputs, labels = train.cuda(), y.cuda()
            for _ in range(100):
                opt.zero_grad()
                z = model(inputs)
                loss = (F.mse_loss(z[:, 0], labels) if kind == "mlp"
                        else objective(z, labels, .002 if kind == "priced" else 0.))
                loss.backward()
                opt.step()
            model.eval()
            with torch.inference_mode():
                if kind == "mlp":
                    pred = model(test.cuda())[:, 0].cpu()
                else:
                    z, counts = model.core.predict(model.features(test.cuda()), 4)
                    pred = z[:, 0].cpu()
                    stats = {k: float(v.float().mean()) for k, v in counts.items()}
        err = pred*scale+avg-target
        print(json.dumps(dict(seed=seed, kind=kind, mae=float(err.abs().mean()),
                              rmse=float(err.square().mean().sqrt()), **stats)))


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(.30)
    for seed in (17, 29, 41):
        benchmark(seed)
