"""Frozen core comparisons at a fixed depth on stratified tabular splits."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tabular.regression import standardize
from transfer.vision_tabular import frozen


def benchmark(folder):
    from sklearn.datasets import load_iris, load_wine, load_breast_cancer
    from sklearn.model_selection import train_test_split

    for loader in (load_iris, load_wine, load_breast_cancer):
        x, y = loader(return_X_y=True)
        for seed in (17, 29, 41):
            train, test, labels, truth = train_test_split(x, y, test_size=.2, stratify=y, random_state=seed)
            train, test = standardize(torch.tensor(train).float(), torch.tensor(test).float())
            train, test = train.cuda(), test.cuda()
            labels, truth = torch.tensor(labels).cuda(), torch.tensor(truth).cuda()
            source = torch.load(folder / f"priced-{seed}.pt", map_location="cpu", weights_only=True)
            for name, state in (("random", None), ("vision", source)):
                model = frozen(x.shape[1], seed, state, classes=len(set(y))).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=.002)
                for _ in range(100):
                    opt.zero_grad()
                    loss = F.cross_entropy(model(train)[-1].output, labels)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.inference_mode():
                    z = model(test)[-1].output
                    ce = F.cross_entropy(z, truth)
                    if not torch.isfinite(ce):
                        raise RuntimeError("nonfinite cross entropy")
                    print(json.dumps(dict(dataset=loader.__name__, seed=seed, core=name,
                                          correct=int((z.argmax(1) == truth).sum()),
                                          n=len(truth), ce=float(ce))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    torch.cuda.set_per_process_memory_fraction(.30)
    benchmark(parser.parse_args().folder)
