"""Common convolutional features and interchangeable aggregation layers."""
import torch
from torch import nn

from core.adaptive import Adaptive
from core.workspace import LatentWorkspace


class Classifier(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        if kind == "policy":
            self.block = Adaptive(64, 10)
            return
        self.head = nn.Linear(64, 10)
        if kind == "cnn":
            self.block = nn.Identity()
        elif kind == "mlp":
            self.block = nn.Sequential(nn.Linear(64, 448), nn.GELU(), nn.Linear(448, 64))
        elif kind == "transformer":
            self.block = nn.TransformerEncoderLayer(64, 4, 320, dropout=0., batch_first=True)
        elif kind in ("single", "lwm"):
            self.block = LatentWorkspace(64, 16)
        else:
            raise ValueError(kind)

    def features(self, x):
        return self.encoder(x).flatten(2).transpose(1, 2)

    def forward(self, x, rounds=4):
        features = self.features(x)
        if self.kind == "policy":
            return list(self.block.iterate(features, rounds))
        if self.kind in ("single", "lwm"):
            states = self.block.iterate(features, 1 if self.kind == "single" else rounds)
            return torch.stack([self.head(h.mean(1)) for h in states])
        return self.head(self.block(features).mean(1))[None]

    @torch.inference_mode()
    def adaptive(self, x, threshold=None, rounds=4):
        if self.training or rounds < 1:
            raise ValueError("eval mode and positive budget required")
        if self.kind == "policy":
            if threshold is not None:
                raise ValueError("learned policy has no manual exit threshold")
            return self.block.predict(self.features(x), rounds)
        if self.kind != "lwm" or threshold is None or not 0 <= threshold <= 1:
            raise ValueError("adaptive evaluation requires an eval-mode LWM and valid limits")
        evidence = self.features(x)
        state = self.block.initial(evidence)
        ids = torch.arange(len(x), device=x.device)
        result = evidence.new_empty((len(x), 10))
        steps = torch.empty_like(ids)
        for t in range(1, rounds+1):
            state = self.block.step(evidence, state)
            z = self.head(state.mean(1))
            result[ids], steps[ids] = z, t
            if t == rounds:
                break
            active = (z.softmax(-1).amax(-1) < threshold).nonzero().flatten()
            if not active.numel():
                break
            ids, evidence, state = ids[active], evidence[active], state[active]
        return result, steps
