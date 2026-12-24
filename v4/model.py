import torch
from torch import nn

from v3.models import Workspace


def encode_references(x):
    """Use a separate, fixed coordinate system for references in the challenge."""
    perm = torch.randperm(32, generator=torch.Generator().manual_seed(307)).to(x.device)
    key, left, right, op = x.split([32, 32, 32, 7], -1)
    return torch.cat((key, left[..., perm], right[..., perm], op), -1)


class Routed(Workspace):
    def __init__(self, mixing=False):
        super().__init__(adaptive=False, anchored=True)
        self.hard = False
        if mixing:
            self.mix = nn.Parameter(torch.zeros(32, 32))
        else:
            self.map_ref = nn.Linear(32, 32, bias=False)

    def decode_refs(self, encoded):
        refs = encoded[..., 32:96].reshape(*encoded.shape[:2], 2, 32)
        if self.hard:
            mapped = refs.index_select(-1, self.mix.argmax(1))
        elif hasattr(self, "mix"):
            mapped = refs @ (self.mix * 16).softmax(-1).T
        else:
            mapped = self.map_ref(refs)
        return torch.cat((encoded[..., :32], mapped.flatten(2), encoded[..., 96:]), -1)

    def iterate(self, encoded, depth):
        return super().iterate(self.decode_refs(encoded), depth)


def solve(stream):
    """Stop when all node decisions repeat. A negative step means budget exhaustion."""
    stream = iter(stream)
    previous = next(stream).argmax(-1)
    result = previous.clone()
    rounds = previous.new_full((len(previous),), -1)
    for step, logits in enumerate(stream, 1):
        current = logits.argmax(-1)
        active = rounds < 0
        result[active] = current[active]
        rounds[active & (previous == current).all(-1)] = step
        if (rounds >= 0).all():
            break
        previous = current
    return result, rounds
