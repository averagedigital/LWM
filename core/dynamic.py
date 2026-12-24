"""Variable-size recurrent state with learned keep, split and merge actions."""
import torch
from torch import nn


class Population(nn.Module):
    def __init__(self, width, capacity, *, actions="both"):
        super().__init__()
        if actions not in ("both", "split", "merge"):
            raise ValueError(actions)
        self.actions = actions
        self.capacity = capacity
        self.action = nn.Linear(width, 3)
        self.child = nn.Linear(width, width)
        self.destination = nn.Linear(width, width)

    def forward(self, h, valid):
        # At least one survivor per sample. Only survivors can receive merges.
        logits = self.action(h)
        if self.actions != "both":
            logits[..., 2 if self.actions == "split" else 1] = -torch.inf
        prob = logits.softmax(-1)
        merge = (logits.argmax(-1) == 2) & valid
        anchor = prob[..., 2].masked_fill(~valid, torch.inf).argmin(1, keepdim=True)
        merge = merge.scatter(1, anchor, False)
        keep = valid & ~merge
        score = self.destination(h) @ h.transpose(1, 2) / h.size(-1)**.5
        target = score.masked_fill(~keep[:, None], -torch.inf).softmax(-1)
        hard = torch.zeros_like(target).scatter(-1, target.argmax(-1, keepdim=True), 1.)
        route = hard + (target-target.detach())
        # Straight-through gradients for routing and membership.
        m = merge.float() + (prob[..., 2]-prob[..., 2].detach())*valid
        weights = (route*m[..., None]).transpose(1, 2)
        parent = (h + weights @ h)/(1+weights.sum(-1, keepdim=True))
        split = (logits.argmax(-1) == 1) & keep
        rank = prob[..., 1].masked_fill(~split, -1).argsort(descending=True, stable=True).argsort()
        split = split & (rank < self.capacity-keep.sum(1, keepdim=True))
        selected = torch.cat((keep, split), 1)
        values = torch.cat((parent, self.child(parent)), 1)
        gates = torch.cat((1-prob[..., 2], prob[..., 1]), 1)
        values = values*(1+(gates-gates.detach()))[..., None]
        count = selected.sum(1)
        mask = torch.arange(count.max(), device=h.device)[None] < count[:, None]
        result = h.new_zeros(*mask.shape, h.size(-1))
        result[mask] = values[selected]
        return result, mask, split.sum(1), merge.sum(1)
