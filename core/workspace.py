"""Recurrent latent slots over encoded evidence of any modality."""
from torch import nn
import torch


class LatentWorkspace(nn.Module):
    def __init__(self, hidden_dim=128, num_slots=16):
        super().__init__()
        if num_slots < 1:
            raise ValueError("at least one slot required")
        d = hidden_dim
        self.seed = nn.Parameter(torch.randn(num_slots, d) * .1)
        self.read = nn.MultiheadAttention(d, 4, batch_first=True)
        self.mix = nn.MultiheadAttention(d, 4, batch_first=True)
        self.update = nn.GRUCell(d, d)
        self.norm = nn.LayerNorm(d)

    def initial(self, evidence):
        return self.seed.expand(len(evidence), -1, -1)

    def step(self, evidence, state, padding=None):
        info = self.read(state, evidence, evidence, key_padding_mask=padding, need_weights=False)[0]
        shared = self.mix(state, state, state, need_weights=False)[0]
        h = self.update((info+shared).flatten(0, 1), state.flatten(0, 1))
        return self.norm(h.reshape_as(state))

    def iterate(self, evidence, rounds, padding=None):
        if rounds < 1 or evidence.ndim != 3 or evidence.size(1) == 0:
            raise ValueError("positive rounds and nonempty [batch, items, features] required")
        if padding is not None and padding.all(1).any():
            raise ValueError("each sample must have visible evidence")
        h = self.initial(evidence)
        for _ in range(rounds):
            h = self.step(evidence, h, padding)
            yield h

    def forward(self, evidence, rounds, padding=None):
        for state in self.iterate(evidence, rounds, padding):
            pass
        return state
