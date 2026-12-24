"""Standalone character-level workspace trained on human conversations."""
import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from latent.data import load


class Writer(nn.Module):
    def __init__(self, vocab, width=192):
        super().__init__()
        self.chars = nn.Embedding(vocab, width, padding_idx=0)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.slots = nn.Parameter(torch.randn(16, width) * .1)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mix = nn.MultiheadAttention(width, 4, batch_first=True)
        self.update = nn.GRUCell(width, width)
        self.decoder = nn.GRU(width, width, num_layers=2, batch_first=True)
        self.attend = nn.MultiheadAttention(width, 4, batch_first=True)
        self.output = nn.Linear(width, vocab)

    def encode(self, x):
        tokens, _ = self.encoder(self.chars(x))
        h = self.slots.expand(len(x), -1, -1)
        for _ in range(3):
            info = self.read(h, tokens, tokens, key_padding_mask=x.eq(0), need_weights=False)[0]
            shared = self.mix(h, h, h, need_weights=False)[0]
            h = self.update((info+shared).flatten(0, 1), h.flatten(0, 1)).reshape_as(h)
        return h

    def decode(self, h, y, state=None):
        decoded, state = self.decoder(self.chars(y), state)
        context = self.attend(decoded, h, h, need_weights=False)[0]
        return self.output(decoded + context), state

    def forward(self, x, y):
        return self.decode(self.encode(x), y)[0]


def pack(rows, alphabet, device):
    # 0 pad, 1 start, 2 end, 3 unknown
    ids = {c: i+4 for i, c in enumerate(alphabet)}
    def padded(texts):
        return nn.utils.rnn.pad_sequence([torch.tensor(t) for t in texts], batch_first=True).to(device)
    x = padded([[ids.get(c, 3) for c in q[:256]] for q, _ in rows])
    y = padded([[1]+[ids.get(c, 3) for c in a[:384]]+([2] if len(a)<=384 else []) for _, a in rows])
    return x, y


def losses(net, x, y):
    z = net(x, y[:, :-1])
    target = y[:, 1:]
    per_char = F.cross_entropy(z.transpose(1, 2), target, ignore_index=0, reduction="none")
    return per_char.sum(1) / target.ne(0).sum(1)


@torch.inference_mode()
def generate(net, alphabet, prompt):
    if not prompt.strip() or len(prompt) > 256:
        raise ValueError("use a nonempty prompt of at most 256 characters")
    device = net.slots.device
    x, _ = pack([(prompt, "")], alphabet, device)
    h = net.encode(x)
    state, token, chars = None, 1, []
    for _ in range(200):
        logits, state = net.decode(h, torch.tensor([[token]], device=device), state)
        logits[..., [0, 1, 3]] = -torch.inf
        token = int(logits.argmax(-1).item())
        if token == 2:
            break
        chars.append(alphabet[token-4])
    return "".join(chars)


def train(path, weights):
    train_rows, held = load(path)
    alphabet = sorted(set("".join(q+a for q, a in train_rows)))
    net = Writer(len(alphabet)+4).cuda()
    print(len(train_rows), len(held), len(alphabet), sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    rng = random.Random(17)
    x, y = pack(held, alphabet, "cuda")
    for epoch in range(20):
        rng.shuffle(train_rows)
        net.train()
        for i in range(0, len(train_rows), 32):
            a, b = pack(train_rows[i:i+32], alphabet, "cuda")
            opt.zero_grad()
            loss = losses(net, a, b).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if epoch in (0, 4, 9, 19):
            net.eval()
            with torch.inference_mode():
                correct = losses(net, x, y)
                wrong = losses(net, x.roll(1, 0), y)
                print(epoch+1, correct.mean().item(), wrong.mean().item(), int((correct < wrong).sum()))
    torch.save(dict(alphabet=alphabet, model=net.state_dict()), weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", type=Path)
    action.add_argument("--ask")
    args = p.parse_args()
    torch.manual_seed(17)
    if args.train:
        if args.weights.exists():
            p.error("use a new weights file")
        torch.cuda.set_per_process_memory_fraction(.4)
        train(args.train, args.weights)
    else:
        torch.set_num_threads(1)
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        alphabet = checkpoint["alphabet"]
        net = Writer(len(alphabet)+4)
        net.load_state_dict(checkpoint["model"])
        print(generate(net.eval(), alphabet, args.ask))
