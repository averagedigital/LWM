"""Train prompt compression, then generate with the frozen Qwen decoder."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from latent.data import load
from latent.workspace import Slots, anchor, compress, prior


class Experiment:
    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
            attn_implementation="sdpa").eval().requires_grad_(False).cuda()
        self.slots = Slots(self.lm.config.hidden_size).cuda()
        template = self.tok.apply_chat_template([dict(role="user", content="__PROMPT__")],
                                                tokenize=False, add_generation_prompt=True)
        before, after = template.split("__PROMPT__")
        self.before, self.after = self.ids(before), self.ids(after)

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def pairs(self, rows):
        for prompt, answer in rows:
            ids = self.ids(prompt)
            if 16 < len(ids) <= 256:
                yield ids, (self.ids(answer) + [self.tok.eos_token_id])[:64]

    @torch.no_grad()
    def encode(self, ids):
        tokens = torch.tensor([self.before + ids], device="cuda")
        out = self.lm.model(input_ids=tokens, use_cache=True)
        return out.last_hidden_state[0, -len(ids):], out.past_key_values

    def memory(self, encoded, mode, positions=()):
        h, raw = encoded
        if mode == "full":
            return raw
        w = prior(h).softmax(-1) if mode == "fixed" else self.slots(h, int(mode))
        if positions:
            w = anchor(w, positions)
        short = DynamicCache(config=self.lm.config)
        for i, layer in enumerate(raw.layers):
            short.update(compress(layer.keys, w), compress(layer.values, w), i)
        return short

    def decode(self, tokens, cache, start):
        x = torch.tensor([tokens], device="cuda")
        pos = torch.arange(start, start+len(tokens), device=x.device)[None]
        return self.lm(input_ids=x, past_key_values=cache, position_ids=pos, use_cache=True)

    def loss(self, encoded, answer, mode):
        cache = self.memory(encoded, mode)
        out = self.decode(self.after + answer[:-1], cache, len(self.before)+len(encoded[0]))
        logits = out.logits[0, -len(answer):].float()
        return F.cross_entropy(logits, torch.tensor(answer, device=logits.device))

    @torch.inference_mode()
    def generate(self, prompt, mode, limit, numbers=False):
        ids = self.ids(prompt)
        if not ids or len(ids) > 256 or "<|" in prompt:
            raise ValueError("use 1–256 prompt tokens without control markers")
        positions = []
        if numbers:
            positions = [i for i, token in enumerate(ids) if any(c.isdecimal() for c in self.tok.decode([token]))]
        cache = self.memory(self.encode(ids), mode, positions)
        start = len(self.before) + len(ids)
        tokens = self.after
        result = []
        for _ in range(limit):
            out = self.decode(tokens, cache, start)
            start += len(tokens)
            cache = out.past_key_values
            token = int(out.logits[0, -1].argmax())
            if token == self.tok.eos_token_id:
                break
            result.append(token)
            tokens = [token]
        return self.tok.decode(result, skip_special_tokens=True)


def train(exp, train_rows, path):
    rng = random.Random(17)
    opt = torch.optim.AdamW(exp.slots.parameters(), lr=.0005)
    print("train", len(train_rows), "parameters", sum(p.numel() for p in exp.slots.parameters()))
    rng.shuffle(train_rows)
    for i, (q, a) in enumerate(train_rows):
        opt.zero_grad()
        loss = exp.loss(exp.encode(q), a, "3")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(exp.slots.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i % 50 == 0:
            print(i, loss.item(), grad.item(), torch.cuda.max_memory_allocated() / 1e9, flush=True)
    torch.save(exp.slots.state_dict(), path)


@torch.inference_mode()
def evaluate(exp, rows):
    if len(rows) < 2:
        raise ValueError("need distinct prompts for permutation control")
    for i, (q, a) in enumerate(rows):
        encoded = exp.encode(q)
        stats = {mode: float(exp.loss(encoded, a, mode)) for mode in ("fixed", "1", "3", "full")}
        stats["wrong"] = float(exp.loss(exp.encode(rows[i-1][0]), a, "3"))
        print(json.dumps(dict(index=i, tokens=len(q), target=len(a), **stats)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("weights", type=Path)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", type=Path)
    action.add_argument("--evaluate", type=Path)
    action.add_argument("--ask")
    p.add_argument("--limit", type=int, default=96)
    p.add_argument("--numbers", action="store_true", help="reserve slots for numeric tokens during generation")
    args = p.parse_args()
    if args.numbers and args.ask is None:
        p.error("--numbers requires --ask")
    torch.manual_seed(17)
    torch.cuda.set_per_process_memory_fraction(.65)
    exp = Experiment(args.model)
    if args.train:
        if args.weights.exists():
            p.error("use a new weights file")
        train(exp, list(exp.pairs(load(args.train)[0])), args.weights)
    else:
        exp.slots.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        exp.slots.eval()
        if args.evaluate:
            evaluate(exp, list(exp.pairs(load(args.evaluate)[1])))
        else:
            print(exp.generate(args.ask, "3", args.limit, args.numbers))
