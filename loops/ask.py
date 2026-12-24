"""Use the learned Russian vocabulary and query policy together on CPU."""
import argparse
from pathlib import Path

import torch

from loops.language import Reader
from loops.policy import Policy


def load(folder, seed):
    reader, policy = Reader(arity=True), Policy()
    for module, name in ((reader.words, f"reader-{seed}-1-arity"), (policy.core, "dynamic"),
                         (policy.actions, "actions")):
        module.load_state_dict(torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True))
    return reader.eval(), policy.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("question")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    reader, policy = load(args.folder, args.seed)
    with torch.inference_mode():
        x, q = reader.encode([args.question])
        out, stats = policy.execute(x, q)
        print(("Нет", "Да", "Не определено")[int(out.argmax(-1).item())])
        print({k: int(v.item()) for k, v in stats.items()})
