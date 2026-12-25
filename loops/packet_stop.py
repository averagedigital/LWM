"""Compare equally sized stop probes on frozen state before and after a packet."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from loops.packets import KINDS, N, PacketNet, feedback, online, packets


@torch.no_grad()
def features(trace, version):
    after = trace["state"].detach()
    before = torch.cat((torch.zeros_like(after[:1]), after[:-1]))
    return tuple(torch.cat((h, version[..., None]), -1) for h in (before, after))


@torch.no_grad()
def interventions(model, batch):
    truth = feedback(batch)
    results = {}
    for case in ("fixed_read", "no_links", "no_population", "new_names"):
        m = deepcopy(model)
        start, records, version = batch[:3]
        if case == "fixed_read":
            m.selector.weight.zero_()
            m.selector.bias.fill_(m.trust.item())
        elif case == "no_links":
            m.core.router.weight.zero_()
            m.core.router.bias.zero_()
        elif case == "no_population":
            m.population.action.weight.zero_()
            m.population.action.bias.zero_()
        else:
            records = records.clone()
            records[..., 0] = (records[..., 0]+1) % N
        results[case] = online(m(start, records, version, None, False), *truth)
    return results


def run(weights, output):
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    for seed in (17, 29, 41):
        base = 1000000+seed*10000
        for kind in KINDS:
            model = PacketNet(kind, coupled=True)
            model.load_state_dict(torch.load(weights/f"{seed}-{kind}.pt", weights_only=True))
            model.eval().requires_grad_(False)
            torch.manual_seed(seed)
            probe = nn.Sequential(nn.Linear(17, 16), nn.GELU(), nn.Linear(16, 1))
            probes = nn.ModuleList([probe, deepcopy(probe)])
            opt = torch.optim.AdamW(probes.parameters(), lr=.015)
            for i in range(160):
                batch = packets(64, 8, 4, base+2000+i)
                trace = model(*batch[:3], None, False)
                inputs = features(trace, batch[2])
                y = feedback(batch)[2].float()
                loss = sum(F.binary_cross_entropy_with_logits(p(x).squeeze(-1), y) for p, x in zip(probes, inputs))
                opt.zero_grad()
                loss.backward()
                opt.step()
            for offset in (4024, 6000):
                batch = packets(512, 24, 4, base+offset)
                trace = model(*batch[:3], None, False)
                truth = feedback(batch)
                result = {"native": online(trace, *truth)}
                for name, p, x in zip(("before", "after"), probes, features(trace, batch[2])):
                    result[name] = online(dict(trace, stop=p(x).squeeze(-1)), *truth)
                if kind == "full" and offset == 6000:
                    result.update(interventions(model, batch))
                (output/f"{seed}-{kind}-{offset}.json").write_text(json.dumps(result, indent=2))
                print(seed, kind, offset, [round(v["joint"]*100, 1) for v in result.values()], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.weights, args.output)
