"""Binary operator induction on continuous evidence with interchangeable routers."""
from hashlib import sha256
from io import BytesIO

import torch
from torch import nn

from loops.domains import rows, tokens
from loops.library import Library


def binary(qa):
    for item in qa:
        if item["answer"] in ("yes","no"):
            q = item["question"]
            yield q.lower().split()[0], q, int(item["answer"]=="yes")


@torch.no_grad()
def prepare(root,encoder):
    import numpy as np
    from PIL import Image
    from transformers import AutoModel
    model = AutoModel.from_pretrained(encoder,local_files_only=True,use_safetensors=True).cuda().eval()
    mean = torch.tensor([.485,.456,.406],device="cuda")
    std = torch.tensor([.229,.224,.225],device="cuda")
    for path in sorted(root.glob("*_balanced-*.parquet")):
        images,keys,questions,features = [],[],[],[]
        def flush():
            x = torch.tensor(np.stack(images),device="cuda").float()/255
            features.append(model(((x-mean)/std).permute(0,3,1,2)).pooler_output.cpu())
            images.clear()
        for row in rows(path):
            qa = list(binary(row["qa"]))
            if not qa:
                continue
            raw = row["image"]["bytes"]
            questions.extend((len(keys),group,tokens(q)[:24],answer) for group,q,answer in qa)
            keys.append(sha256(raw).hexdigest())
            images.append(np.asarray(Image.open(BytesIO(raw)).convert("RGB").resize((224,224))))
            if len(images)==64:
                flush()
        if images:
            flush()
        torch.save((keys,torch.cat(features),questions),path.with_suffix(".pt"))
        print(path.name,len(keys),len(questions),flush=True)


class AttentionRoute(nn.Sequential):
    def forward(self,x):
        return super().forward(x.flatten(0,1)).reshape(*x.shape[:-1],1)


def make_solver(kind):
    m = Library("shared")
    m.dense = kind=="dense"
    if kind=="transformer":
        m.route = AttentionRoute(nn.Linear(3,8),nn.TransformerEncoderLayer(
            8,2,16,dropout=0.,batch_first=True),nn.Linear(8,1))
    elif kind not in ("shared","dense"):
        raise ValueError(kind)
    return m


def argument(x):
    return torch.cat((x,torch.zeros_like(x[:,:,:1])),2)


def fit_program(m,x,y):
    return m.induce(argument(x),torch.cat((x,y.unsqueeze(-1)),2),dense=m.dense)


def predict(m,w,q):
    return m.execute(w,argument(q),q.size(2))[-1,:,:,-1]


def select(scores,values):
    return values[torch.arange(len(values),device=values.device),scores.argmax(1)]


def compare_graph(output):
    from time import perf_counter
    import json
    from loops.library_bench import evaluate, reuse, train
    from loops.reasoning import SEEDS

    output.mkdir(parents=True)
    for seed in SEEDS:
        for kind in ("shared","transformer"):
            torch.manual_seed(seed)
            m = make_solver(kind).cuda()
            start = perf_counter()
            train(m,seed)
            m.eval().requires_grad_(False)
            tag = f"{seed}-{kind}"
            stats = dict(seconds=perf_counter()-start,params=sum(p.numel() for p in m.parameters()))
            stats.update(evaluate(m))
            stats["memory"] = reuse(m,output/f"{tag}-bank.pt")
            (output/f"{tag}.json").write_text(json.dumps(stats,allow_nan=False))
            torch.save(m.state_dict(),output/f"{tag}.pt")
            print(tag,stats["seconds"],stats["held"][-1],flush=True)
