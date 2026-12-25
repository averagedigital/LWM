"""Optional pretrained extractive QA reference on every supplied paragraph."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from loops.musique import SPAN, answers, encode, metric


def select(start, end, valid):
    if not valid.any() or not torch.isfinite(start[valid]+end[valid]).all():
        raise ValueError("no usable context scores")
    start = start.masked_fill(~valid, -torch.inf)
    end = end.masked_fill(~valid, -torch.inf)
    end = F.pad(end, (0, SPAN-1), value=-torch.inf).unfold(1, SPAN, 1)
    scores = start[..., None]+end
    row, index = divmod(scores.argmax().item(), SPAN*start.size(1))
    first, delta = divmod(index, SPAN)
    return row, first, first+delta


@torch.inference_mode()
def run(data, folder, output):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(folder, local_files_only=True,
                                                         use_safetensors=True).eval()
    rows = []
    before = perf_counter()
    for line in (data/"musique_ans_v1.0_dev.jsonl").open():
        row = json.loads(line)
        texts = encode(row).texts
        batch = tokenizer([row["question"]]*len(texts), texts, return_tensors="pt",
                          padding=True, truncation="only_second", max_length=320, stride=32,
                          return_offsets_mapping=True, return_overflowing_tokens=True)
        offsets = batch.pop("offset_mapping")
        mapping = batch.pop("overflow_to_sample_mapping")
        valid = torch.tensor([[v == 1 for v in batch.sequence_ids(i)] for i in range(len(mapping))])
        logits = model(**batch)
        i, a, b = select(logits.start_logits, logits.end_logits, valid)
        pred = texts[mapping[i]][offsets[i, a, 0]:offsets[i, b, 1]]
        rows.append([row["id"], pred, *metric(pred, answers(row))])
        if len(rows) % 400 == 0:
            print(len(rows), round(perf_counter()-before, 1), flush=True)
    stats = dict(em=sum(r[2] for r in rows)/len(rows), f1=sum(r[3] for r in rows)/len(rows),
                 ms=(perf_counter()-before)*1000/len(rows), parameters=sum(p.numel() for p in model.parameters()))
    print(stats)
    output.write_text(json.dumps(dict(stats, rows=rows), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.folder, args.output)
