"""Prepare classification tasks with a common tensor interface."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import re
import tarfile
import wave
from zlib import crc32

import torch
from torch.nn import functional as F


def grid_split(ids):
    if len(set(ids))!=len(ids):
        raise ValueError("duplicate recording")
    return [int(int(key.split("_")[0][1:])%5==0) for key in ids]


def tokens(text):
    words = re.findall(r"\w+",text.lower())[:48]
    return [1+crc32(w.encode())%32767 for w in words]+[0]*(48-len(words))


def normalize(x,train):
    std,mean = torch.std_mean(x[train],dim=(0,1),correction=0)
    return (x-mean)/std.clamp_min(1e-5)


def spectrum(samples,steps):
    spec = torch.stft(samples,512,hop_length=160,window=torch.hann_window(512),
                      return_complex=True).abs()
    spec = F.adaptive_avg_pool2d(spec[None],(64,steps))[0].T
    return (1+spec*100).log()


def decode(raw):
    import av
    import numpy as np
    frames,sound = [],[]
    with av.open(BytesIO(raw)) as media:
        for stream in media.streams:
            stream.cctx.thread_count = 1
        for f in media.decode():
            if isinstance(f,av.VideoFrame):
                frames.append(f.reformat(width=32,height=24,format="gray").to_ndarray())
            elif isinstance(f,av.AudioFrame):
                a = f.to_ndarray()
                if a.dtype==np.int16:
                    a = a.astype(np.float32)/32768
                sound.append(a.mean(0))
    video = torch.from_numpy(np.stack(frames)).float()/255
    video = video[torch.linspace(0,len(video)-1,32).round().long()]
    video = video-video.mean(0)
    audio = torch.from_numpy(np.concatenate(sound)).float()
    return video.flatten(1).numpy(),spectrum(audio,32).numpy()


def annotations(lines):
    labels = {}
    for line in lines:
        key,words = line.split("|")
        words = [v for v in words.split() if v!="SP"]
        if key in labels or len(words)!=6:
            raise ValueError(key)
        labels[key] = words
    return labels


def cover(a):
    if a.ndim!=2 or a.size(1)!=55 or not ((a[:,-1]>=1)&(a[:,-1]<=7)).all():
        raise ValueError("expected 54 features and a cover type from 1 to 7")
    split = torch.randperm(len(a),generator=torch.Generator().manual_seed(717))%5==0
    return [a[:,:-1].reshape(len(a),9,6)],a[:,[-1]].long()-1,split.long()


def grid(root):
    import numpy as np
    labels = annotations(line for split in ("train","test")
                         for line in (root/f"{split}.txt").read_text().splitlines())
    ids,features = [],[]
    with tarfile.open(root/"grid.tar.gz","r|gz") as archive, ProcessPoolExecutor(6) as pool:
        pending = []
        for item in archive:
            if not item.isfile() or not item.name.endswith(".mpg"):
                continue
            key = Path(item.name).stem
            if key not in labels:
                continue
            ids.append(key)
            pending.append(pool.submit(decode,archive.extractfile(item).read()))
            if len(pending)>=24:
                features.extend(f.result() for f in pending)
                pending.clear()
                if len(features)%1200==0:
                    print(len(features),flush=True)
        features.extend(f.result() for f in pending)
    if set(ids)!=set(labels):
        raise ValueError(f"{len(labels)-len(set(ids))} recordings missing")
    split = grid_split(ids)
    y = np.array([labels[i] for i in ids])
    target = np.stack([np.unique(col,return_inverse=True)[1] for col in y.T],1)
    return [torch.from_numpy(np.stack(v)) for v in zip(*features)],torch.tensor(target),torch.tensor(split)


def audio_split(fold,source,held):
    if held not in range(1,6) or fold.shape!=source.shape:
        raise ValueError("invalid ESC-50 fold")
    test = fold==held
    shared = torch.isin(source,source[test])
    return torch.where(~shared)[0],torch.where(test)[0]


def rows(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        yield from batch.to_pylist()


def prepare(root,task):
    import numpy as np
    if task=="grid":
        return grid(root)
    if task=="numbers":
        a = torch.from_numpy(np.loadtxt(root/"covtype.data",delimiter=",",skiprows=1,dtype=np.float32))
        return cover(a)
    x,y,split = [],[],[]
    if task=="audio":
        for i in range(2):
            for r in rows(root/f"esc{i}.parquet"):
                with wave.open(BytesIO(r["audio"]["bytes"])) as f:
                    if f.getnchannels()!=1 or f.getsampwidth()!=2:
                        raise ValueError("expected mono PCM16")
                    a = np.frombuffer(f.readframes(f.getnframes()),dtype="<i2")
                x.append(spectrum(torch.tensor(a,dtype=torch.float32)/32768,32))
                y.append(r["target"])
                split.append((r["fold"],r["src_file"]))
    else:
        from PIL import Image
        for i,name in enumerate(("train","test")):
            for r in rows(root/f"{task}-{name}.parquet"):
                if task=="text":
                    x.append(torch.tensor(tokens(r["text"])))
                else:
                    img = torch.tensor(np.asarray(Image.open(BytesIO(r["img"]["bytes"])))).float()/255
                    x.append(img.reshape(4,8,4,8,3).transpose(1,2).reshape(16,-1))
                y.append(r["label"])
                split.append(i)
    return [torch.stack(x)],torch.tensor(y)[:,None],torch.tensor(split)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("tasks",nargs="+",choices=("grid","text","numbers","image","audio"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    for task in args.tasks:
        xs,y,split = prepare(args.root,task)
        groups = split[:,0] if task=="audio" else split
        expected = [1,2,3,4,5] if task=="audio" else [0,1]
        if groups.unique().tolist()!=expected or min(y.amin(0))<0:
            raise ValueError("invalid labels or split")
        for a in xs:
            if not torch.isfinite(a).all() or len(a)!=len(y):
                raise ValueError("invalid input")
        print(task,groups.bincount(),y.amin(0),y.amax(0),[a.shape for a in xs],flush=True)
        torch.save((xs,y,split),args.root/f"{task}.pt")
