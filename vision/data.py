"""Fashion-MNIST IDX reader and deterministic test corruptions."""
import gzip
import struct

import torch
from torch.nn import functional as F


def read(folder, split, count):
    if split not in ("train", "t10k") or count <= 0:
        raise ValueError("invalid IDX split or count")
    images = gzip.decompress((folder / f"{split}-images-idx3-ubyte.gz").read_bytes())
    labels = gzip.decompress((folder / f"{split}-labels-idx1-ubyte.gz").read_bytes())
    if (images[:16] != struct.pack(">IIII", 2051, count, 28, 28)
            or labels[:8] != struct.pack(">II", 2049, count)
            or len(images) != 16+count*784 or len(labels) != 8+count or max(labels[8:]) > 9):
        raise ValueError("invalid IDX header, payload or class")
    x = torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8)
    return x.view(count, 1, 28, 28).float()/255, torch.tensor(list(labels[8:]))


def distort(x, mode):
    if mode == "noise":
        g = torch.Generator(device=x.device).manual_seed(307)
        return (x + .2*torch.randn(x.shape, generator=g, device=x.device)).clamp(0, 1)
    if mode == "blur":
        return F.avg_pool2d(x, 3, 1, 1)
    if mode == "contrast":
        return .4*x + .3
    if mode == "occlusion":
        z = x.clone()
        z[:, :, 9:19, 9:19] = 0
        return z
    if mode == "missing":
        z = x.clone()
        z[:, :, :, -7:] = 0
        return z
    raise ValueError(mode)
