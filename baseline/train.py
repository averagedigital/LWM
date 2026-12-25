"""Train the spoken motion reference and its matched control."""
import argparse
from pathlib import Path

import torch

from transfer.motion import evaluate, train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.data, args.output)
    evaluate(args.data, args.output)
