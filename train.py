"""Train nedo with gradients of the physical objective."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from nedo.train import load_train_config, train
from nedo.train.resources import training_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/train"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Override total training steps")
    args = parser.parse_args()
    config = load_train_config(args.config)
    train(config, args.output, resume=args.resume, steps=args.steps, data_manifest=training_manifest(config.data))


if __name__ == "__main__":
    main()
