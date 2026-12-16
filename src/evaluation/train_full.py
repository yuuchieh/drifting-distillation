"""Full-data upper bound for the hard-label evaluation.

Trains the same ResNet-18 with the same optimizer, schedule shape and
augmentation as ``train_dc``, but on the whole real training split instead of a
distilled set.  Only the number of epochs differs: an epoch here holds
thousands of images rather than ``ipc * classes``.

    python -m src.evaluation.train_full --dataset bloodmnist --out results/bloodmnist/val/full_seed42.json
"""

from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch

from .data import NUM_CLASSES, hard_exit, real_dir
from .dc_utils import ImageFolder, MultiEpochsDataLoader, ResNet, transform_imagenet
from .train_dc import train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default="bloodmnist", choices=["bloodmnist", "imagenette", "imagewoof"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--split", default="val", choices=["val", "test"], help="Real split to evaluate on.")
    p.add_argument("--out", required=True, help="Results JSON path.")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Same values as train_dc.
    args.lr, args.momentum, args.weight_decay, args.batch_size = 0.01, 0.9, 5e-4, 64
    args.mix_p, args.beta = 1.0, 1.0
    args.val_every = max(1, args.epochs // 20)
    if args.epochs % args.val_every:
        p.error(f"--epochs must be a multiple of {args.val_every}, so that the last epoch is evaluated")

    train_tf, test_tf = transform_imagenet(size=224)
    train_ds = ImageFolder(real_dir(args.data_root, args.dataset, "train"), train_tf)
    eval_ds = ImageFolder(real_dir(args.data_root, args.dataset, args.split), test_tf)
    assert train_ds.classes == eval_ds.classes and len(train_ds.classes) == NUM_CLASSES[args.dataset]
    loader_args = {"num_workers": args.workers, "persistent_workers": args.workers > 0, "pin_memory": True}
    train_loader = MultiEpochsDataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_args)
    eval_loader = MultiEpochsDataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, **loader_args)
    print(f"[full] {len(train_ds)} training images, {len(eval_ds)} {args.split} images, {args.epochs} epochs", flush=True)

    model = ResNet(len(train_ds.classes), norm_type="instance")
    best_acc, last_acc = train(args, model, train_loader, eval_loader)
    print(f"[full] best_top1={best_acc:.3f} final_top1={last_acc:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {"config": vars(args), "epochs": args.epochs, "best_top1": best_acc, "final_top1": last_acc}, f, indent=2
        )
    print(f"[full] wrote {args.out}", flush=True)
    hard_exit()  # persistent MultiEpochsDataLoader workers deadlock at teardown


if __name__ == "__main__":
    main()
