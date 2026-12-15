"""Image coreset baselines: pick ``--ipc`` real images per class.

    python -m src.baselines.coreset_image --method random  --data_dir data/bloodmnist/train --out_dir outputs/bloodmnist/random_s0_ipc10
    python -m src.baselines.coreset_image --method herding --data_dir data/bloodmnist/train --out_dir outputs/bloodmnist/herding_ipc10

``random`` samples uniformly (``--seed``).  ``herding`` is deterministic: it
greedily matches the class mean of the backbone's CLS features.  Only herding
loads a backbone, so ``random`` needs no GPU.

Output: ``{out_dir}/{class_idx:04d}/{i:04d}.png`` at ``--res`` px, the same
layout and resolution as the distilled sets, so every evaluation reads it.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn as nn
import torchvision.utils as tvu
from torch import Tensor

from ..datasets import ClassFolder, class_dirs
from .herding import extract_features, herding_select


class _CenterCropped(nn.Module):
    """Center-crop to the extractor's input size, as distillation does for real images."""

    def __init__(self, extractor: nn.Module, size: int = 224):
        super().__init__()
        self.extractor, self.size = extractor, size

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        top, left = (x.shape[-2] - self.size) // 2, (x.shape[-1] - self.size) // 2
        return self.extractor(x[..., top : top + self.size, left : left + self.size])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--method", required=True, choices=["random", "herding"])
    p.add_argument("--data_dir", required=True, help="Real training images (ImageFolder).")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ipc", type=int, default=10, help="Images per class.")
    p.add_argument("--seed", type=int, default=0, help="Selection seed (random only).")
    p.add_argument("--backbone", default="dinov3", help="Feature space (herding only).")
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=8, help="Use 0 on Windows.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir):
        raise SystemExit(f"{args.out_dir} is not empty; choose another --out_dir")

    extractor = None
    if args.method == "herding":
        from ..extractors import get_extractor

        extractor = _CenterCropped(get_extractor(args.backbone, mode="cls")).to(args.device).eval()

    generator = torch.Generator().manual_seed(args.seed)
    chosen: dict[str, list[str]] = {}
    for c, name in enumerate(class_dirs(args.data_dir)):
        dataset = ClassFolder(args.data_dir, c, res=args.res)
        if len(dataset) < args.ipc:
            raise SystemExit(f"class {name} has only {len(dataset)} images, fewer than --ipc {args.ipc}")
        if extractor is None:
            idx = torch.randperm(len(dataset), generator=generator)[: args.ipc].tolist()
        else:
            feats, _ = extract_features(dataset, extractor, args.device, args.batch_size, args.num_workers)
            idx = herding_select(feats.float(), args.ipc)

        class_dir = os.path.join(args.out_dir, f"{c:04d}")
        os.makedirs(class_dir)
        for i, j in enumerate(idx):
            tvu.save_image(dataset[j][0], os.path.join(class_dir, f"{i:04d}.png"))
        chosen[name] = [os.path.basename(dataset.paths[j]) for j in idx]
        print(f"[{args.method}] class {c} ({name}): {args.ipc} of {len(dataset)} images", flush=True)

    with open(os.path.join(args.out_dir, "selection.json"), "w") as f:
        json.dump({"config": vars(args), "selected": chosen}, f, indent=2)
    print(f"[{args.method}] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
