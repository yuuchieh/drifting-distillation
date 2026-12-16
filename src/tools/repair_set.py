"""Diagnosis: remove one visible defect of a distilled set, then re-evaluate it.

    python -m src.tools.repair_set --mode blur --set outputs/bloodmnist/dinov3_noise_ipc10 \\
        --data_dir data/bloodmnist/train --out_dir outputs/bloodmnist/dinov3_noise_blur_ipc10

Modes:
    ``blur``   Gaussian blur, one strength per class, chosen so that the class's
               mean sharpness equals that of real images.
    ``color``  per-channel histogram matching of every synthetic image to a
               randomly chosen real training image of its class.
    ``both``   ``color``, then ``blur``.

If accuracy rises after removing a defect, that defect was hurting the student.
This is an experiment on the cause, not a distillation method: ``color`` and
``both`` copy the color histogram of one real image per synthetic image.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from ..datasets import class_dirs, class_image_paths


def load(path: str, res: int | None = None) -> np.ndarray:
    """``[H, W, 3]`` float image in ``[0, 255]``; ``res`` resizes and center-crops like ``ClassFolder``."""
    img = Image.open(path).convert("RGB")
    if res is not None:
        scale = res / min(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
        left, top = (img.width - res) // 2, (img.height - res) // 2
        img = img.crop((left, top, left + res, top + res))
    return np.asarray(img, np.float32)


def sharpness(x: np.ndarray) -> float:
    """Mean absolute difference of neighboring pixels, vertical plus horizontal."""
    return float(np.abs(np.diff(x, axis=0)).mean() + np.abs(np.diff(x, axis=1)).mean())


def blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter(x, (sigma, sigma, 0)) if sigma > 0 else x


def match_sigma(images: list[np.ndarray], target: float) -> float:
    """Blur strength at which the mean sharpness of ``images`` drops to ``target`` (0 if already below)."""
    if np.mean([sharpness(x) for x in images]) <= target:
        return 0.0
    lo, hi = 0.0, 20.0
    for _ in range(20):
        mid = (lo + hi) / 2
        if np.mean([sharpness(blur(x, mid)) for x in images]) > target:
            lo = mid
        else:
            hi = mid
    return hi


def match_histogram(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Map each channel of ``x`` so that its value distribution equals that of ``ref``."""
    out = np.empty_like(x)
    for c in range(3):
        values, inverse, counts = np.unique(x[..., c], return_inverse=True, return_counts=True)
        quantiles = (np.cumsum(counts) - counts / 2) / x[..., c].size
        out[..., c] = np.quantile(ref[..., c], quantiles)[inverse].reshape(x.shape[:2])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", required=True, choices=["blur", "color", "both"])
    p.add_argument("--set", required=True, help="Distilled set to repair ({class:04d}/*.png).")
    p.add_argument("--data_dir", required=True, help="Real training images (ImageFolder).")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_real", type=int, default=200, help="Real images per class used to measure sharpness.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir):
        raise SystemExit(f"{args.out_dir} is not empty; choose another --out_dir")

    rng = np.random.default_rng(args.seed)
    log = {}
    print(f"{'class':<24}{'real':>8}{'before':>8}{'after':>8}{'sigma':>8}   (sharpness)")
    for c, name in enumerate(class_dirs(args.data_dir)):
        files = sorted(glob.glob(os.path.join(args.set, f"{c:04d}", "*.png")))
        if not files:
            raise SystemExit(f"no images for class {c} in {args.set}")
        images = [load(f) for f in files]
        res = images[0].shape[0]
        real = class_image_paths(args.data_dir, c)
        before = np.mean([sharpness(x) for x in images])
        sample = rng.choice(len(real), min(args.num_real, len(real)), replace=False)
        target = np.mean([sharpness(load(real[i], res)) for i in sample])

        if args.mode in ("color", "both"):
            refs = rng.choice(len(real), len(images), replace=len(real) < len(images))
            images = [match_histogram(x, load(real[i], res)) for x, i in zip(images, refs)]
        sigma = match_sigma(images, target) if args.mode in ("blur", "both") else 0.0
        images = [blur(x, sigma) for x in images]

        after = np.mean([sharpness(x) for x in images])
        print(f"{name:<24}{target:8.2f}{before:8.2f}{after:8.2f}{sigma:8.2f}", flush=True)
        log[name] = {"real": float(target), "before": float(before), "after": float(after), "sigma": sigma}
        out = os.path.join(args.out_dir, f"{c:04d}")
        os.makedirs(out)
        for f, x in zip(files, images):
            Image.fromarray(x.round().clip(0, 255).astype(np.uint8)).save(os.path.join(out, os.path.basename(f)))

    with open(os.path.join(args.out_dir, "repair.json"), "w") as f:
        json.dump({"config": vars(args), "sharpness": log}, f, indent=2)
    print(f"[{args.mode}] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
