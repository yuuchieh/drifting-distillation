"""Download BloodMNIST (224 px) and unpack it into ImageFolder directories.

    python -m src.tools.prepare_bloodmnist --root data

writes ``{root}/bloodmnist/{train,val,test}/{k}_{name}/{i:05d}.png`` with the
official MedMNIST+ splits.  The numeric prefix makes the sorted folder order,
which the rest of the code uses as the class index, equal to the MedMNIST label.

Data: MedMNIST+ (Yang et al., 2023), CC BY 4.0, https://zenodo.org/records/10519652
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from tqdm import tqdm

from ..download import _fetch

URL = "https://zenodo.org/records/10519652/files/bloodmnist_224.npz?download=1"
MD5 = "b718ff6835fcbdb22ba9eacccd7b2601"
CLASSES = (
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature_granulocyte",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
)
SPLITS = ("train", "val", "test")


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def unpack(npz_path: str, out: str) -> None:
    """Write every image of the MedMNIST ``.npz`` to ``out`` as lossless PNG."""
    tmp = out + ".part"  # renamed at the end, so an interrupted run is never mistaken for a full one
    shutil.rmtree(tmp, ignore_errors=True)
    with np.load(npz_path, allow_pickle=False) as data:
        for split in SPLITS:
            images, labels = data[f"{split}_images"], data[f"{split}_labels"].reshape(-1)
            dirs = [os.path.join(tmp, split, f"{k}_{name}") for k, name in enumerate(CLASSES)]
            for d in dirs:
                os.makedirs(d)

            def save(i: int, images=images, labels=labels, dirs=dirs) -> None:
                Image.fromarray(images[i]).save(os.path.join(dirs[int(labels[i])], f"{i:05d}.png"))

            with ThreadPoolExecutor(8) as pool:
                list(tqdm(pool.map(save, range(len(images))), total=len(images), desc=f"writing {split}"))
    os.replace(tmp, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="data", help="data root (the code's default --data_root)")
    ap.add_argument("--npz", default=None, help="use this already downloaded .npz instead of downloading")
    ap.add_argument("--keep_npz", action="store_true", help="keep the downloaded 1.5 GB archive")
    args = ap.parse_args()

    out = os.path.join(args.root, "bloodmnist")
    if os.path.isdir(out):
        print(f"{out} already exists, nothing to do.")
    else:
        npz = args.npz
        if npz is None:
            npz = _fetch(URL, os.path.join(args.root, "bloodmnist_224.npz"))
            if _md5(npz) != MD5:
                raise SystemExit(f"checksum mismatch: delete {npz} and run again")
        unpack(npz, out)
        if args.npz is None and not args.keep_npz:
            os.remove(npz)

    print(f"\n{'class':<24}" + "".join(f"{s:>8}" for s in SPLITS))
    total = dict.fromkeys(SPLITS, 0)
    for k, name in enumerate(CLASSES):
        counts = {s: len(os.listdir(os.path.join(out, s, f"{k}_{name}"))) for s in SPLITS}
        for s in SPLITS:
            total[s] += counts[s]
        print(f"{k}_{name:<22}" + "".join(f"{counts[s]:>8}" for s in SPLITS))
    print(f"{'total':<24}" + "".join(f"{total[s]:>8}" for s in SPLITS))


if __name__ == "__main__":
    main()
