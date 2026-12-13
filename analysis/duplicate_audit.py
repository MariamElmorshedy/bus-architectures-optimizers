"""Duplicate audit of BUSI: exact duplicates (identical pixels) and near-duplicates
(Pearson r >= 0.98 between 32 x 32 grey-level thumbnails), joined into groups.

    python analysis/duplicate_audit.py path/to/Dataset_BUSI_with_GT

Prints the number of groups and compares them with data/splits.json.
Masks (*_mask*.png) are ignored.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import CLASSES, splits

THRESHOLD = 0.98


def image_files(root):
    root = Path(root)
    return sorted(f"{c}/{p.name}" for c in CLASSES for p in (root / c).glob("*.png") if "_mask" not in p.name)


def audit(root):
    root = Path(root)
    files = image_files(root)
    hashes, thumbs = [], []
    for f in files:
        im = Image.open(root / f).convert("L")
        a = np.asarray(im)
        hashes.append(hashlib.md5(a.tobytes() + str(a.shape).encode()).hexdigest())
        t = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=float).ravel()
        thumbs.append((t - t.mean()) / (t.std() + 1e-9))
    thumbs = np.array(thumbs)
    corr = thumbs @ thumbs.T / thumbs.shape[1]

    parent = list(range(len(files)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            if hashes[i] == hashes[j] or corr[i, j] >= THRESHOLD:
                parent[find(i)] = find(j)
    groups = {}
    for i, f in enumerate(files):
        groups.setdefault(find(i), []).append(f)
    return files, list(groups.values())


def main(root):
    files, groups = audit(root)
    clusters = [g for g in groups if len(g) > 1]
    mixed = [g for g in clusters if len({f.split("/")[0] for f in g}) > 1]
    print(f"{len(files)} images, {len(groups)} groups, {len(clusters)} clusters "
          f"({sum(map(len, clusters))} images), {len(mixed)} clusters with different labels")

    s = splits()
    reference = {}
    for f, g in zip(s["files"], s["groups"]):
        reference.setdefault(g, []).append(f)
    same = sorted(map(sorted, groups)) == sorted(map(sorted, reference.values()))
    print("identical to the groups in data/splits.json:", same)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Dataset_BUSI_with_GT")
