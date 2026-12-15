# check_duplicates.py
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent
train = json.load(open(root / "splits/train.json"))
val = json.load(open(root / "splits/val.json"))

def dhash(p, size=8):
    g = np.asarray(Image.open(p).convert("L").resize((size + 1, size)), dtype=np.int16)
    return int(np.packbits((g[:, 1:] > g[:, :-1]).flatten()).view(">u8")[0])

lut = np.array([bin(i).count("1") for i in range(256)], np.uint8)
popcount = lambda x: lut[x.view(np.uint8)].reshape(-1, 8).sum(1)

print("hashing ...")
th = np.array([dhash(p) for p, _ in train], dtype=np.uint64)
hits = Counter()
for p, c in val:
    if (popcount(th ^ np.uint64(dhash(p))) <= 6).any():
        hits[c] += 1
tot = Counter(c for _, c in val)
print(f"\nval images with a near-copy in train: {sum(hits.values())} / {len(val)}")
for c in sorted(tot):
    print(f"  {c:40s} {hits[c]:4d} / {tot[c]}")