# group_split.py
# Re-split train/val so near-duplicate images (same leaf, shifted/rotated copies)
# always stay on the same side. External split is not touched.
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "splits"
VAL_FRAC = 0.15
THR = 6          # Hamming distance on 64-bit dHash: <= 6 = near-copy
SEED = 42

# ---------- load current train + val ----------
items = [tuple(x) for x in json.load(open(SPLITS / "train.json"))] + \
        [tuple(x) for x in json.load(open(SPLITS / "val.json"))]
print(f"{len(items)} images (train + val)")

def dhash(p, size=8):
    g = np.asarray(Image.open(p).convert("L").resize((size + 1, size)), dtype=np.int16)
    return int(np.packbits((g[:, 1:] > g[:, :-1]).flatten()).view(">u8")[0])

print("hashing ...")
H = np.array([dhash(p) for p, _ in items], dtype=np.uint64)
lut = np.array([bin(i).count("1") for i in range(256)], np.uint8)
popcount = lambda x: lut[x.view(np.uint8)].reshape(-1, 8).sum(1)

# ---------- union-find over near-duplicates ----------
parent = list(range(len(items)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i

cross_class = 0
print("grouping near-duplicates ...")
for i in range(len(items)):
    close = np.nonzero(popcount(H[i + 1:] ^ H[i]) <= THR)[0] + i + 1
    for j in close:
        if items[i][1] != items[j][1]:
            cross_class += 1          # same-looking image under two labels: keep separate, report
            continue
        a, b = find(i), find(int(j))
        if a != b:
            parent[b] = a

groups = defaultdict(list)
for i in range(len(items)):
    groups[find(i)].append(i)
sizes = Counter(len(g) for g in groups.values())
print(f"{len(groups)} groups | singletons {sizes[1]} | groups with copies {len(groups) - sizes[1]} "
      f"| largest group {max(sizes)}")
if cross_class:
    print(f"note: {cross_class} near-identical pairs carry DIFFERENT labels (possible label noise)")

# ---------- stratified split by GROUP ----------
rng = np.random.default_rng(SEED)
by_cls = defaultdict(list)
for g in groups.values():
    by_cls[items[g[0]][1]].append(g)

train, val = [], []
for c in sorted(by_cls):
    gs = by_cls[c]
    rng.shuffle(gs)
    n_cls = sum(len(g) for g in gs)
    target = round(n_cls * VAL_FRAC)
    n_val = 0
    for g in gs:
        dest = val if n_val < target else train
        dest += [items[i] for i in g]
        if dest is val:
            n_val += len(g)

# ---------- save (backup old split) ----------
for n in ("train", "val"):
    shutil.copy(SPLITS / f"{n}.json", SPLITS / f"{n}_old_random.json")
json.dump(train, open(SPLITS / "train.json", "w"))
json.dump(val, open(SPLITS / "val.json", "w"))

# ---------- verify ----------
th = np.array([H[items.index(x)] for x in train], dtype=np.uint64)
idx = {x: k for k, x in enumerate(items)}
th = H[[idx[x] for x in train]]
leak = sum(bool((popcount(th ^ H[idx[x]]) <= THR).any()) for x in val)
ct, cv = Counter(c for _, c in train), Counter(c for _, c in val)
print(f"\nnew split: train {len(train)} | val {len(val)} | val images with near-copy in train: {leak}")
for c in sorted(ct):
    print(f"  {c:40s} train {ct[c]:4d} | val {cv[c]:3d}")
print("\nold split backed up as splits/train_old_random.json, splits/val_old_random.json")