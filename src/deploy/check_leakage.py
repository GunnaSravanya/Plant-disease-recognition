"""
check_leakage.py  -  Flip/rotation-invariant leakage check for the TRAINING data.

 1. effective size of the training set (distinct photos per class)
 2. val images that have a near-copy in train  -> final model val F1 with / without them
 3. external (unique) images that have a near-copy in train  -> test leakage

Needs (already created earlier):
  splits/train.json, splits/val.json, splits/classes.json
  splits/dedup/external_groups.json   (from dedup_external.py)
  models/final/                       (from select_best_model.py)

Saves: runs/final_model/leakage_report.json
       runs/final_model/leak_pairs_val.png        closest val-train pairs
       runs/final_model/leak_pairs_external.png   closest external-train pairs
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dedup_external import POP, close_pairs, dhash_variants, groups_leader
from plant_disease_model import PlantDiseaseModel
from select_best_model import OUT, ROOT, load_classes

SAVE = ROOT / "runs" / "final_model"
THRS = (4, 6, 8)
THR = 6


# ------------------------------------------------------------------ loading
def parse_items(data, classes):
    if isinstance(data, dict):
        data = data.get("items") or data.get("samples") or list(data.items())
    out = []
    for it in data:
        if isinstance(it, dict):
            path = next(it[k] for k in ("path", "file", "img", "image") if k in it)
            lab = next(it[k] for k in ("label", "class", "y", "target") if k in it)
        else:
            path, lab = it[0], it[1]
        name = classes[lab] if isinstance(lab, int) else lab
        out.append((path, classes.index(name)))
    return out


def load_split(stem, classes):
    f = ROOT / "splits" / f"{stem}.json"
    if not f.exists():
        names = [p.name for p in (ROOT / "splits").glob("*.json")]
        sys.exit(f"{f} not found. Files in splits/: {names}")
    return parse_items(json.loads(f.read_text()), classes)


def hashes(items, name):
    t0 = time.time()
    H = np.stack([dhash_variants(p, 0.8) for p, _ in items])
    print(f"  hashed {name:9s} {len(items):6d} images in {time.time() - t0:.0f}s")
    return H


# ------------------------------------------------------------------ matching
def cross_min(A, B, chunk=32):
    """For each image in A (original orientation): min Hamming distance to any image in B
    in any of its 8 flips/rotations, and the index of that B image."""
    base = A[:, 0, :]
    dmin = np.empty(len(A), np.int16)
    arg = np.empty(len(A), np.int64)
    for s in range(0, len(A), chunk):
        x = np.bitwise_xor(base[s:s + chunk, None, None, :], B[None])   # (c, NB, 8, 8)
        d = POP[x].sum(-1, dtype=np.int16).min(-1)                        # (c, NB)
        dmin[s:s + chunk] = d.min(1)
        arg[s:s + chunk] = d.argmin(1)
    return dmin, arg


def pair_grid(A_items, B_items, dmin, arg, out, top_name, n=8):
    order = np.argsort(dmin)[:n]
    fig, ax = plt.subplots(2, n, figsize=(2 * n, 4.6))
    for k, i in enumerate(order):
        ax[0, k].imshow(Image.open(A_items[i][0]).convert("RGB"))
        ax[1, k].imshow(Image.open(B_items[arg[i]][0]).convert("RGB"))
        ax[0, k].set_title(f"d={dmin[i]}", fontsize=9)
        ax[0, k].axis("off")
        ax[1, k].axis("off")
    fig.suptitle(f"closest pairs: top row = {top_name}, bottom row = train  (d = Hamming distance of 64)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    SAVE.mkdir(parents=True, exist_ok=True)
    classes = load_classes()
    train = load_split("train", classes)
    val = load_split("val", classes)

    groups_file = ROOT / "splits" / "dedup" / "external_groups.json"
    if not groups_file.exists():
        sys.exit("splits/dedup/external_groups.json not found - run dedup_external.py first")
    ext_groups = json.loads(groups_file.read_text())
    ext = [(g["path"], classes.index(g["label"])) for i, g in enumerate(ext_groups) if g["group"] == i]
    print(f"train {len(train)} | val {len(val)} | external unique {len(ext)}")

    Ht = hashes(train, "train")
    Hv = hashes(val, "val")
    He = hashes(ext, "external")
    yt = np.array([t for _, t in train])
    yv = np.array([t for _, t in val])
    ye = np.array([t for _, t in ext])
    report = {}

    # ---------------- 1. distinct photos in train
    print("\n===== 1. distinct photos in TRAIN (leader clustering, thr 6) =====")
    pairs = []
    for c in sorted(set(yt.tolist())):
        idx = np.nonzero(yt == c)[0]
        pairs += [(int(idx[i]), int(idx[j]), d) for i, j, d in close_pairs(Ht[idx], 8)]
    order = sorted(range(len(train)), key=lambda i: train[i][0])
    gid = np.array(groups_leader(len(train), pairs, THR, order))
    lead = gid == np.arange(len(train))
    report["train_distinct"] = {}
    print(f"{'class':34s} {'images':>7s} {'distinct':>9s} {'dup %':>6s}")
    for c in sorted(set(yt.tolist())):
        n, u = int((yt == c).sum()), int((lead & (yt == c)).sum())
        report["train_distinct"][classes[c]] = {"images": n, "distinct": u}
        print(f"{classes[c]:34s} {n:7d} {u:9d} {100 * (1 - u / n):5.1f}%")
    print(f"{'TOTAL':34s} {len(train):7d} {int(lead.sum()):9d} {100 * (1 - lead.mean()):5.1f}%")

    # ---------------- 2. val vs train
    print("\n===== 2. VAL images with a near-copy in TRAIN =====")
    dv, av = cross_min(Hv, Ht)
    same_v = yt[av] == yv
    for t in THRS:
        k = dv <= t
        print(f"thr {t}: {int(k.sum()):4d} / {len(val)} val images ({100 * k.mean():5.1f}%) "
              f"| same label {int((k & same_v).sum())}")
    pair_grid(val, train, dv, av, SAVE / "leak_pairs_val.png", "val")

    m = PlantDiseaseModel(OUT)

    def predict(items):
        out = []
        for s in range(0, len(items), 64):
            x = torch.stack([m.transform(Image.open(p).convert("RGB")) for p, _ in items[s:s + 64]])
            out += m.probabilities(x).argmax(1).tolist()
        return np.array(out)

    pv = predict(val)
    clean = dv > THR
    labs = sorted(set(yv.tolist()))
    f_all = f1_score(yv, pv, labels=labs, average="macro", zero_division=0)
    f_clean = f1_score(yv[clean], pv[clean], labels=labs, average="macro", zero_division=0)
    f_copy = (f1_score(yv[~clean], pv[~clean], labels=labs, average="macro", zero_division=0)
              if (~clean).any() else float("nan"))
    print(f"\nfinal model internal val macro-F1:")
    print(f"  all val images              n={len(val):4d}  F1 {f_all:.4f}")
    print(f"  val WITHOUT a train copy    n={int(clean.sum()):4d}  F1 {f_clean:.4f}")
    print(f"  val WITH a train copy       n={int((~clean).sum()):4d}  F1 {f_copy:.4f}")
    report["val"] = {
        "n": len(val),
        "with_copy_in_train": {str(t): int((dv <= t).sum()) for t in THRS},
        "f1_all": float(f_all), "f1_without_copies": float(f_clean), "f1_only_copies": float(f_copy),
        "n_without_copies": int(clean.sum()),
    }

    # ---------------- 3. external (unique) vs train
    print("\n===== 3. EXTERNAL (unique) images with a near-copy in TRAIN =====")
    de, ae = cross_min(He, Ht)
    same_e = yt[ae] == ye
    for t in THRS:
        k = de <= t
        print(f"thr {t}: {int(k.sum()):4d} / {len(ext)} ({100 * k.mean():5.2f}%) "
              f"| same label {int((k & same_e).sum())}")
    k = de <= THR
    if k.any():
        print("  per class at thr 6:",
              {classes[c]: int((k & (ye == c)).sum()) for c in sorted(set(ye[k].tolist()))})
    pair_grid(ext, train, de, ae, SAVE / "leak_pairs_external.png", "external")
    report["external_vs_train"] = {str(t): int((de <= t).sum()) for t in THRS}

    (SAVE / "leakage_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nsaved {SAVE / 'leakage_report.json'}")
    print(f"      {SAVE / 'leak_pairs_val.png'}")
    print(f"      {SAVE / 'leak_pairs_external.png'}")


if __name__ == "__main__":
    main()