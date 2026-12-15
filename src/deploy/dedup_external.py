"""
Flip/rotation-invariant near-duplicate check INSIDE the external test set,
then re-evaluation of the final model on unique images only.

v2: LEADER clustering (no chaining) - an image joins a group only if it is
    within --thr of the group's leader (files named *orig* become leaders first).
    + bootstrap 95% CI of macro-F1 on the unique set.

Outputs
  runs/final_model/external_duplicate_groups.png   largest groups, members sampled across the group
  runs/final_model/external_dedup_results.json
  splits/dedup/external_groups.json                every image + group id
  splits/dedup/external_unique.json                one image per group

    python dedup_external.py            (default --thr 6)
    python dedup_external.py --thr 4
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plant_disease_model import PlantDiseaseModel
from select_best_model import OUT, ROOT, load_classes, load_external

SAVE = ROOT / "runs" / "final_model"
SPLIT_OUT = ROOT / "splits" / "dedup"
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
TRANSFORMS = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_90,
              Image.ROTATE_180, Image.ROTATE_270, Image.TRANSPOSE, Image.TRANSVERSE]


def dhash_variants(path, crop):
    g = Image.open(path).convert("L")
    w, h = g.size
    g = g.crop((int(w * (1 - crop) / 2), int(h * (1 - crop) / 2),
                int(w * (1 + crop) / 2), int(h * (1 + crop) / 2)))
    out = []
    for t in TRANSFORMS:
        v = g if t is None else g.transpose(t)
        a = np.asarray(v.resize((9, 8), Image.BILINEAR), dtype=np.int16)
        out.append((a[:, 1:] > a[:, :-1]).flatten())
    return np.packbits(np.stack(out), axis=1)          # (8 variants, 8 bytes)


def close_pairs(H, max_thr, chunk=48):
    n = len(H)
    base = H[:, 0, :]
    pairs = []
    for s in range(0, n, chunk):
        x = np.bitwise_xor(base[s:s + chunk, None, None, :], H[None, :, :, :])
        d = POP[x].sum(-1, dtype=np.int16).min(-1)
        for r, row in enumerate(d):
            i = s + r
            js = np.nonzero(row[i + 1:] <= max_thr)[0] + i + 1
            pairs += [(i, int(j), int(row[j])) for j in js]
    return pairs


def groups_leader(n, pairs, thr, order):
    """No chaining: every member is within thr of its group's leader."""
    nbr = defaultdict(dict)
    for i, j, d in pairs:
        if d <= thr:
            nbr[i][j] = d
            nbr[j][i] = d
    gid = [-1] * n
    for i in order:
        if gid[i] != -1:
            continue
        gid[i] = i
        for j in nbr[i]:
            if gid[j] == -1:
                gid[j] = i
    return gid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=int, default=6)
    ap.add_argument("--crop", type=float, default=0.8)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    classes = load_classes()
    items = load_external(classes)
    paths = [p for p, _ in items]
    y = np.array([t for _, t in items])
    n = len(items)
    print(f"external images: {n}")

    t0 = time.time()
    H = np.stack([dhash_variants(p, a.crop) for p in paths])
    print(f"hashed in {time.time() - t0:.0f}s")

    MAXT = max(8, a.thr)
    pairs = []
    for c in sorted(set(y.tolist())):
        idx = np.nonzero(y == c)[0]
        for i, j, d in close_pairs(H[idx], MAXT):
            pairs.append((int(idx[i]), int(idx[j]), d))

    # leaders: 'orig' files first, then by path
    order = sorted(range(n), key=lambda i: ("orig" not in Path(paths[i]).name.lower(), paths[i]))

    print("\n===== sensitivity (leader clustering) =====")
    print(f"{'thr':>4s} {'unique':>7s} {'unique %':>9s}   per class unique")
    for t in sorted({4, 6, 8, a.thr}):
        g = np.array(groups_leader(n, pairs, t, order))
        lead = g == np.arange(n)
        pc = " ".join(f"{classes[c].split('___')[1][:6]}:{int((lead & (y == c)).sum())}"
                      for c in sorted(set(y.tolist())))
        print(f"{t:4d} {lead.sum():7d} {100 * lead.mean():8.1f}%   {pc}")

    gid = np.array(groups_leader(n, pairs, a.thr, order))
    uniq = np.nonzero(gid == np.arange(n))[0]
    members = defaultdict(list)
    for i, g in enumerate(gid):
        members[int(g)].append(i)

    # ---- visual check: 6 largest groups, 6 members spread across each group
    big = sorted(members.values(), key=len, reverse=True)[:6]
    fig, ax = plt.subplots(len(big), 6, figsize=(12, 2.1 * len(big)))
    ax = np.atleast_2d(ax)
    for r, ms in enumerate(big):
        pick = [ms[k] for k in np.linspace(0, len(ms) - 1, min(6, len(ms))).astype(int)]
        for k in range(6):
            ax[r, k].axis("off")
            if k < len(pick):
                ax[r, k].imshow(Image.open(paths[pick[k]]).convert("RGB"))
        ax[r, 0].set_title(f"{classes[y[ms[0]]]}  (group size {len(ms)}; first = leader)",
                           fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(SAVE / "external_duplicate_groups.png", dpi=90)
    plt.close(fig)

    # ---- predictions
    m = PlantDiseaseModel(OUT)
    preds = []
    for s in range(0, n, 64):
        x = torch.stack([m.transform(Image.open(p).convert("RGB")) for p in paths[s:s + 64]])
        preds += m.probabilities(x).argmax(1).tolist()
    pred = np.array(preds)
    labels = sorted(set(y.tolist()))

    def f1(ix):
        return f1_score(y[ix], pred[ix], labels=labels, average="macro", zero_division=0)

    acc_all, f1_all = accuracy_score(y, pred), f1(np.arange(n))
    acc_u, f1_u = accuracy_score(y[uniq], pred[uniq]), f1(uniq)

    # bootstrap over unique images, stratified by class
    rng = np.random.default_rng(0)
    by_c = [uniq[y[uniq] == c] for c in labels]
    boots = []
    for _ in range(a.boot):
        ix = np.concatenate([rng.choice(b, len(b), replace=True) for b in by_c])
        boots.append(f1(ix))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    print(f"\n===== final model, leader thr {a.thr} =====")
    print(f"all images    : n {n:5d} | acc {acc_all:.4f} | macro-F1 {f1_all:.4f}")
    print(f"unique images : n {len(uniq):5d} | acc {acc_u:.4f} | macro-F1 {f1_u:.4f}  "
          f"(95% CI {lo:.3f}-{hi:.3f})")

    print(f"\n{'class':34s} {'n all':>6s} {'n uniq':>7s} {'dup %':>6s} {'acc all':>8s} {'acc uniq':>9s}")
    per_class = {}
    for c in labels:
        ia = np.nonzero(y == c)[0]
        iu = uniq[y[uniq] == c]
        aa, au = (pred[ia] == c).mean(), (pred[iu] == c).mean()
        per_class[classes[c]] = dict(n_all=int(len(ia)), n_unique=int(len(iu)),
                                     acc_all=float(aa), acc_unique=float(au))
        print(f"{classes[c]:34s} {len(ia):6d} {len(iu):7d} {100 * (1 - len(iu) / len(ia)):5.1f}% "
              f"{aa:8.3f} {au:9.3f}")

    SPLIT_OUT.mkdir(parents=True, exist_ok=True)
    (SPLIT_OUT / "external_groups.json").write_text(json.dumps(
        [{"path": paths[i], "label": classes[y[i]], "group": int(gid[i])} for i in range(n)], indent=1))
    (SPLIT_OUT / "external_unique.json").write_text(json.dumps(
        [{"path": paths[i], "label": classes[y[i]]} for i in uniq], indent=1))
    (SAVE / "external_dedup_results.json").write_text(json.dumps(dict(
        method="leader", thr=a.thr, crop=a.crop, n_all=n, n_unique=int(len(uniq)),
        acc_all=acc_all, f1_all=f1_all, acc_unique=acc_u, f1_unique=f1_u,
        f1_unique_ci95=[float(lo), float(hi)], per_class=per_class), indent=2))
    print(f"\nsaved -> {SPLIT_OUT}  and  {SAVE / 'external_duplicate_groups.png'}")


if __name__ == "__main__":
    main()