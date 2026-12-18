"""
rice_loso.py - Stage 3: leave-one-source-out (LOSO) for rice, 4 shared classes
(Bacterial Leaf Blight, Brown Spot, Healthy, Leaf Blast).

Sources
  kaggle   : internal rice (splits/train.json, val.json)
  external : external rice (Sethy et al. + RiceLeafBD healthy), duplicate groups from splits/dedup
  paddy    : Paddy Doctor (dataset/third_dataset/Rice/<class>), duplicate groups computed here

For each held-out source: train on the other two (group-aware train/val), select the best
epoch on their validation images, then test ONCE on all images of the held-out source.
Sampler balances class x source x distinct photo.

    python rice_loso.py                 (3 folds, seed 0)
    python rice_loso.py --seeds 0 1 2
    python rice_loso.py --test paddy    (one fold only)
Results: runs/rice_loso/<test>_s<seed>/results.json, best.pt ; summary at the end
"""
import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_dataset import (BATCH, EPOCHS, LR_BB, LR_HEAD, LS, PATIENCE, ROOT, SPLIT_SEED, VAL_FRAC, WD, WORKERS,
                           ImgDS, build, eval_tf, load_classes, load_external_split, load_internal, predict,
                           report, train_tf)
from dedup_external import close_pairs, dhash_variants, groups_leader

RICE4 = ["Rice___Bacterial_Leaf_Blight", "Rice___Brown_Spot", "Rice___Healthy", "Rice___Leaf_Blast"]
SOURCES = ("kaggle", "external", "paddy")
PADDY_DIR = ROOT / "dataset" / "third_dataset" / "Rice"
PADDY_GROUPS = ROOT / "splits" / "dedup" / "paddy_groups.json"
OUT_ROOT = ROOT / "runs" / "rice_loso"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------------------------------------------------------ sources
def paddy_items():
    """(path, class, group) for Paddy Doctor; groups cached in splits/dedup/paddy_groups.json."""
    if PADDY_GROUPS.exists():
        return [tuple(x) for x in json.loads(PADDY_GROUPS.read_text())]
    items = []
    for d in sorted(p for p in PADDY_DIR.iterdir() if p.is_dir()):
        name = f"Rice___{d.name}"
        if name in RICE4:
            items += [(str(f), name) for f in sorted(d.rglob("*")) if f.suffix.lower() in IMG_EXT]
    print(f"  hashing {len(items)} Paddy Doctor images for duplicate groups (one time) ...")
    t0 = time.time()
    H = np.stack([dhash_variants(p, 0.8) for p, _ in items])
    y = np.array([n for _, n in items])
    pairs = []
    for c in sorted(set(y.tolist())):
        idx = np.nonzero(y == c)[0]
        pairs += [(int(idx[i]), int(idx[j]), d) for i, j, d in close_pairs(H[idx], 8)]
    gid = groups_leader(len(items), pairs, 6, list(range(len(items))))
    out = [(p, n, f"pd{g}") for (p, n), g in zip(items, gid)]
    PADDY_GROUPS.parent.mkdir(parents=True, exist_ok=True)
    PADDY_GROUPS.write_text(json.dumps(out))
    print(f"  done in {time.time() - t0:.0f}s: {len(set(gid))} distinct photos")
    return out


def group_split(items):
    by = defaultdict(lambda: defaultdict(list))
    for p, n, g in items:
        by[n][g].append((p, n, g))
    rng = random.Random(SPLIT_SEED)
    tr, va = [], []
    for n, groups in sorted(by.items()):
        keys = sorted(groups)
        rng.shuffle(keys)
        total = sum(len(v) for v in groups.values())
        nv = 0
        for k in keys:
            if nv < VAL_FRAC * total:
                va += groups[k]
                nv += len(groups[k])
            else:
                tr += groups[k]
    return tr, va


def load_sources():
    classes = load_classes()
    internal = load_internal(classes)
    ext_tr, ext_va = load_external_split()
    pd_tr, pd_va = group_split(paddy_items())
    keep = lambda lst: [x for x in lst if x[1] in RICE4]
    return {
        "kaggle": {"train": [(p, n, f"int:{p}") for p, n in internal["train"] if n in RICE4],
                   "val": [(p, n, f"int:{p}") for p, n in internal["val"] if n in RICE4]},
        "external": {"train": keep(ext_tr), "val": keep(ext_va)},
        "paddy": {"train": pd_tr, "val": pd_va},
    }


def balanced_weights(items):
    """items: (path, y, group, source). weight = 1/(sources in class * photos in class&source * copies)."""
    gsize = Counter(g for _, _, g, _ in items)
    photos = defaultdict(set)
    srcs = defaultdict(set)
    for _, y, g, s in items:
        photos[(y, s)].add(g)
        srcs[y].add(s)
    return [1.0 / (len(srcs[y]) * len(photos[(y, s)]) * gsize[g]) for _, y, g, s in items]


# ------------------------------------------------------------------ one fold
def run_fold(test_src, seed, sources, dev):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    idx = {n: i for i, n in enumerate(RICE4)}
    train_srcs = [s for s in SOURCES if s != test_src]

    tr = [(p, idx[n], g, s) for s in train_srcs for p, n, g in sources[s]["train"]]
    va = [(p, idx[n], g, s) for s in train_srcs for p, n, g in sources[s]["val"]]
    te = [(p, idx[n], g, test_src) for part in ("train", "val") for p, n, g in sources[test_src][part]]

    name = f"{test_src}_s{seed}"
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n===== LOSO rice | test on {test_src.upper()} | train on {' + '.join(train_srcs)} | seed {seed} =====")
    for s in train_srcs:
        c = Counter(RICE4[y].split('___')[1] for _, y, _, ss in tr if ss == s)
        print(f"  train {s:9s} {sum(c.values()):6d}  {dict(c)}")
    print(f"  val   {len(va):6d} | test {len(te):6d}  {dict(Counter(RICE4[y].split('___')[1] for _, y, _, _ in te))}")

    sampler = WeightedRandomSampler(balanced_weights(tr), num_samples=len(tr), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    kw = dict(num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)
    ttf = train_tf()
    dl_tr = DataLoader(ImgDS([(p, y, "int") for p, y, _, _ in tr], ttf, ttf), BATCH,
                       sampler=sampler, drop_last=True, **kw)
    dl_va = DataLoader(ImgDS([(p, y, "int") for p, y, _, _ in va], eval_tf()), 128, shuffle=False, **kw)
    dl_te = DataLoader(ImgDS([(p, y, "int") for p, y, _, _ in te], eval_tf()), 128, shuffle=False, **kw)

    model = build(len(RICE4)).to(dev)
    head = list(model.classifier.parameters())
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in hid], "lr": LR_BB},
                             {"params": head, "lr": LR_HEAD}], weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=LS)

    y_va = np.array([y for _, y, _, _ in va])
    labels = list(range(len(RICE4)))
    best, bad, hist = -1, 0, []
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        sched.step()
        p = predict(model, dl_va, dev)
        f1 = f1_score(y_va, p, labels=labels, average="macro", zero_division=0)
        hist.append(dict(epoch=ep, loss=tot / nb, val_acc=float(accuracy_score(y_va, p)), val_f1=float(f1)))
        print(f"ep {ep:2d} | loss {tot / nb:.4f} | val acc {hist[-1]['val_acc']:.4f} | val F1 {f1:.4f} | {time.time() - t0:.0f}s")
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stopping")
                break

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    p_va = predict(model, dl_va, dev)
    res = {"test_source": test_src, "train_sources": train_srcs, "seed": seed, "classes": RICE4, "history": hist}
    res["val"] = report(f"validation ({' + '.join(train_srcs)})", y_va, p_va, RICE4, labels)
    y_te = np.array([y for _, y, _, _ in te])
    p_te = predict(model, dl_te, dev)
    res["test"] = report(f"TEST on unseen source: {test_src.upper()}", y_te, p_te, RICE4, labels)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "classes.json").write_text(json.dumps(RICE4, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--test", choices=SOURCES, nargs="+", default=list(SOURCES))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[rice_loso] root {ROOT} | device {dev}")
    sources = load_sources()
    print("source sizes (images):", {s: len(v["train"]) + len(v["val"]) for s, v in sources.items()})

    allres = defaultdict(list)
    for seed in a.seeds:
        for t in a.test:
            allres[t].append(run_fold(t, seed, sources, dev))

    sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
    print("\n===== LOSO rice summary (macro-F1 over 4 classes) =====")
    print(f"{'test source':12s} {'trained on':22s} {'val F1':>7s} {'TEST F1':>8s} {'TEST acc':>9s} | recall BLB / Brown / Healthy / Blast")
    means = []
    for t, rs in allres.items():
        vf = [r["val"]["macro_f1"] for r in rs]
        tf = [r["test"]["macro_f1"] for r in rs]
        ta = [r["test"]["acc"] for r in rs]
        rec = [statistics.mean(r["test"]["recall"].get(c, 0) for r in rs) for c in RICE4]
        means.append(statistics.mean(tf))
        print(f"{t:12s} {' + '.join(rs[0]['train_sources']):22s} {statistics.mean(vf):7.3f} "
              f"{statistics.mean(tf):6.3f}±{sd(tf):.3f} {statistics.mean(ta):8.3f} | "
              + " / ".join(f"{x:.2f}" for x in rec))
    if len(means) > 1:
        print(f"\nmean TEST macro-F1 over held-out sources: {statistics.mean(means):.3f}")


if __name__ == "__main__":
    main()