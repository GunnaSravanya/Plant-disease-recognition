"""
cross_dataset.py - train EfficientNet-B0 on other dataset combinations.

--mode reverse : train on EXTERNAL (group-aware 85/15 split, 10 classes),
                 test on INTERNAL images (train+val) of the 10 shared classes.
--mode pooled  : train on INTERNAL train + 85% of EXTERNAL groups (16 classes),
                 validate on INTERNAL val + 15% of EXTERNAL groups.
                 NOTE: pooled scores are IN-DOMAIN; an independent 3rd dataset is needed
                 to claim generalization.

--aug trad   (default) strong traditional augmentation for all images
--aug tradv2 (pooled only) INTERNAL lab images get the exact tradv2 transform from
             traditional_augumentation/common.py (background swap etc.);
             EXTERNAL field images keep strong traditional augmentation
             (background swap needs a plain background).

Augmented copies (splits/dedup/external_groups.json) never cross train/val, and the
sampler balances classes AND distinct photos (each group counts once).

    python cross_dataset.py --mode reverse --seeds 0 1 2
    python cross_dataset.py --mode pooled --aug tradv2 --seeds 0 1 2
Results: runs/cross_dataset/<mode>[_tradv2]_efficientnet_b0_s<seed>/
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
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

# make traditional_augumentation/common.py importable (also inside DataLoader workers)
_TRAD_DIR = Path(__file__).resolve().parent.parent / "traditional_augumentation"
if str(_TRAD_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAD_DIR))


def find_root():
    p = Path(__file__).resolve().parent
    for q in [p, *p.parents]:
        if (q / "splits" / "classes.json").exists():
            return q
    sys.exit("project root not found")


ROOT = find_root()
OUT_ROOT = ROOT / "runs" / "cross_dataset"
IMG, EPOCHS, PATIENCE, BATCH = 224, 30, 7, 64
LR_BB, LR_HEAD, WD, LS = 1e-4, 1e-3, 1e-4, 0.1
WORKERS = 4
VAL_FRAC = 0.15
SPLIT_SEED = 12345            # same external split for every training seed
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ------------------------------------------------------------------ data
def load_classes():
    c = json.loads((ROOT / "splits" / "classes.json").read_text())
    if isinstance(c, dict):
        if all(isinstance(v, int) for v in c.values()):
            return [k for k, _ in sorted(c.items(), key=lambda kv: kv[1])]
        if "classes" in c:
            return list(c["classes"])
        return [c[k] for k in sorted(c, key=int)]
    return list(c)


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
        out.append((path, classes[lab] if isinstance(lab, int) else lab))
    return out


def load_internal(classes):
    return {s: parse_items(json.loads((ROOT / "splits" / f"{s}.json").read_text()), classes)
            for s in ("train", "val")}


def load_external_split():
    """Group-aware, class-stratified split of the external set. Returns lists of (path, name, group_key)."""
    g = json.loads((ROOT / "splits" / "dedup" / "external_groups.json").read_text())
    by_class = defaultdict(lambda: defaultdict(list))
    for it in g:
        by_class[it["label"]][it["group"]].append(it["path"])
    rng = random.Random(SPLIT_SEED)
    tr, va = [], []
    for name, groups in sorted(by_class.items()):
        keys = sorted(groups)
        rng.shuffle(keys)
        n_total = sum(len(v) for v in groups.values())
        n_val = 0
        for k in keys:
            if n_val < VAL_FRAC * n_total:
                va += [(p, name, f"ext{k}") for p in groups[k]]
                n_val += len(groups[k])
            else:
                tr += [(p, name, f"ext{k}") for p in groups[k]]
    return tr, va


class ImgDS(Dataset):
    """items: (path, label, source) ; source 'int' uses tf_int, 'ext' uses tf_ext."""

    def __init__(self, items, tf_int, tf_ext=None):
        self.items, self.tf_int, self.tf_ext = items, tf_int, tf_ext or tf_int

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y, src = self.items[i]
        img = Image.open(p).convert("RGB")
        return (self.tf_int if src == "int" else self.tf_ext)(img), y


def train_tf():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG, scale=(0.35, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomApply([transforms.RandomRotation(25)], p=0.5),
        transforms.ColorJitter(0.45, 0.45, 0.45, 0.03),
        transforms.RandomApply([transforms.GaussianBlur(7, (0.1, 2.5))], p=0.35),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])


def eval_tf():
    return transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def balanced_weights(items_with_groups):
    """weight = 1 / (distinct photos in class * copies of this photo) -> classes and photos balanced."""
    gsize = Counter(g for _, _, g in items_with_groups)
    photos = defaultdict(set)
    for _, y, g in items_with_groups:
        photos[y].add(g)
    return [1.0 / (len(photos[y]) * gsize[g]) for _, y, g in items_with_groups]


# ------------------------------------------------------------------ model / loops
def build(n):
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    return m


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            out.append(model(x.to(dev, non_blocking=True)).argmax(1).cpu())
    return torch.cat(out).numpy()


def report(name, y, p, cls_names, labels):
    acc = accuracy_score(y, p)
    f1 = f1_score(y, p, labels=labels, average="macro", zero_division=0)
    print(f"\n>> {name}: n {len(y)} | acc {acc:.4f} | macro-F1 {f1:.4f}")
    per = {}
    for c in labels:
        s = y == c
        if s.any():
            per[cls_names[c]] = float((p[s] == c).mean())
            print(f"   {cls_names[c]:34s} n {int(s.sum()):5d}  recall {per[cls_names[c]]:.3f}")
    return dict(n=int(len(y)), acc=float(acc), macro_f1=float(f1), recall=per)


def run(mode, aug, seed, dev):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    all_classes = load_classes()
    internal = load_internal(all_classes)
    ext_tr, ext_va = load_external_split()
    ext_classes = sorted({n for _, n, _ in ext_tr + ext_va}, key=all_classes.index)

    if mode == "reverse":
        cls = ext_classes
        tr, va = ext_tr, ext_va
        test = [(p, n) for s in ("train", "val") for p, n in internal[s] if n in cls]
    else:  # pooled
        cls = all_classes
        tr = ext_tr + [(p, n, f"int:{p}") for p, n in internal["train"]]
        va = ext_va + [(p, n, f"int:{p}") for p, n in internal["val"]]
        test = None

    idx = {n: i for i, n in enumerate(cls)}
    src = lambda g: "ext" if g.startswith("ext") else "int"
    tr_i = [(p, idx[n], g) for p, n, g in tr]
    va_items = [(p, idx[n], src(g)) for p, n, g in va]
    va_src = np.array([s for _, _, s in va_items])

    # ---- transforms
    tf_ext = train_tf()
    if aug == "tradv2" and mode == "pooled":
        import common                                        # traditional_augumentation/common.py
        tf_int = common.get_transform("tradv2", True)
        aug_note = "INTERNAL: tradv2 (common.py) | EXTERNAL: strong traditional"
    else:
        tf_int = tf_ext
        aug_note = "all images: strong traditional"

    tag = f"{mode}_tradv2" if (aug == "tradv2" and mode == "pooled") else mode
    name = f"{tag}_efficientnet_b0_s{seed}"
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.json").write_text(json.dumps(cls, indent=1))
    print(f"\n===== {name} | {len(cls)} classes | train {len(tr_i)} | val {len(va_items)}"
          f"{'' if test is None else f' | test {len(test)}'} =====")
    print(f"augmentation -> {aug_note}")

    w = balanced_weights(tr_i)
    sampler = WeightedRandomSampler(w, num_samples=len(tr_i), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    kw = dict(num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)
    dl_tr = DataLoader(ImgDS([(p, y, src(g)) for p, y, g in tr_i], tf_int, tf_ext),
                       BATCH, sampler=sampler, drop_last=True, **kw)
    dl_va = DataLoader(ImgDS(va_items, eval_tf()), 128, shuffle=False, **kw)

    model = build(len(cls)).to(dev)
    head = list(model.classifier.parameters())
    head_ids = {id(p) for p in head}
    bb = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": bb, "lr": LR_BB}, {"params": head, "lr": LR_HEAD}], weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=LS)

    y_va = np.array([y for _, y, _ in va_items])
    labels = list(range(len(cls)))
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
        acc = accuracy_score(y_va, p)
        hist.append(dict(epoch=ep, loss=tot / nb, val_acc=acc, val_f1=f1))
        print(f"ep {ep:2d} | loss {tot / nb:.4f} | val acc {acc:.4f} | val F1 {f1:.4f} | {time.time() - t0:.0f}s")
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stopping")
                break

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    res = {"mode": mode, "aug": aug, "seed": seed, "classes": cls, "history": hist}
    p = predict(model, dl_va, dev)
    res["val"] = report("validation (all)", y_va, p, cls, labels)
    if mode == "pooled":
        for s_ in ("int", "ext"):
            s = va_src == s_
            res[f"val_{s_}"] = report(f"validation - {'INTERNAL' if s_ == 'int' else 'EXTERNAL'} part",
                                      y_va[s], p[s], cls, sorted(set(y_va[s].tolist())))
    else:
        dl_te = DataLoader(ImgDS([(pp, idx[n], "int") for pp, n in test], eval_tf()), 128, shuffle=False, **kw)
        y_te = np.array([idx[n] for _, n in test])
        p_te = predict(model, dl_te, dev)
        res["test_internal"] = report("TEST on INTERNAL dataset (10 shared classes)", y_te, p_te, cls, labels)
        crop = np.array([cls[c].split("___")[0] for c in y_te])
        res["test_crop_acc"] = {str(c): float((p_te[crop == c] == y_te[crop == c]).mean()) for c in sorted(set(crop))}
        print("   per crop acc:", {k: round(v, 3) for k, v in res["test_crop_acc"].items()})
    (out / "results.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["reverse", "pooled"], required=True)
    ap.add_argument("--aug", choices=["trad", "tradv2"], default="trad")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    if a.aug == "tradv2" and a.mode == "reverse":
        print("note: tradv2 background swap needs plain backgrounds -> reverse uses strong traditional")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[cross_dataset] root {ROOT} | device {dev}")

    results = [run(a.mode, a.aug, s, dev) for s in a.seeds]
    key = "test_internal" if a.mode == "reverse" else "val"
    f1s = [r[key]["macro_f1"] for r in results]
    accs = [r[key]["acc"] for r in results]
    sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
    print(f"\n===== {a.mode} ({a.aug}): {key} over seeds {a.seeds} =====")
    print(f"macro-F1 {statistics.mean(f1s):.4f} ± {sd(f1s):.4f} | acc {statistics.mean(accs):.4f} ± {sd(accs):.4f}")
    if a.mode == "pooled":
        for s_ in ("int", "ext"):
            v = [r[f"val_{s_}"]["macro_f1"] for r in results]
            print(f"  {s_} val macro-F1 {statistics.mean(v):.4f} ± {sd(v):.4f}")


if __name__ == "__main__":
    main()