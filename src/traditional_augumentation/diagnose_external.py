# diagnose_external.py
# 1) per-class external F1 / recall averaged over runs (baseline vs traditional)
# 2) where each external class goes (top confusions) for one run
# 3) side-by-side grid: train vs external images per shared class
import json
import random
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import CLASSES, EXT_S, RUN_ROOT, TRAIN_S, make_loaders, predict


def per_class_table():
    rows = []
    for p in RUN_ROOT.glob("*/external_class_report.json"):
        run = p.parent.name
        aug, model = run.split("_")[0], "_".join(run.split("_")[1:-1])
        for c, v in json.load(open(p)).items():
            if c in CLASSES:
                rows.append(dict(model=model, aug=aug, cls=c, f1=v["f1-score"],
                                 recall=v["recall"], precision=v["precision"]))
    df = pd.DataFrame(rows)
    t = df.groupby(["cls", "aug"])[["recall", "f1"]].mean().unstack().round(3)
    print("\n===== External per-class (mean over all finished runs) =====")
    print(t.to_string())
    t.to_csv(RUN_ROOT / "diag_per_class.csv")


def confusions(run):
    ck = torch.load(RUN_ROOT / run / "best.pt", map_location="cuda")
    name = ck["model"]
    if name == "resnet50":
        from train_resnet50 import build
    elif name == "efficientnet_b0":
        from train_efficientnet import build
    else:
        from train_mobilenetv3 import build
    model, _ = build(len(CLASSES))
    model.load_state_dict(ck["state_dict"])
    model.cuda()
    _, _, ex = make_loaders("baseline", 128)   # external images use the same eval transform for every method
    y, prob = predict(model, ex, torch.device("cuda"))
    pred = prob.argmax(1)

    print(f"\n===== Where external images go ({run}) =====")
    for c in sorted(set(y)):
        m = y == c
        cnt = np.bincount(pred[m], minlength=len(CLASSES)) / m.sum()
        top = np.argsort(-cnt)[:3]
        s = " | ".join(f"{CLASSES[k]} {cnt[k]:.0%}" for k in top if cnt[k] > 0.02)
        print(f"{CLASSES[c]:36s} (n={m.sum():5d}) -> {s}")


def grid(n=4, seed=0):
    random.seed(seed)
    tr, ex = defaultdict(list), defaultdict(list)
    for p, c in TRAIN_S:
        tr[c].append(p)
    for p, c in EXT_S:
        ex[c].append(p)
    shared = sorted(ex)
    fig, axes = plt.subplots(len(shared), 2 * n, figsize=(2 * 2 * n, 2.1 * len(shared)))
    for r, c in enumerate(shared):
        imgs = random.sample(tr[c], n) + random.sample(ex[c], n)
        for k, p in enumerate(imgs):
            a = axes[r, k]
            a.imshow(Image.open(p).convert("RGB"))
            a.axis("off")
            if k == 0:
                a.set_title(f"TRAIN  {c}", fontsize=7, loc="left")
            if k == n:
                a.set_title("EXTERNAL", fontsize=7, loc="left")
    plt.tight_layout()
    out = RUN_ROOT / "train_vs_external.png"
    plt.savefig(out, dpi=110)
    print("\nsaved", out)


if __name__ == "__main__":
    per_class_table()
    confusions(sys.argv[1] if len(sys.argv) > 1 else "traditional_resnet50_s0")
    grid()