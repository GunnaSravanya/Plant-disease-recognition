"""
train_photo_gate.py - photo-quality gate: blur + brightness thresholds and a small
"close-up leaf vs field view" classifier (MobileNetV3-Small).

close-up    : internal train/val (all crops) + external rice/groundnut (external cotton
              excluded - it contains whole-plant/canopy photos)
field view  : Paddy Doctor canopy photos (group-aware split)
extra check : COT-AD cotton + Kenya groundnut (never trained on) should be ACCEPTED

Saves models/photo_gate/{gate.pt, gate_info.json} and copies it into
models/final/photo_gate and models/pooled/photo_gate (used by plant_disease_model.py).

    python train_photo_gate.py
"""
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_dataset import ROOT, WORKERS, ImgDS, load_classes, load_external_split, load_internal, predict
from plant_disease_model import quality_scores
from rice_loso import group_split, paddy_items

GATE_DIR = ROOT / "models" / "photo_gate"
THIRD = ROOT / "dataset" / "third_dataset"
CLASSES = ["closeup", "field_view"]
EPOCHS, BATCH, LR = 6, 64, 3e-4
MAX_POS = 9000
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_gate(pretrained=True):
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


def folder_images(path):
    return [str(f) for f in path.rglob("*") if f.suffix.lower() in IMG_EXT] if path.exists() else []


def main():
    random.seed(0)
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = load_classes()
    internal = load_internal(classes)
    ext_tr, ext_va = load_external_split()
    pd_tr, pd_va = group_split(paddy_items())
    not_cotton = lambda n: not n.startswith("Cotton___")

    pos_tr = [p for p, n in internal["train"]] + [p for p, n, _ in ext_tr if not_cotton(n)]
    pos_va = [p for p, n in internal["val"]] + [p for p, n, _ in ext_va if not_cotton(n)]
    random.shuffle(pos_tr)
    pos_tr = pos_tr[:MAX_POS]
    neg_tr = [p for p, _, _ in pd_tr]
    neg_va = [p for p, _, _ in pd_va]
    print(f"train: close-up {len(pos_tr)} | field view {len(neg_tr)}")
    print(f"val  : close-up {len(pos_va)} | field view {len(neg_va)}")

    tr = [(p, 0, "int") for p in pos_tr] + [(p, 1, "int") for p in neg_tr]
    va = [(p, 0, "int") for p in pos_va] + [(p, 1, "int") for p in neg_va]
    w = [0.5 / len(pos_tr)] * len(pos_tr) + [0.5 / len(neg_tr)] * len(neg_tr)
    sampler = WeightedRandomSampler(w, num_samples=2 * len(neg_tr), replacement=True,
                                    generator=torch.Generator().manual_seed(0))
    ttf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.02),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    etf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    kw = dict(num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)
    dl_tr = DataLoader(ImgDS(tr, ttf), BATCH, sampler=sampler, drop_last=True, **kw)
    dl_va = DataLoader(ImgDS(va, etf), 128, shuffle=False, **kw)

    model = build_gate().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    crit = nn.CrossEntropyLoss()
    y_va = np.array([y for _, y, _ in va])
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    best = -1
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
        bacc = balanced_accuracy_score(y_va, p)
        print(f"ep {ep} | loss {tot / nb:.4f} | val balanced acc {bacc:.4f} | "
              f"close-up kept {(p[y_va == 0] == 0).mean():.3f} | field view caught {(p[y_va == 1] == 1).mean():.3f} | {time.time() - t0:.0f}s")
        if bacc > best:
            best = bacc
            torch.save(model.state_dict(), GATE_DIR / "gate.pt")

    model.load_state_dict(torch.load(GATE_DIR / "gate.pt", map_location=dev))

    # ---- extra check: unseen close-up datasets should be accepted
    print("\n===== acceptance on data never used for the gate =====")
    checks = {"COT-AD cotton (close-up)": folder_images(THIRD / "Cotton"),
              "Kenya groundnut (close-up)": folder_images(THIRD / "Groundnut"),
              "external cotton (mixed, excluded from training)":
                  [p for p, n, _ in ext_tr + ext_va if n.startswith("Cotton___")]}
    accept = {}
    for name, paths in checks.items():
        if not paths:
            continue
        dl = DataLoader(ImgDS([(p, 0, "int") for p in paths], etf), 128, shuffle=False, **kw)
        p = predict(model, dl, dev)
        accept[name] = float((p == 0).mean())
        print(f"  {name:48s} n {len(paths):5d} | accepted as close-up {accept[name]:.1%}")

    # ---- calibrate blur / brightness on close-up training images
    print("\ncalibrating blur / brightness thresholds ...")
    sample = random.sample(pos_tr, min(2000, len(pos_tr)))
    q = [quality_scores(Image.open(p).convert("RGB")) for p in sample]
    sharp = np.array([d["sharpness"] for d in q])
    bright = np.array([d["brightness"] for d in q])
    info = {
        "arch": "mobilenet_v3_small",
        "classes": CLASSES,
        "img_size": 224, "mean": MEAN, "std": STD,
        "field_view_threshold": 0.5,
        "sharpness_min": float(np.percentile(sharp, 1)),
        "brightness_min": float(min(np.percentile(bright, 1), 50.0)),
        "brightness_max": float(max(np.percentile(bright, 99), 215.0)),
        "val_balanced_acc": float(best),
        "acceptance_unseen": accept,
        "note": "field-view examples are rice canopies (Paddy Doctor) only",
    }
    pd_q = [quality_scores(Image.open(p).convert("RGB")) for p in random.sample(neg_va, min(300, len(neg_va)))]
    print(f"  sharpness_min {info['sharpness_min']:.1f} | brightness {info['brightness_min']:.1f}-{info['brightness_max']:.1f}")
    print(f"  close-up train images failing blur check: {(sharp < info['sharpness_min']).mean():.1%} (by design ~1%)")
    print(f"  Paddy Doctor failing blur check: {np.mean([d['sharpness'] < info['sharpness_min'] for d in pd_q]):.1%}")
    (GATE_DIR / "gate_info.json").write_text(json.dumps(info, indent=2))

    for target in ("final", "pooled"):
        d = ROOT / "models" / target
        if d.exists():
            shutil.copytree(GATE_DIR, d / "photo_gate", dirs_exist_ok=True)
            print(f"copied gate -> {d / 'photo_gate'}")
    print(f"\nsaved {GATE_DIR}")


if __name__ == "__main__":
    main()