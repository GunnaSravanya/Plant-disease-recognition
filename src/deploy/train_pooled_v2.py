"""
train_pooled_v2.py - pooled model v2: internal + external + Paddy Doctor rice (16 classes).
Internal lab images get tradv2 (common.py); external + Paddy Doctor get strong traditional.
Sampler balances class x source x distinct photo.

After training: packages the best seed to models/pooled_v2 (with photo gate) and tests it on the
independent third-dataset cotton (COT-AD) and groundnut (Kenya) images, with the gate.
Rice has no independent test left (Paddy Doctor is in training).

    python train_pooled_v2.py               (seed 0)
    python train_pooled_v2.py --seeds 0 1 2
"""
import argparse
import json
import random
import shutil
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_dataset import (BATCH, EPOCHS, LR_BB, LR_HEAD, LS, PATIENCE, ROOT, WD, WORKERS, ImgDS, build, eval_tf,
                           load_classes, load_external_split, load_internal, predict, report, train_tf)
from rice_loso import balanced_weights, group_split, paddy_items

RUNS = ROOT / "runs" / "pooled_v2"
OUT = ROOT / "models" / "pooled_v2"


def run(seed, dev):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    classes = load_classes()
    idx = {n: i for i, n in enumerate(classes)}
    internal = load_internal(classes)
    ext_tr, ext_va = load_external_split()
    pd_tr, pd_va = group_split(paddy_items())

    tr = ([(p, idx[n], f"int:{p}", "int") for p, n in internal["train"]] +
          [(p, idx[n], g, "ext") for p, n, g in ext_tr] +
          [(p, idx[n], g, "paddy") for p, n, g in pd_tr])
    va = ([(p, idx[n], f"int:{p}", "int") for p, n in internal["val"]] +
          [(p, idx[n], g, "ext") for p, n, g in ext_va] +
          [(p, idx[n], g, "paddy") for p, n, g in pd_va])

    name = f"pooled_v2_efficientnet_b0_s{seed}"
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n===== {name} | 16 classes | train {len(tr)} | val {len(va)} =====")
    print("  train per source:", dict(Counter(s for *_, s in tr)))

    import common                                          # traditional_augumentation/common.py (via cross_dataset path)
    tf_int = common.get_transform("tradv2", True)
    tf_other = train_tf()
    sampler = WeightedRandomSampler(balanced_weights(tr), num_samples=len(tr), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    kw = dict(num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)
    dl_tr = DataLoader(ImgDS([(p, y, "int" if s == "int" else "ext") for p, y, _, s in tr], tf_int, tf_other),
                       BATCH, sampler=sampler, drop_last=True, **kw)
    dl_va = DataLoader(ImgDS([(p, y, "int") for p, y, _, _ in va], eval_tf()), 128, shuffle=False, **kw)

    model = build(len(classes)).to(dev)
    head = list(model.classifier.parameters())
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in hid], "lr": LR_BB},
                             {"params": head, "lr": LR_HEAD}], weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=LS)

    y_va = np.array([y for _, y, _, _ in va])
    src_va = np.array([s for *_, s in va])
    labels = list(range(len(classes)))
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
    p = predict(model, dl_va, dev)
    res = {"seed": seed, "classes": classes, "history": hist}
    res["val"] = report("validation (all)", y_va, p, classes, labels)
    for s in ("int", "ext", "paddy"):
        m = src_va == s
        res[f"val_{s}"] = report(f"validation - {s} part", y_va[m], p[m], classes, sorted(set(y_va[m].tolist())))
    (out / "results.json").write_text(json.dumps(res, indent=2))
    return out, res


def package(best_dir, best, all_res):
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_dir / "best.pt", OUT / "model.pt")
    f1s = [r["val"]["macro_f1"] for r in all_res]
    info = {
        "arch": "efficientnet_b0",
        "augmentation": "tradv2 on internal images, strong traditional on external + Paddy Doctor",
        "training_data": "internal train + 85% external groups + 85% Paddy Doctor groups (rice)",
        "source_run": best_dir.name, "classes": best["classes"], "img_size": 224,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "uncertain_below": 0.5,
        "metrics": {"val_macro_f1": best["val"]["macro_f1"], "val_acc": best["val"]["acc"],
                    "val_internal_f1": best["val_int"]["macro_f1"], "val_external_f1": best["val_ext"]["macro_f1"],
                    "val_paddy_f1": best["val_paddy"]["macro_f1"],
                    "seeds_val_f1_mean": round(statistics.mean(f1s), 4), "n_seeds": len(f1s)},
        "note": "Validation scores are in-domain. Rice: experimental (~45-50% accuracy on close-up photos "
                "from unseen sources in leave-one-source-out tests).",
    }
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2))
    here = Path(__file__).resolve().parent
    shutil.copy2(here / "plant_disease_model.py", OUT / "plant_disease_model.py")
    gate = ROOT / "models" / "photo_gate"
    if gate.exists():
        shutil.copytree(gate, OUT / "photo_gate", dirs_exist_ok=True)
    print(f"\npackaged {best_dir.name} -> {OUT}")


def third_test():
    """independent test on third-dataset cotton (COT-AD) + groundnut (Kenya), clean images, with gate."""
    from check_leakage import cross_min, load_split
    from eval_gate_confidence import block, run_model
    from plant_disease_model import PlantDiseaseModel
    from select_best_model import load_external
    from test_third_dataset import SOURCE, THR, collect, safe_hashes

    classes = load_classes()
    crop_of = np.array([c.split("___")[0] for c in classes])
    items = [it for it in collect(classes) if crop_of[it[1]] in ("Cotton", "Groundnut")]
    print(f"\n===== independent test: COT-AD cotton + Kenya groundnut ({len(items)} images) =====")
    H3, ok = safe_hashes(items, "third")
    items = [items[i] for i in ok]
    internal = load_split("train", classes) + load_split("val", classes)
    Hi, _ = safe_hashes(internal, "internal")
    He, _ = safe_hashes(load_external(classes), "external")
    di, _ = cross_min(H3, Hi)
    de, _ = cross_min(H3, He)
    clean = (di > THR) & (de > THR)
    items = [it for it, c in zip(items, clean) if c]
    y = np.array([t for _, t in items])

    res = {}
    for mname in ("pooled", "pooled_v2"):
        m = PlantDiseaseModel(ROOT / "models" / mname)
        P, passed = run_model(m, items)
        Pc = P.copy()
        for i in range(len(y)):
            Pc[i, crop_of != crop_of[y[i]]] = 0
        Pc = Pc / Pc.sum(1, keepdims=True)
        print(f"\n--- {mname} ---")
        print(f"{'subset':30s} {'n':>5s} {'passed':>7s} | {'acc':>6s} {'F1':>6s} | {'acc*':>6s} || hint: {'acc':>6s} {'F1':>6s} {'acc*':>6s}")
        r = {}
        for gname, mask in [("Cotton+Groundnut", np.ones(len(y), bool))] + \
                           [(f"{c} ({SOURCE[c]})", crop_of[y] == c) for c in ("Cotton", "Groundnut")]:
            a, b = block(y, P, passed, mask, None), block(y, Pc, passed, mask, None)
            r[gname] = {"no_hint": a, "crop_hint": b}
            print(f"{gname:30s} {a['n']:5d} {a['passed_gate']:7.1%} | {a['acc_on_passed']:6.3f} {a['f1_on_passed']:6.3f} | "
                  f"{a['acc_passed_confident']:6.3f} ||       {b['acc_on_passed']:6.3f} {b['f1_on_passed']:6.3f} {b['acc_passed_confident']:6.3f}")
        res[mname] = r
    (RUNS / "third_test_cotton_groundnut.json").write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [run(s, dev) for s in a.seeds]
    best_dir, best = max(runs, key=lambda t: t[1]["val"]["macro_f1"])
    package(best_dir, best, [r for _, r in runs])
    third_test()


if __name__ == "__main__":
    main()