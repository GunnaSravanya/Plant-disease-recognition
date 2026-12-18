"""
test_third_dataset.py - test models/final and models/pooled on the independent third dataset.

Layout expected:  <root>/dataset/third_dataset/<Crop>/<Disease>/*.jpg
                  class name = "<Crop>___<Disease>"  (e.g. Rice___Leaf_Blast)
Sources: Rice = Paddy Doctor (Tamil Nadu), Cotton = COT-AD (IIT Gandhinagar), Groundnut = Kenya (Zenodo)

Steps
 1. collect images, check class names against our 16 classes
 2. overlap check vs internal (train+val) and external images (flip/rotation-invariant dHash)
 3. distinct-photo grouping inside the third dataset (leader clustering)
 4. evaluate both models on clean images and on distinct photos, overall and per crop,
    with and without crop hint; per-class recall + main confusions

    python test_third_dataset.py
Saves: runs/third_dataset/third_dataset_results.json
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_leakage import cross_min, load_split
from dedup_external import close_pairs, dhash_variants, groups_leader
from plant_disease_model import PlantDiseaseModel
from select_best_model import ROOT, load_classes, load_external

DATA = ROOT / "dataset" / "third_dataset"
MODELS = {"final": ROOT / "models" / "final", "pooled": ROOT / "models" / "pooled"}
SOURCE = {"Rice": "Paddy Doctor", "Cotton": "COT-AD", "Groundnut": "Kenya (Zenodo)"}
SAVE = ROOT / "runs" / "third_dataset"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THR = 6


def collect(classes):
    items, bad = [], []
    for crop_dir in sorted(p for p in DATA.iterdir() if p.is_dir()):
        for dis_dir in sorted(p for p in crop_dir.iterdir() if p.is_dir()):
            name = f"{crop_dir.name}___{dis_dir.name}"
            if name not in classes:
                bad.append(name)
                continue
            for f in sorted(dis_dir.rglob("*")):
                if f.suffix.lower() in IMG_EXT:
                    items.append((str(f), classes.index(name)))
    if bad:
        sys.exit(f"folder names not matching our classes: {bad}\nour classes: {classes}")
    return items


def safe_hashes(items, tag):
    t0 = time.time()
    H, ok = [], []
    for i, (p, _) in enumerate(items):
        try:
            H.append(dhash_variants(p, 0.8))
            ok.append(i)
        except Exception as e:
            print(f"  [unreadable] {p}: {e}")
    print(f"  hashed {tag:10s} {len(ok):6d} images in {time.time() - t0:.0f}s")
    return np.stack(H), ok


def predict_probs(m, items):
    probs = []
    for s in range(0, len(items), 32):
        x = torch.stack([m.transform(Image.open(p).convert("RGB")) for p, _ in items[s:s + 32]])
        probs.append(m.probabilities(x))
    return torch.cat(probs).numpy()


def scores(y, pred, ix):
    if len(ix) == 0:
        return None
    labels = sorted(set(y[ix].tolist()))
    return dict(n=int(len(ix)), acc=float(accuracy_score(y[ix], pred[ix])),
                macro_f1=float(f1_score(y[ix], pred[ix], labels=labels, average="macro", zero_division=0)))


def main():
    if not DATA.exists():
        sys.exit(f"not found: {DATA}")
    SAVE.mkdir(parents=True, exist_ok=True)
    classes = load_classes()
    crop_of = np.array([c.split("___")[0] for c in classes])

    # ---- 1. collect
    items = collect(classes)
    print(f"\n===== third dataset: {DATA} =====")
    cnt = Counter(classes[t] for _, t in items)
    for c, n in sorted(cnt.items()):
        print(f"  {c:34s} {n:6d}   ({SOURCE.get(c.split('___')[0], '?')})")
    print(f"  TOTAL {len(items)}")

    # ---- 2. overlap check
    print("\n===== overlap check =====")
    H3, ok = safe_hashes(items, "third")
    items = [items[i] for i in ok]
    y = np.array([t for _, t in items])
    internal = load_split("train", classes) + load_split("val", classes)
    external = load_external(classes)
    Hi, oki = safe_hashes(internal, "internal")
    He, oke = safe_hashes(external, "external")
    yi = np.array([internal[i][1] for i in oki])
    ye = np.array([external[i][1] for i in oke])
    di, ai = cross_min(H3, Hi)
    de, ae = cross_min(H3, He)
    for t in (4, 6, 8):
        print(f"thr {t}: copies of internal {int((di <= t).sum()):5d} (same label {int(((di <= t) & (yi[ai] == y)).sum())})"
              f" | copies of external {int((de <= t).sum()):5d} (same label {int(((de <= t) & (ye[ae] == y)).sum())})")
    clean = (di > THR) & (de > THR)
    print(f"clean images (no near-copy at thr {THR}): {int(clean.sum())} / {len(items)}")

    # ---- 3. distinct photos
    pairs = []
    for c in sorted(set(y.tolist())):
        idx = np.nonzero(y == c)[0]
        pairs += [(int(idx[i]), int(idx[j]), d) for i, j, d in close_pairs(H3[idx], 8)]
    gid = np.array(groups_leader(len(items), pairs, THR, list(range(len(items)))))
    distinct = (gid == np.arange(len(items))) & clean
    print(f"\n{'class':34s} {'images':>7s} {'clean':>6s} {'distinct':>9s}")
    for c in sorted(set(y.tolist())):
        s = y == c
        print(f"{classes[c]:34s} {int(s.sum()):7d} {int((clean & s).sum()):6d} {int((distinct & s).sum()):9d}")

    sets = {"clean": clean, "distinct": distinct}
    crops = sorted(set(crop_of[y].tolist()))
    results = {"data": str(DATA), "counts": dict(cnt), "n_clean": int(clean.sum()),
               "n_distinct": int(distinct.sum()), "models": {}}

    # ---- 4. evaluate both models
    for mname, mdir in MODELS.items():
        if not (mdir / "model_info.json").exists():
            print(f"[skip] {mname}: {mdir} not found")
            continue
        m = PlantDiseaseModel(mdir)
        assert m.classes == classes, "class order differs from splits/classes.json"
        P = predict_probs(m, items)
        Pc = P.copy()
        for i in range(len(y)):
            Pc[i, crop_of != crop_of[y[i]]] = 0
        pred, pred_c = P.argmax(1), Pc.argmax(1)

        r = {}
        print(f"\n===== model: {mname} ({m.info.get('source_run', '')}) =====")
        print(f"{'subset':28s} {'n':>6s} {'acc':>7s} {'F1':>7s} | {'acc+hint':>9s} {'F1+hint':>8s}")
        for sname, mask in sets.items():
            groups = [("ALL", mask)] + [(f"{c} ({SOURCE.get(c, '?')})", mask & (crop_of[y] == c)) for c in crops]
            for gname, gm in groups:
                ix = np.nonzero(gm)[0]
                a, b = scores(y, pred, ix), scores(y, pred_c, ix)
                if a is None:
                    continue
                r[f"{sname}|{gname}"] = {"no_hint": a, "crop_hint": b}
                print(f"{sname + ' | ' + gname:28s} {a['n']:6d} {a['acc']:7.4f} {a['macro_f1']:7.4f} | "
                      f"{b['acc']:9.4f} {b['macro_f1']:8.4f}")

        print("  per class (clean, no hint): recall | top predictions")
        per = {}
        for c in sorted(set(y.tolist())):
            s = (y == c) & clean
            if not s.any():
                continue
            conf = Counter(pred[s].tolist())
            tops = [(classes[k], round(v / s.sum(), 3)) for k, v in conf.most_common(3)]
            per[classes[c]] = dict(n=int(s.sum()), recall=float((pred[s] == c).mean()), top=tops)
            print(f"    {classes[c]:34s} n {int(s.sum()):5d} recall {per[classes[c]]['recall']:.3f} | "
                  + ", ".join(f"{k.split('___')[0][:3]}:{k.split('___')[1][:14]} {v:.0%}" for k, v in tops))
        r["per_class"] = per
        results["models"][mname] = r

    out = SAVE / "third_dataset_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()