"""
diagnose_rice.py - Stage 1 diagnosis for rice on Paddy Doctor (third dataset).

 1. whole-image prediction (reference)
 2. tiling test: 2x2 and 3x3 tiles, each predicted at 224x224
      mean        : average of whole image + tiles
      any-disease : if any tile shows a rice disease with conf >= t, predict that disease,
                    otherwise keep the whole-image prediction
 3. Grad-CAM grid (pooled model): own prediction vs true class

All predictions use the rice crop hint (only Rice___* classes).
    python diagnose_rice.py                    (400 images per class)
    python diagnose_rice.py --max-per-class 0  (all images)
Saves: runs/third_dataset/rice_diagnosis.json, rice_gradcam_pooled.png
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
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
from select_best_model import ROOT

DATA = ROOT / "dataset" / "third_dataset" / "Rice"
MODELS = {"final": ROOT / "models" / "final", "pooled": ROOT / "models" / "pooled"}
SAVE = ROOT / "runs" / "third_dataset"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GRIDS = (2, 3)
THRESHOLDS = (0.5, 0.7, 0.9)


def tiles(img, g):
    W, H = img.size
    return [img.crop((int(j * W / g), int(i * H / g), int((j + 1) * W / g), int((i + 1) * H / g)))
            for i in range(g) for j in range(g)]


def collect(max_per_class):
    rng = random.Random(0)
    items = []
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        files = sorted(f for f in d.rglob("*") if f.suffix.lower() in IMG_EXT)
        rng.shuffle(files)
        if max_per_class > 0:
            files = files[:max_per_class]
        items += [(str(f), f"Rice___{d.name}") for f in files]
    return items


def view_probs(m, items, rice_idx):
    """returns dict: 'whole' (N,R), 'g2' (N,4,R), 'g3' (N,9,R) - probs renormalised over rice classes."""
    out = {"whole": [], **{f"g{g}": [] for g in GRIDS}}
    t0 = time.time()
    for n, (p, _) in enumerate(items, 1):
        img = Image.open(p).convert("RGB")
        views = [img] + [t for g in GRIDS for t in tiles(img, g)]
        x = torch.stack([m.transform(v) for v in views])
        P = m.probabilities(x).numpy()[:, rice_idx]
        P = P / P.sum(1, keepdims=True)
        out["whole"].append(P[0])
        k = 1
        for g in GRIDS:
            out[f"g{g}"].append(P[k:k + g * g])
            k += g * g
        if n % 200 == 0:
            print(f"    {n}/{len(items)} images ({time.time() - t0:.0f}s)", end="\r")
    print()
    return {k: np.stack(v) for k, v in out.items()}


def strategies(V, healthy_r, disease_r):
    preds = {"whole image": V["whole"].argmax(1)}
    for g in GRIDS:
        T = V[f"g{g}"]                                           # (N, g*g, R)
        mean = (V["whole"][:, None, :] + T.sum(1, keepdims=True)) / (1 + T.shape[1])
        preds[f"mean {g}x{g}"] = mean[:, 0, :].argmax(1)
        dis = T[:, :, disease_r]                                 # (N, tiles, D)
        best_tile_conf = dis.max(2)                              # (N, tiles)
        best_tile = best_tile_conf.argmax(1)                     # (N,)
        best_conf = best_tile_conf.max(1)
        best_cls = np.array([disease_r[dis[i, best_tile[i]].argmax()] for i in range(len(T))])
        for t in THRESHOLDS:
            p = V["whole"].argmax(1).copy()
            hit = best_conf >= t
            p[hit] = best_cls[hit]
            preds[f"any-disease {g}x{g} t={t}"] = p
    return preds


def gradcam_grid(m, items, rice_names, out_path, per_class=4):
    rng = random.Random(1)
    rows = []
    for cls in [c for c in rice_names if not c.endswith("Healthy")]:
        cand = [p for p, y in items if y == cls]
        rng.shuffle(cand)
        rows += [(p, cls) for p in cand[:per_class]]
    if not rows:
        return
    fig, ax = plt.subplots(3, len(rows), figsize=(2.1 * len(rows), 6.6), squeeze=False)
    for j, (p, cls) in enumerate(rows):
        img = Image.open(p).convert("RGB")
        r = m.predict(img, crop="Rice")
        ax[0, j].imshow(img)
        ax[0, j].set_title(f"TRUE {cls.split('___')[1][:14]}\npred {r['disease'][:14]} {r['confidence']:.2f}",
                           fontsize=7, color="green" if r["label"] == cls else "red")
        ax[1, j].imshow(m.explain(img, class_label=r["label"]))
        ax[2, j].imshow(m.explain(img, class_label=cls))
        for a in ax[:, j]:
            a.axis("off")
    ax[1, 0].text(-0.15, 0.5, "CAM: predicted", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    ax[2, 0].text(-0.15, 0.5, "CAM: true class", transform=ax[2, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    fig.suptitle("Paddy Doctor rice - pooled model (row 2: where it looks for its prediction, row 3: for the true disease)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=400)
    a = ap.parse_args()
    SAVE.mkdir(parents=True, exist_ok=True)

    items = collect(a.max_per_class)
    print(f"Paddy Doctor rice images: {len(items)}  {dict(Counter(y for _, y in items))}")
    results = {}

    for mname, mdir in MODELS.items():
        if not (mdir / "model_info.json").exists():
            print(f"[skip] {mname}")
            continue
        m = PlantDiseaseModel(mdir)
        rice_names = [c for c in m.classes if c.startswith("Rice___")]
        rice_idx = [m.classes.index(c) for c in rice_names]
        healthy_r = rice_names.index("Rice___Healthy")
        disease_r = [i for i in range(len(rice_names)) if i != healthy_r]
        y = np.array([rice_names.index(lbl) for _, lbl in items])
        labels = sorted(set(y.tolist()))

        print(f"\n===== model: {mname} ({m.info.get('source_run', '')}) =====")
        V = view_probs(m, items, rice_idx)
        preds = strategies(V, healthy_r, disease_r)

        short = [rice_names[c].split("___")[1][:10] for c in labels]
        print(f"{'strategy':28s} {'acc':>6s} {'F1':>6s} | recall: " + " ".join(f"{s:>10s}" for s in short))
        res = {}
        for sname, p in preds.items():
            acc = accuracy_score(y, p)
            f1 = f1_score(y, p, labels=labels, average="macro", zero_division=0)
            rec = {rice_names[c]: float((p[y == c] == c).mean()) for c in labels}
            res[sname] = dict(acc=float(acc), macro_f1=float(f1), recall=rec)
            print(f"{sname:28s} {acc:6.3f} {f1:6.3f} | " + "         ".join(f"{rec[rice_names[c]]:.2f}" for c in labels))

        print("  where diseased images go (whole image):")
        pw = preds["whole image"]
        for c in labels:
            if c == healthy_r:
                continue
            cnt = Counter(pw[y == c].tolist())
            n = int((y == c).sum())
            print(f"    {rice_names[c]:30s} -> " + ", ".join(f"{rice_names[k].split('___')[1]} {v / n:.0%}" for k, v in cnt.most_common(3)))
        results[mname] = res

        if mname == "pooled":
            out = SAVE / "rice_gradcam_pooled.png"
            gradcam_grid(m, items, rice_names, out)
            print(f"  Grad-CAM grid -> {out}")

    (SAVE / "rice_diagnosis.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved {SAVE / 'rice_diagnosis.json'}")


if __name__ == "__main__":
    main()