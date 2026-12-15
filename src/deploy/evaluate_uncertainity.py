"""
How useful are the 'uncertain' flag and the crop hint?
Runs the packaged final model on the whole external set once, then reports:
  1. accuracy on confident vs uncertain predictions for several thresholds
  2. share of each class that gets flagged as uncertain
  3. accuracy / macro-F1 when the user tells the crop (crop hint)
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plant_disease_model import PlantDiseaseModel
from select_best_model import OUT, ROOT, load_classes, load_external


def main():
    classes = load_classes()
    items = load_external(classes)
    m = PlantDiseaseModel(OUT)

    probs, y = [], []
    for i in range(0, len(items), 64):
        chunk = items[i:i + 64]
        x = torch.stack([m.transform(Image.open(p).convert("RGB")) for p, _ in chunk])
        probs.append(m.probabilities(x))
        y += [t for _, t in chunk]
    P = torch.cat(probs).numpy()
    y = np.array(y)
    pred, conf = P.argmax(1), P.max(1)
    labels = sorted(set(y.tolist()))
    n = len(y)

    print(f"\nexternal images: {n} | overall acc {accuracy_score(y, pred):.4f} | "
          f"macro-F1 {f1_score(y, pred, labels=labels, average='macro', zero_division=0):.4f}")

    # ---- 1. threshold table
    print("\n===== confident vs uncertain =====")
    print(f"{'thr':>5s} {'kept %':>7s} {'acc kept':>9s} {'F1 kept':>8s} {'acc flagged':>12s}")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        k = conf >= t
        if k.sum() == 0:
            continue
        acc_k = accuracy_score(y[k], pred[k])
        f1_k = f1_score(y[k], pred[k], labels=labels, average="macro", zero_division=0)
        acc_f = accuracy_score(y[~k], pred[~k]) if (~k).sum() else float("nan")
        print(f"{t:5.1f} {100 * k.mean():6.1f}% {acc_k:9.4f} {f1_k:8.4f} {acc_f:12.4f}")

    # ---- 2. per-class flag rate at the module threshold
    thr = m.threshold
    print(f"\n===== per class at threshold {thr} =====")
    print(f"{'class':34s} {'n':>5s} {'acc':>6s} {'flagged %':>10s} {'acc when confident':>19s}")
    for c in labels:
        s = y == c
        k = s & (conf >= thr)
        acc_c = (pred[s] == c).mean()
        acc_conf = (pred[k] == c).mean() if k.sum() else float("nan")
        print(f"{classes[c]:34s} {s.sum():5d} {acc_c:6.3f} {100 * (1 - k.sum() / s.sum()):9.1f}% {acc_conf:19.3f}")

    # ---- 3. crop hint: restrict to the true crop's classes
    crop_of = np.array([c.split("___")[0] for c in classes])
    Pc = P.copy()
    for i in range(n):
        Pc[i, crop_of != crop_of[y[i]]] = 0
    pred_c = Pc.argmax(1)
    print("\n===== crop hint (user tells the crop) =====")
    print(f"acc {accuracy_score(y, pred_c):.4f} | macro-F1 "
          f"{f1_score(y, pred_c, labels=labels, average='macro', zero_division=0):.4f}")
    for crop in sorted(set(crop_of[labels])):
        s = crop_of[y] == crop
        print(f"  {crop:10s} acc without hint {(pred[s] == y[s]).mean():.3f} -> with hint {(pred_c[s] == y[s]).mean():.3f}")


if __name__ == "__main__":
    main()