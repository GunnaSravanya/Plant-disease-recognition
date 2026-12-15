"""
package_pooled.py - package the pooled model (trained on internal + external data).

Picks the pooled_tradv2 seed with the best validation macro-F1, copies it to
<root>/models/pooled with model_info.json and plant_disease_model.py, then reloads it
through the module and re-scores the pooled validation set to confirm it reproduces
the training result.

    python package_pooled.py
"""
import json
import shutil
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_dataset import ROOT, load_classes, load_external_split, load_internal
from plant_disease_model import PlantDiseaseModel

RUNS = ROOT / "runs" / "cross_dataset"
OUT = ROOT / "models" / "pooled"
PREFIX = "pooled_tradv2_efficientnet_b0_s"


def main():
    runs = []
    for rj in sorted(RUNS.glob(f"{PREFIX}*/results.json")):
        r = json.loads(rj.read_text())
        if (rj.parent / "best.pt").exists():
            runs.append((rj.parent, r))
    if not runs:
        sys.exit(f"no finished runs {PREFIX}* in {RUNS}")

    print("===== pooled runs =====")
    for d, r in runs:
        print(f"  {d.name:40s} val F1 {r['val']['macro_f1']:.4f} | int {r['val_int']['macro_f1']:.4f} "
              f"| ext {r['val_ext']['macro_f1']:.4f}")
    best_dir, best = max(runs, key=lambda t: t[1]["val"]["macro_f1"])
    print(f"selected: {best_dir.name}")

    f1s = [r["val"]["macro_f1"] for _, r in runs]
    sd = statistics.stdev(f1s) if len(f1s) > 1 else 0.0

    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_dir / "best.pt", OUT / "model.pt")
    info = {
        "arch": "efficientnet_b0",
        "augmentation": "pooled: tradv2 on internal images, strong traditional on external images",
        "training_data": "internal train + 85% of external photo groups",
        "source_run": best_dir.name,
        "classes": best["classes"],
        "img_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "uncertain_below": 0.5,
        "metrics": {
            "val_macro_f1": best["val"]["macro_f1"],
            "val_acc": best["val"]["acc"],
            "val_internal_macro_f1": best["val_int"]["macro_f1"],
            "val_external_macro_f1": best["val_ext"]["macro_f1"],
            "seeds_val_macro_f1_mean": round(statistics.mean(f1s), 4),
            "seeds_val_macro_f1_sd": round(sd, 4),
            "n_seeds": len(f1s),
        },
        "note": "Validation scores are IN-DOMAIN (the model has seen both sources). "
                "Performance on unseen sources must be confirmed on an independent dataset.",
    }
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2))
    shutil.copy2(Path(__file__).resolve().parent / "plant_disease_model.py", OUT / "plant_disease_model.py")
    print(f"\npackaged -> {OUT}\n  model.pt, model_info.json, plant_disease_model.py")

    # ---- verification: same validation split as training (fixed split seed)
    print("\n===== verification on pooled validation set =====")
    classes = load_classes()
    internal = load_internal(classes)
    _, ext_va = load_external_split()
    items = [(p, n, "ext") for p, n, _ in ext_va] + [(p, n, "int") for p, n in internal["val"]]

    m = PlantDiseaseModel(OUT)
    assert m.classes == best["classes"], "class order mismatch"
    idx = {c: i for i, c in enumerate(m.classes)}
    y = np.array([idx[n] for _, n, _ in items])
    src = np.array([s for _, _, s in items])
    pred = []
    for s in range(0, len(items), 64):
        x = torch.stack([m.transform(Image.open(p).convert("RGB")) for p, _, _ in items[s:s + 64]])
        pred += m.probabilities(x).argmax(1).tolist()
    pred = np.array(pred)

    def f1(mask):
        return f1_score(y[mask], pred[mask], labels=sorted(set(y[mask].tolist())), average="macro", zero_division=0)

    allm = np.ones(len(y), bool)
    got = f1(allm)
    print(f"  all      n {len(y):5d} | acc {accuracy_score(y, pred):.4f} | macro-F1 {got:.4f}  (training: {best['val']['macro_f1']:.4f})")
    print(f"  internal n {int((src == 'int').sum()):5d} | macro-F1 {f1(src == 'int'):.4f}  (training: {best['val_int']['macro_f1']:.4f})")
    print(f"  external n {int((src == 'ext').sum()):5d} | macro-F1 {f1(src == 'ext'):.4f}  (training: {best['val_ext']['macro_f1']:.4f})")
    if abs(got - best["val"]["macro_f1"]) > 0.01:
        print("  !! MISMATCH > 0.01 - send me this output")
    else:
        print("  OK - packaged pooled model reproduces the training result.")


if __name__ == "__main__":
    main()