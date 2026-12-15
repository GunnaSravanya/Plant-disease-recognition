"""
Choose the final model and package it into <root>/models/final.

Selection rule (no test-set peeking for the checkpoint):
  1. configuration (aug + arch) = best MEAN external macro-F1 over seeds  -> the study result
  2. checkpoint inside it        = seed with best INTERNAL VAL macro-F1

Then it re-checks the packaged model on the external set: the accuracy must match
the one recorded during training, otherwise preprocessing in the module differs.

    python select_best_model.py                         # auto
    python select_best_model.py --config tradv2_efficientnet_b0
    python select_best_model.py --no-verify
"""
import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image


def find_root():
    p = Path(__file__).resolve().parent
    for q in [p, *p.parents]:
        if (q / "splits" / "classes.json").exists():
            return q
    sys.exit("could not find project root (folder containing splits/classes.json)")


ROOT = find_root()
RUNS = ROOT / "runs" / "traditional_augmentation"
OUT = ROOT / "models" / "final"
ARCHS = ("efficientnet_b0", "mobilenet_v3_large", "resnet50")


def find_key(d, key):
    if isinstance(d, dict):
        if key in d and not isinstance(d[key], dict):
            return d[key]
        for v in d.values():
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def load_classes():
    c = json.loads((ROOT / "splits" / "classes.json").read_text())
    if isinstance(c, dict):
        if all(isinstance(v, int) for v in c.values()):          # {name: idx}
            return [k for k, _ in sorted(c.items(), key=lambda kv: kv[1])]
        if "classes" in c:
            return list(c["classes"])
        return [c[k] for k in sorted(c, key=int)]                 # {"0": name}
    return list(c)


def collect_runs():
    rows = []
    for rj in sorted(RUNS.glob("*/results.json")):
        d = rj.parent
        if not (d / "best.pt").exists() or "_s" not in d.name:
            continue
        cfg, seed = d.name.rsplit("_s", 1)
        arch = next((a for a in ARCHS if cfg.endswith(a)), None)
        if arch is None or not seed.isdigit():
            continue
        r = json.loads(rj.read_text())
        row = dict(run=d.name, cfg=cfg, aug=cfg[: -len(arch) - 1], arch=arch, seed=int(seed), dir=d,
                   val=find_key(r, "val_macro_f1"), ext=find_key(r, "ext_macro_f1"),
                   acc=find_key(r, "ext_acc"))
        if row["val"] is None or row["ext"] is None:
            sys.exit(f"{rj} has no val_macro_f1/ext_macro_f1 keys. Top-level keys: {list(r)}")
        rows.append(row)
    if not rows:
        sys.exit(f"no finished runs found in {RUNS}")
    return rows


def load_external(classes):
    files = [p for p in (ROOT / "splits").glob("*.json") if "ext" in p.stem.lower()]
    if not files:
        return None
    data = json.loads(files[0].read_text())
    if isinstance(data, dict):
        data = data.get("items") or data.get("samples") or list(data.items())
    items = []
    for it in data:
        if isinstance(it, dict):
            path = next(it[k] for k in ("path", "file", "img", "image") if k in it)
            lab = next(it[k] for k in ("label", "class", "y", "target") if k in it)
        else:
            path, lab = it[0], it[1]
        name = classes[lab] if isinstance(lab, int) else lab
        items.append((path, classes.index(name)))
    return items


def verify(expected_acc, classes):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plant_disease_model import PlantDiseaseModel
    from sklearn.metrics import accuracy_score, f1_score

    items = load_external(classes)
    if items is None:
        print("  (no external split file found in splits/, skipping verification)")
        return
    m = PlantDiseaseModel(OUT)
    y_true, y_pred, t0 = [], [], time.time()
    for i in range(0, len(items), 64):
        chunk = items[i:i + 64]
        x = torch.stack([m.transform(Image.open(p).convert("RGB")) for p, _ in chunk])
        y_pred += m.probabilities(x).argmax(1).tolist()
        y_true += [y for _, y in chunk]
    ext_labels = sorted(set(y_true))
    acc = accuracy_score(y_true, y_pred)
    f1_ext = f1_score(y_true, y_pred, labels=ext_labels, average="macro", zero_division=0)
    print(f"  external images : {len(items)}  ({time.time() - t0:.0f}s on {m.device})")
    print(f"  accuracy        : {acc:.4f}   (recorded in training: {expected_acc:.4f})")
    print(f"  macro-F1 (10 external classes): {f1_ext:.4f}")
    if expected_acc is not None and abs(acc - expected_acc) > 0.01:
        print("  !! MISMATCH > 1%: preprocessing in plant_disease_model.py differs from training.")
        print("     Send me get_transform / eval transform from common.py.")
    else:
        print("  OK - packaged module reproduces the training result.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="e.g. tradv2_efficientnet_b0 (default: auto)")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()

    rows = collect_runs()
    classes = load_classes()

    # ---- ranking by mean external macro-F1
    cfgs = {}
    for r in rows:
        cfgs.setdefault(r["cfg"], []).append(r)
    table = []
    for cfg, rs in cfgs.items():
        e = [r["ext"] for r in rs]
        table.append((statistics.mean(e), statistics.stdev(e) if len(e) > 1 else 0.0, len(e), cfg))
    table.sort(reverse=True)

    print("\n===== configurations ranked by mean external macro-F1 =====")
    print(f"{'config':40s} {'ext F1':>8s} {'sd':>7s} {'seeds':>6s}")
    for mean, sd, n, cfg in table:
        print(f"{cfg:40s} {mean:8.4f} {sd:7.4f} {n:6d}")

    chosen = a.config or next(cfg for mean, sd, n, cfg in table if n >= 2)
    if chosen not in cfgs:
        sys.exit(f"config '{chosen}' not found")
    seeds = sorted(cfgs[chosen], key=lambda r: r["val"], reverse=True)
    best = seeds[0]

    print(f"\nchosen configuration : {chosen}")
    print("seeds (picked by internal val macro-F1):")
    for r in seeds:
        mark = "  <- selected" if r is best else ""
        print(f"  s{r['seed']}  val F1 {r['val']:.4f} | ext F1 {r['ext']:.4f} | ext acc {r['acc']:.4f}{mark}")

    # ---- package
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best["dir"] / "best.pt", OUT / "model.pt")
    mean, sd, n, _ = next(t for t in table if t[3] == chosen)
    info = {
        "arch": best["arch"],
        "augmentation": best["aug"],
        "source_run": best["run"],
        "classes": classes,
        "img_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "uncertain_below": 0.5,
        "metrics": {
            "internal_val_macro_f1": best["val"],
            "external_macro_f1": best["ext"],
            "external_accuracy": best["acc"],
            "config_external_macro_f1_mean": round(mean, 4),
            "config_external_macro_f1_sd": round(sd, 4),
            "n_seeds": n,
        },
        "note": "External macro-F1 measured on an unseen dataset from different sources/regions. "
                "Cotton Fusarium Wilt, Rice Bacterial Leaf Blight and Rice Leaf Blast generalize poorly.",
    }
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2))
    shutil.copy2(Path(__file__).resolve().parent / "plant_disease_model.py", OUT / "plant_disease_model.py")
    print(f"\npackaged -> {OUT}")
    print("  model.pt, model_info.json, plant_disease_model.py")

    if not a.no_verify:
        print("\n===== verification on external set =====")
        verify(best["acc"], classes)


if __name__ == "__main__":
    main()