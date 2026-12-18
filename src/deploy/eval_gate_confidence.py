"""
eval_gate_confidence.py - how accurate is the model in real use?
Third dataset (clean images), models/final and models/pooled WITH the photo-quality gate.

Per crop and overall:
  passed gate        : share of photos accepted by the gate
  on passed          : accuracy / macro-F1 on accepted photos
  passed + confident : accuracy when the photo passes AND confidence >= 0.5, and how many get such an answer
  (all with and without crop hint)

    python eval_gate_confidence.py
Saves: runs/third_dataset/gate_confidence_results.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_leakage import cross_min, load_split
from plant_disease_model import PlantDiseaseModel, quality_scores
from select_best_model import ROOT, load_classes, load_external
from test_third_dataset import SOURCE, THR, collect, safe_hashes

MODELS = {"final": ROOT / "models" / "final", "pooled": ROOT / "models" / "pooled"}
SAVE = ROOT / "runs" / "third_dataset"
CONF = 0.5


def run_model(m, items):
    gi = m.gate_info
    probs, gate_ok = [], []
    for s in range(0, len(items), 32):
        imgs = [Image.open(p).convert("RGB") for p, _ in items[s:s + 32]]
        x = torch.stack([m.transform(im) for im in imgs])
        probs.append(m.probabilities(x))
        if m.gate is not None:
            with torch.no_grad():
                g = torch.stack([m.gate_tf(im) for im in imgs]).to(m.device)
                pf = F.softmax(m.gate(g), 1)[:, 1].cpu().numpy()
            for im, p_field in zip(imgs, pf):
                q = quality_scores(im)
                ok = (q["sharpness"] >= gi["sharpness_min"] and gi["brightness_min"] <= q["brightness"] <= gi["brightness_max"]
                      and p_field < gi.get("field_view_threshold", 0.5))
                gate_ok.append(ok)
        else:
            gate_ok += [True] * len(imgs)
    return torch.cat(probs).numpy(), np.array(gate_ok)


def block(y, P, passed, mask, labels_all):
    ix = np.nonzero(mask)[0]
    n = len(ix)
    if n == 0:
        return None
    pred = P.argmax(1)
    conf = P.max(1)
    out = {"n": n, "passed_gate": float(passed[ix].mean())}
    ip = ix[passed[ix]]
    if len(ip):
        lab = sorted(set(y[ip].tolist()))
        out["acc_on_passed"] = float(accuracy_score(y[ip], pred[ip]))
        out["f1_on_passed"] = float(f1_score(y[ip], pred[ip], labels=lab, average="macro", zero_division=0))
        ic = ip[conf[ip] >= CONF]
        out["answered_confident"] = float(len(ic) / n)
        out["acc_passed_confident"] = float(accuracy_score(y[ic], pred[ic])) if len(ic) else float("nan")
    return out


def main():
    classes = load_classes()
    crop_of = np.array([c.split("___")[0] for c in classes])
    items = collect(classes)
    print(f"third dataset: {len(items)} images - overlap check ...")
    H3, ok = safe_hashes(items, "third")
    items = [items[i] for i in ok]
    internal = load_split("train", classes) + load_split("val", classes)
    external = load_external(classes)
    Hi, _ = safe_hashes(internal, "internal")
    He, _ = safe_hashes(external, "external")
    di, _ = cross_min(H3, Hi)
    de, _ = cross_min(H3, He)
    clean = (di > THR) & (de > THR)
    items = [it for it, c in zip(items, clean) if c]
    y = np.array([t for _, t in items])
    crops = sorted(set(crop_of[y].tolist()))
    print(f"clean images: {len(items)}")

    results = {}
    for mname, mdir in MODELS.items():
        m = PlantDiseaseModel(mdir)
        print(f"\n===== model: {mname} | gate: {'yes' if m.gate else 'NO'} =====")
        P, passed = run_model(m, items)
        Pc = P.copy()
        for i in range(len(y)):
            Pc[i, crop_of != crop_of[y[i]]] = 0
        Pc = Pc / Pc.sum(1, keepdims=True)
        res = {}
        print(f"{'subset':32s} {'n':>5s} {'passed':>7s} | {'acc':>6s} {'F1':>6s} | {'answered*':>9s} {'acc*':>6s}"
              f"   || hint: {'acc':>6s} {'F1':>6s} {'acc*':>6s}")
        for gname, mask in [("ALL", np.ones(len(y), bool))] + \
                           [(f"{c} ({SOURCE.get(c, '?')})", crop_of[y] == c) for c in crops]:
            a = block(y, P, passed, mask, None)
            b = block(y, Pc, passed, mask, None)
            res[gname] = {"no_hint": a, "crop_hint": b}
            f = lambda d, k: d.get(k, float("nan"))
            print(f"{gname:32s} {a['n']:5d} {a['passed_gate']:7.1%} | {f(a, 'acc_on_passed'):6.3f} {f(a, 'f1_on_passed'):6.3f} | "
                  f"{f(a, 'answered_confident'):9.1%} {f(a, 'acc_passed_confident'):6.3f}   || "
                  f"      {f(b, 'acc_on_passed'):6.3f} {f(b, 'f1_on_passed'):6.3f} {f(b, 'acc_passed_confident'):6.3f}")
        results[mname] = res
    print("\n* answered = photo passed the gate AND confidence >= 0.5 (share of all photos); acc* = accuracy on those")
    (SAVE / "gate_confidence_results.json").write_text(json.dumps(results, indent=2))
    print(f"saved {SAVE / 'gate_confidence_results.json'}")


if __name__ == "__main__":
    main()