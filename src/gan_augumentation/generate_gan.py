"""Step 3b: generate synthetic images per class + lesion-preservation filter.

A generated image is kept only if
  1. a NEUTRAL judge = average of the three baseline classifiers (ResNet-50, EfficientNet-B0,
     MobileNetV3, all trained on REAL images only) gives the intended class confidence >= min_conf
  2. its lesion area lies inside the real class's [p_lo, p_hi] percentile range
     (healthy classes: lesion area <= p_hi of real healthy leaves)

  python generate_gan.py --method gan --ratio 0.5
"""
import argparse
import csv
import math
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from gan_common import (C2I, CLASSES, CLS_RUNS, GAN_ROOT, SYN_ROOT, Generator, class_paths,
                        gan_to_clf, lesion_ratio, load_classifier, to_pil)


def load_generator(path, device):
    s = torch.load(path, map_location=device)
    G = Generator(s["z_dim"], s["n_classes"], s["ch"]).to(device).eval()
    G.load_state_dict(s["G_ema"])
    return G


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="gan", choices=["gan", "cgan"])
    ap.add_argument("--ratio", type=float, default=0.5, help="synthetic images per real image, per class")
    ap.add_argument("--guide", nargs="+", default=[
        str(CLS_RUNS / "baseline_resnet50_s0" / "best.pt"),
        str(CLS_RUNS / "baseline_efficientnet_b0_s0" / "best.pt"),
        str(CLS_RUNS / "baseline_mobilenet_v3_large_s0" / "best.pt"),
    ], help="classifier(s) trained on REAL images; predictions are averaged (neutral judge)")
    ap.add_argument("--min_conf", type=float, default=0.5)
    ap.add_argument("--p_lo", type=float, default=5)
    ap.add_argument("--p_hi", type=float, default=95)
    ap.add_argument("--max_tries", type=int, default=8, help="give up after target * max_tries samples")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--no_filter", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(0)

    # ---- neutral judge: average of the 3 baseline classifiers ----
    guides = []
    for gp in a.guide:
        m, g_classes = load_classifier(gp, device)
        assert g_classes == CLASSES, f"{gp} has different classes"
        guides.append(m)
    print(f"judge = average of {len(guides)} baseline classifiers (ResNet-50, EfficientNet-B0, MobileNetV3)")

    out_root = SYN_ROOT / a.method
    if out_root.exists():
        shutil.rmtree(out_root)                       # regenerate from scratch
    out_root.mkdir(parents=True)

    cgan = load_generator(GAN_ROOT / "cgan" / "G_ema.pt", device) if a.method == "cgan" else None
    stats, preview = [], {}

    for cls in CLASSES:
        paths = class_paths(cls)
        target = math.ceil(len(paths) * a.ratio)
        if a.method == "gan":
            gp = GAN_ROOT / "gan" / cls / "G_ema.pt"
            if not gp.exists():
                print(f"[skip] no GAN for {cls}")
                continue
            G, y_cond = load_generator(gp, device), None
        else:
            G, y_cond = cgan, C2I[cls]

        # real lesion-ratio range of this class (at the GAN resolution)
        real_r = np.array([lesion_ratio(Image.open(p).convert("RGB").resize((128, 128))) for p in paths])
        healthy = "Healthy" in cls
        lo = 0.0 if healthy else float(np.percentile(real_r, a.p_lo))
        hi = float(np.percentile(real_r, a.p_hi))

        odir = out_root / cls
        odir.mkdir(parents=True)
        kept = tried = rej_conf = rej_les = 0
        confs, kept_imgs = [], []
        while kept < target and tried < target * a.max_tries:
            z = torch.randn(a.batch, G.z_dim, device=device)
            y = torch.full((a.batch,), y_cond, device=device, dtype=torch.long) if y_cond is not None else None
            x = G(z, y)
            xc = gan_to_clf(x)
            prob = torch.stack([g(xc).softmax(1) for g in guides]).mean(0)[:, C2I[cls]].cpu().numpy()
            tried += a.batch
            for i in range(a.batch):
                if kept >= target:
                    break
                if not a.no_filter and prob[i] < a.min_conf:
                    rej_conf += 1
                    continue
                img = to_pil(x[i])
                if not a.no_filter:
                    r = lesion_ratio(img)
                    if not (lo <= r <= hi):
                        rej_les += 1
                        continue
                img.save(odir / f"{a.method}_{kept:05d}.png")
                confs.append(float(prob[i]))
                if len(kept_imgs) < 8:
                    kept_imgs.append(img)
                kept += 1

        row = dict(cls=cls, n_real=len(paths), target=target, kept=kept, tried=tried,
                   accept_rate=round(kept / max(tried, 1), 3), rej_confidence=rej_conf, rej_lesion=rej_les,
                   mean_conf=round(float(np.mean(confs)), 3) if confs else 0.0,
                   real_lesion_lo=round(lo, 4), real_lesion_hi=round(hi, 4))
        stats.append(row)
        preview[cls] = kept_imgs
        print(f"{cls:36s} kept {kept:4d}/{target:4d} | accept {row['accept_rate']:.0%} "
              f"| rejected: conf {rej_conf}, lesion {rej_les}")

    with open(out_root / "filter_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)

    # preview: up to 8 accepted images per class
    rows = [c for c in CLASSES if preview.get(c)]
    fig, axes = plt.subplots(len(rows), 8, figsize=(12, 1.6 * len(rows)))
    for r, c in enumerate(rows):
        for k in range(8):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(preview[c]):
                ax.imshow(preview[c][k])
            if k == 0:
                ax.set_title(c, fontsize=6, loc="left")
    plt.tight_layout()
    plt.savefig(out_root / f"{a.method}_accepted_preview.png", dpi=110)
    print(f"\nsaved images to {out_root}\nstats: {out_root / 'filter_stats.csv'}")


if __name__ == "__main__":
    main()