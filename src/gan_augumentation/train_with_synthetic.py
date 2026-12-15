"""Step 3c: train ResNet-50, EfficientNet-B0 and MobileNetV3 with real + synthetic images.

  python train_with_synthetic.py --method gan --seeds 0 1 2

Variants (both by default):
  plain  -> aug name "gan"       : baseline transforms + GAN images   (GAN effect alone)
  tradv2 -> aug name "tradv2gan" : tradv2 transforms   + GAN images   (GAN on top of best traditional)
Results go to runs/traditional_augmentation/ so compare_results.py and
diagnose_external.py include them automatically.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# make the classifier code (common.py, train_*.py) importable - also inside DataLoader workers
HERE = Path(__file__).resolve().parent
TRAD_DIR = next(d for d in HERE.parent.iterdir()
                if d.is_dir() and d.name.startswith("traditional") and (d / "common.py").exists())
sys.path.insert(0, str(TRAD_DIR))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402

from gan_common import SYN_ROOT  # noqa: E402


def synthetic_samples(method, ratio):
    real_cnt = Counter(c for _, c in common.TRAIN_S)
    out = []
    for c in common.CLASSES:
        d = SYN_ROOT / method / c
        if d.is_dir():
            files = sorted(str(p) for p in d.glob("*.png"))
            out += [(p, c) for p in files[: int(round(real_cnt[c] * ratio))]]
    return out


def install_loaders(syn):
    """Replace common.make_loaders so training uses real + synthetic images."""

    def make_loaders(aug, batch):
        base = "tradv2" if aug.startswith("tradv2") else "baseline"
        samples = common.TRAIN_S + syn
        kw = dict(num_workers=common.NUM_WORKERS, pin_memory=True,
                  persistent_workers=common.NUM_WORKERS > 0)
        cnt = Counter(c for _, c in samples)
        # class-balanced; epoch length = number of REAL images (same compute as the other runs)
        sampler = WeightedRandomSampler([1.0 / cnt[c] for _, c in samples],
                                        num_samples=len(common.TRAIN_S), replacement=True)
        tr = DataLoader(common.ImgDS(samples, common.get_transform(base, True)), batch,
                        sampler=sampler, drop_last=True, **kw)
        va = DataLoader(common.ImgDS(common.VAL_S, common.get_transform(base, False)), batch * 2, **kw)
        ex = DataLoader(common.ImgDS(common.EXT_S, common.get_transform(base, False)), batch * 2, **kw)
        return tr, va, ex

    common.make_loaders = make_loaders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="gan", choices=["gan", "cgan"])
    ap.add_argument("--variants", nargs="+", default=["plain", "tradv2"], choices=["plain", "tradv2"])
    ap.add_argument("--models", nargs="+", default=["resnet50", "efficientnet_b0", "mobilenet_v3_large"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--ratio", type=float, default=0.5)
    a = ap.parse_args()

    from train_efficientnet import build as build_eff
    from train_mobilenetv3 import build as build_mob
    from train_resnet50 import build as build_res
    builders = {"resnet50": build_res, "efficientnet_b0": build_eff, "mobilenet_v3_large": build_mob}

    syn = synthetic_samples(a.method, a.ratio)
    if not syn:
        raise SystemExit(f"No synthetic images in {SYN_ROOT / a.method} - run generate_gan.py first")
    cnt = Counter(c for _, c in syn)
    print(f"synthetic images ({a.method}): {len(syn)}")
    for c in common.CLASSES:
        print(f"   {c:36s} {cnt.get(c, 0)}")
    install_loaders(syn)

    for seed in a.seeds:
        for v in a.variants:
            aug = a.method if v == "plain" else f"tradv2{a.method}"
            for m in a.models:
                common.run_experiment(m, builders[m], aug, seed)
                rp = common.RUN_ROOT / f"{aug}_{m}_s{seed}" / "results.json"
                r = json.load(open(rp))
                r.update(n_synthetic=len(syn), syn_ratio=a.ratio)
                json.dump(r, open(rp, "w"), indent=1)


if __name__ == "__main__":
    main()