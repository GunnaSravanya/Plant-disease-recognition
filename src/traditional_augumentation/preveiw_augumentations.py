"""Preview augmentations.

  python preveiw_augumentations.py                 # tradv2 (default)
  python preveiw_augumentations.py --aug traditional
  python preveiw_augumentations.py --seed 3        # different random examples
"""
import argparse
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import RUN_ROOT, TRAIN_S, get_transform, lesion_mask

ap = argparse.ArgumentParser()
ap.add_argument("--aug", default="tradv2", choices=["baseline", "traditional", "tradv2"])
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--n_aug", type=int, default=6)
a = ap.parse_args()

random.seed(a.seed)
tf = get_transform(a.aug, train=True, normalize=False)

by_cls = {}
for p, c in TRAIN_S:
    by_cls.setdefault(c, []).append(p)

# 3 cotton rows (lab photos -> background swap) + 4 other diseased classes (close-ups)
cotton = ["Cotton___Bacterial_Blight", "Cotton___Fusarium_Wilt", "Cotton___Healthy"]
others = [c for c in sorted(by_cls) if not c.startswith("Cotton") and "Healthy" not in c]
rows = [c for c in cotton if c in by_cls] + random.sample(others, 4)
picks = [(random.choice(by_cls[c]), c) for c in rows]

ncol = a.n_aug + 2
fig, axes = plt.subplots(len(picks), ncol, figsize=(2 * ncol, 2.1 * len(picks)))
for r, (p, c) in enumerate(picks):
    img = Image.open(p).convert("RGB")
    axes[r, 0].imshow(img)
    axes[r, 0].set_title(c.replace("___", "\n"), fontsize=7)
    axes[r, 1].imshow(lesion_mask(np.asarray(img)), cmap="gray")
    axes[r, 1].set_title("lesion mask", fontsize=7)
    for k in range(a.n_aug):
        axes[r, k + 2].imshow(tf(img).permute(1, 2, 0).numpy())
        axes[r, k + 2].set_title(f"{a.aug} {k + 1}", fontsize=7)
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
RUN_ROOT.mkdir(parents=True, exist_ok=True)
out = RUN_ROOT / f"augmentation_preview_{a.aug}.png"
plt.savefig(out, dpi=130)
print("saved", out)