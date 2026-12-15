"""
cam_grid_pooled.py - Grad-CAM grid for the POOLED model on its validation images only
(internal val + held-out external photo groups, never used for training).

For each class: up to 4 correct + 4 wrong predictions; titles show source (INT/EXT).
Saves: runs/final_model/pooled_gradcam_<class>.png and pooled_gradcam_overview.png
"""
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_dataset import ROOT, load_classes, load_external_split, load_internal
from plant_disease_model import PlantDiseaseModel

MODEL_DIR = ROOT / "models" / "pooled"
SAVE = ROOT / "runs" / "final_model"
N_EACH = 4


def main():
    random.seed(0)
    SAVE.mkdir(parents=True, exist_ok=True)
    classes = load_classes()
    internal = load_internal(classes)
    _, ext_va = load_external_split()
    items = [(p, n, "EXT") for p, n, _ in ext_va] + [(p, n, "INT") for p, n in internal["val"]]

    m = PlantDiseaseModel(MODEL_DIR)
    print(f"model: {m.dir}  ({m.info.get('source_run', '')}) | validation images: {len(items)}")

    by_class = {}
    for p, n, s in items:
        by_class.setdefault(n, []).append((p, s))

    overview = []
    for name in [c for c in m.classes if c in by_class]:
        y = m.classes.index(name)
        lst = by_class[name][:]
        random.shuffle(lst)
        correct, wrong = [], []
        for i in range(0, len(lst), 64):
            chunk = lst[i:i + 64]
            x = torch.stack([m.transform(Image.open(p).convert("RGB")) for p, _ in chunk])
            pred = m.probabilities(x).argmax(1).tolist()
            for (p, s), k in zip(chunk, pred):
                (correct if k == y else wrong).append((p, s, k))
            if len(correct) >= N_EACH and len(wrong) >= N_EACH:
                break
        picks = [("OK", *t) for t in correct[:N_EACH]] + [("WRONG", *t) for t in wrong[:N_EACH]]

        fig, ax = plt.subplots(2, len(picks), figsize=(2.2 * len(picks), 4.8), squeeze=False)
        for j, (tag, p, s, k) in enumerate(picks):
            img = Image.open(p).convert("RGB").resize((224, 224))
            cam = m.explain(img, class_label=m.classes[k])
            ax[0, j].imshow(img)
            ax[1, j].imshow(cam)
            short = m.classes[k].split("___")[1][:18]
            ax[0, j].set_title(f"{tag} [{s}]\n-> {short}", fontsize=8,
                               color="green" if tag == "OK" else "red")
            ax[0, j].axis("off")
            ax[1, j].axis("off")
        fig.suptitle(f"POOLED model | TRUE: {name}", fontsize=11)
        fig.tight_layout()
        out = SAVE / f"pooled_gradcam_{name}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        overview.append(out)
        print(f"{name:34s} val n {len(lst):4d} | shown correct {min(len(correct), N_EACH)} "
              f"wrong {min(len(wrong), N_EACH)} -> {out.name}")

    ims = [Image.open(o) for o in overview]
    w = max(i.width for i in ims)
    canvas = Image.new("RGB", (w, sum(i.height for i in ims)), "white")
    yoff = 0
    for i in ims:
        canvas.paste(i, (0, yoff))
        yoff += i.height
    canvas.save(SAVE / "pooled_gradcam_overview.png")
    print("saved", SAVE / "pooled_gradcam_overview.png")


if __name__ == "__main__":
    main()