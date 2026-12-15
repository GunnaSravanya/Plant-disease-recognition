"""
Grad-CAM figure for the paper: for each external class, 4 correct + 4 wrong
predictions (random, fixed seed), original on top, heatmap below.
Saves: runs/final_model/gradcam_<class>.png and gradcam_overview.png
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
from plant_disease_model import PlantDiseaseModel
from select_best_model import OUT, ROOT, load_classes, load_external

N_EACH = 4
SAVE = ROOT / "runs" / "final_model"
SAVE.mkdir(parents=True, exist_ok=True)


def main():
    random.seed(0)
    classes = load_classes()
    items = load_external(classes)
    m = PlantDiseaseModel(OUT)

    by_class = {}
    for p, y in items:
        by_class.setdefault(y, []).append(p)

    overview = []
    for y, paths in sorted(by_class.items()):
        random.shuffle(paths)
        correct, wrong = [], []
        for i in range(0, min(len(paths), 640), 64):          # sample at most 640 per class
            chunk = paths[i:i + 64]
            x = torch.stack([m.transform(Image.open(p).convert("RGB")) for p in chunk])
            pred = m.probabilities(x).argmax(1).tolist()
            for p, k in zip(chunk, pred):
                (correct if k == y else wrong).append((p, k))
            if len(correct) >= N_EACH and len(wrong) >= N_EACH:
                break
        picks = [("OK", p, k) for p, k in correct[:N_EACH]] + [("WRONG", p, k) for p, k in wrong[:N_EACH]]
        if not picks:
            continue

        fig, ax = plt.subplots(2, len(picks), figsize=(2.2 * len(picks), 4.8))
        if len(picks) == 1:
            ax = ax.reshape(2, 1)
        for j, (tag, p, k) in enumerate(picks):
            img = Image.open(p).convert("RGB").resize((224, 224))
            cam = m.explain(img, class_label=classes[k])
            ax[0, j].imshow(img)
            ax[1, j].imshow(cam)
            short = classes[k].split("___")[1][:18]
            ax[0, j].set_title(f"{tag}\n-> {short}", fontsize=8, color="green" if tag == "OK" else "red")
            for a in ax[:, j]:
                a.axis("off")
        fig.suptitle(f"TRUE: {classes[y]}", fontsize=11)
        fig.tight_layout()
        out = SAVE / f"gradcam_{classes[y]}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        overview.append(out)
        print(f"{classes[y]:34s} correct {len(correct):3d} wrong {len(wrong):3d} -> {out.name}")

    # stack all class figures into one tall overview image
    ims = [Image.open(o) for o in overview]
    w = max(i.width for i in ims)
    canvas = Image.new("RGB", (w, sum(i.height for i in ims)), "white")
    yoff = 0
    for i in ims:
        canvas.paste(i, (0, yoff))
        yoff += i.height
    canvas.save(SAVE / "gradcam_overview.png")
    print("saved", SAVE / "gradcam_overview.png")


if __name__ == "__main__":
    main()