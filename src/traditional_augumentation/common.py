"""Shared code for the traditional-augmentation experiments.

Augmentation policies
  baseline     : resize + flips (reference point)
  traditional  : lesion-safe classical augmentation (lighting, camera, viewpoint)
  tradv2       : traditional + background swap (lab -> field), lesion close-ups,
                 wider lighting / white balance / blur  (diagnosis-driven)
"""
import io
import json
import math
import multiprocessing as _mp
import random
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
IS_MAIN = _mp.current_process().name == "MainProcess"


# ============================================================
# PATHS (works no matter where this folder is placed)
# ============================================================
def _find_project_root():
    """Walk up from this file until a folder containing splits/classes.json is found."""
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "splits" / "classes.json").exists():
            return p
    raise FileNotFoundError(
        "Could not find splits/classes.json in any parent folder. "
        "Run prepare_data.py with DRY_RUN = False first.")


PROJECT_ROOT = _find_project_root()
SPLIT_DIR    = PROJECT_ROOT / "splits"
RUN_ROOT     = PROJECT_ROOT / "runs" / "traditional_augmentation"
if IS_MAIN:
    print(f"[common] project root: {PROJECT_ROOT}")

# ============================================================
# CONFIG
# ============================================================
IMG          = 224
EPOCHS       = 30
PATIENCE     = 7            # early stopping on internal-val macro-F1
LR_BACKBONE  = 1e-4
LR_HEAD      = 1e-3
WD           = 1e-4
LABEL_SMOOTH = 0.1
BALANCED     = True         # oversample small classes (Rosette ~95 vs Rice ~630)
NUM_WORKERS  = 4            # Windows: keep <= 4; set 0 if you get worker errors
MEAN, STD    = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
AUG_CHOICES  = ["baseline", "traditional", "tradv2"]

# ============================================================
# Data lists
# ============================================================
CLASSES = json.load(open(SPLIT_DIR / "classes.json"))
C2I = {c: i for i, c in enumerate(CLASSES)}
CROPS = np.array([c.split("___")[0] for c in CLASSES])


def load_split(name):
    return [tuple(x) for x in json.load(open(SPLIT_DIR / f"{name}.json"))]


TRAIN_S, VAL_S, EXT_S = load_split("train"), load_split("val"), load_split("external")
EXT_PRESENT = sorted({C2I[c] for _, c in EXT_S})                      # 10 shared classes
TRAIN_ONLY = [i for i in range(len(CLASSES)) if i not in EXT_PRESENT]  # 6 train-only classes


# ============================================================
# Lesion mask (heuristic: discoloured tissue inside the leaf)
# ============================================================
def lesion_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    green = (h >= 30) & (h <= 90) & (s >= 35) & (v >= 35)
    yb = ((h < 30) | (h > 160)) & (s >= 45) & (v >= 30)   # yellow / brown
    pale = (s < 45) & (v > 150)                            # grey-white (blast centres)
    dark = v < 70                                          # necrotic
    k = max(3, int(min(rgb.shape[:2]) * 0.02) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    leaf = cv2.morphologyEx((green | yb).astype(np.uint8), cv2.MORPH_CLOSE, ker)
    cnts, _ = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(leaf)
    for c in cnts:
        if cv2.contourArea(c) >= 0.02 * leaf.size:
            cv2.drawContours(filled, [c], -1, 1, cv2.FILLED)
    near_green = cv2.dilate(green.astype(np.uint8), ker, iterations=3).astype(bool)
    les = filled.astype(bool) & ~green & (yb | pale | dark) & near_green
    les = cv2.morphologyEx(les.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return les.astype(bool)


# ============================================================
# Augmentations: traditional
# ============================================================
class LesionSafeRandomResizedCrop:
    """RandomResizedCrop that rejects crops keeping < min_keep of the lesion pixels."""

    def __init__(self, size, scale=(0.45, 1.0), ratio=(3 / 4, 4 / 3), min_keep=0.85, tries=10):
        self.size, self.scale, self.ratio = size, scale, ratio
        self.min_keep, self.tries = min_keep, tries

    def __call__(self, img):
        w, h = img.size
        m = lesion_mask(np.asarray(img.resize((128, 128))))
        total = m.sum()
        sx, sy = 128 / w, 128 / h
        for _ in range(self.tries):
            area = w * h * random.uniform(*self.scale)
            ar = math.exp(random.uniform(math.log(self.ratio[0]), math.log(self.ratio[1])))
            cw, ch = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
            if not (0 < cw <= w and 0 < ch <= h):
                continue
            x, y = random.randint(0, w - cw), random.randint(0, h - ch)
            if total == 0:
                break
            kept = m[int(y * sy):int((y + ch) * sy), int(x * sx):int((x + cw) * sx)].sum() / total
            if kept >= self.min_keep:
                break
        else:
            x, y, cw, ch = 0, 0, w, h        # fallback: full image, lesions never lost
        return img.resize((self.size, self.size), Image.BILINEAR, box=(x, y, x + cw, y + ch))


class RandomJPEG:
    """Different phone cameras / compression levels."""

    def __init__(self, q=(35, 95), p=0.3):
        self.q, self.p = q, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(*self.q))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class GaussianNoise:
    """Sensor noise, applied on a tensor in [0, 1]."""

    def __init__(self, std=(0.0, 0.04), p=0.25):
        self.std, self.p = std, p

    def __call__(self, t):
        if random.random() > self.p:
            return t
        return (t + torch.randn_like(t) * random.uniform(*self.std)).clamp(0, 1)


# ============================================================
# Augmentations: v2 (background randomisation, lesion close-ups, camera/lighting)
# ============================================================
# Backgrounds: HEALTHY field photos from the TRAINING set only
# (diseased backgrounds would paste lesions onto healthy cotton leaves = wrong labels)
FIELD_BG = [p for p, c in TRAIN_S if not c.startswith("Cotton") and "Healthy" in c]


def _is_lab_background(arr):
    """True if the image border is mostly plain bright paper/table."""
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    plain = (hsv[..., 1] < 45) & (hsv[..., 2] > 140)
    b = max(2, arr.shape[0] // 10)
    border = np.concatenate([plain[:b].ravel(), plain[-b:].ravel(),
                             plain[:, :b].ravel(), plain[:, -b:].ravel()])
    return border.mean() > 0.6


def _to_lab(arr):
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


class BackgroundSwap:
    """Lab photo (leaf on paper) -> leaf pasted on a random HEALTHY field background.

    Foreground = pixels whose colour differs from the paper colour (median of the image
    border, CIE-Lab distance > de_thr). Works for green, yellow and brown leaves alike.
    Leaf pixels, and therefore all lesions, are kept unchanged.
    """

    def __init__(self, size, p=0.6, de_thr=20.0, min_fg=0.2, max_fg=0.95):
        self.size, self.p, self.de_thr = size, p, de_thr
        self.min_fg, self.max_fg = min_fg, max_fg

    def __call__(self, img):
        if random.random() > self.p or not FIELD_BG:
            return img
        arr = np.asarray(img.convert("RGB").resize((self.size, self.size)))
        if not _is_lab_background(arr):
            return img

        # ---- leaf mask from colour distance to the paper ----
        lab = _to_lab(arr)
        b = max(2, self.size // 10)
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                                 lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        paper = np.median(border, axis=0)
        fg = (np.linalg.norm(lab - paper, axis=2) > self.de_thr).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab_cc, st, _ = cv2.connectedComponentsWithStats(fg, 8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] > 0.01 * fg.size
        fg = keep[lab_cc].astype(np.uint8)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fg = np.zeros_like(fg)
        cv2.drawContours(fg, cnts, -1, 1, cv2.FILLED)          # fill holes: white lesion spots stay

        # ---- safety: skip if the leaf is too small (e.g. close-up of paper) or mask failed ----
        if not (self.min_fg <= fg.mean() <= self.max_fg):
            return img

        alpha = cv2.GaussianBlur(fg.astype(np.float32), (5, 5), 0)[..., None]
        bg = Image.open(random.choice(FIELD_BG)).convert("RGB")
        bw, bh = bg.size
        s = random.uniform(0.5, 1.0)
        cw, ch = int(bw * s), int(bh * s)
        x, y = random.randint(0, bw - cw), random.randint(0, bh - ch)
        bg = np.asarray(bg.resize((self.size, self.size), box=(x, y, x + cw, y + ch)), np.float32)
        out = alpha * arr.astype(np.float32) + (1 - alpha) * bg
        return Image.fromarray(out.clip(0, 255).astype(np.uint8))


class LesionCloseUp:
    """Close-up phone photo: small square crop centred on a lesion (anywhere if healthy)."""

    def __init__(self, size, scale=(0.12, 0.4)):
        self.size, self.scale = size, scale

    def __call__(self, img):
        w, h = img.size
        side = max(16, int(math.sqrt(random.uniform(*self.scale)) * min(w, h)))
        m = lesion_mask(np.asarray(img.resize((128, 128))))
        ys, xs = np.nonzero(m)
        if len(xs):
            k = random.randrange(len(xs))
            cx = xs[k] * w / 128 + random.uniform(-0.3, 0.3) * side
            cy = ys[k] * h / 128 + random.uniform(-0.3, 0.3) * side
        else:
            cx = random.uniform(side / 2, w - side / 2)
            cy = random.uniform(side / 2, h - side / 2)
        x = int(np.clip(cx - side / 2, 0, w - side))
        y = int(np.clip(cy - side / 2, 0, h - side))
        return img.resize((self.size, self.size), Image.BILINEAR, box=(x, y, x + side, y + side))

class MixedCrop:
    """30% lesion close-up, 70% lesion-safe wide crop.
    Lab photos (leaf on paper) never get close-ups: the lesion heuristic can lock onto the
    stem/paper, and close-ups of lab photos do not resemble field photos anyway.
    They get the wide crop, then BackgroundSwap moves them into a field scene."""

    def __init__(self, size, p_close=0.3):
        self.close = LesionCloseUp(size)
        self.wide = LesionSafeRandomResizedCrop(size)
        self.p = p_close

    def __call__(self, img):
        if random.random() < self.p and not _is_lab_background(np.asarray(img.resize((96, 96)))):
            return self.close(img)
        return self.wide(img)


class RandomWhiteBalance:
    """Different camera white balance: scale R, G, B independently (+-8%)."""

    def __init__(self, r=0.08, p=0.5):
        self.r, self.p = r, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        g = np.array([random.uniform(1 - self.r, 1 + self.r) for _ in range(3)], np.float32)
        return Image.fromarray((np.asarray(img, np.float32) * g).clip(0, 255).astype(np.uint8))


# ============================================================
# Transform pipelines
# ============================================================
def get_transform(aug, train, normalize=True):
    norm = [T.Normalize(MEAN, STD)] if normalize else []
    if not train:
        return T.Compose([T.Resize((IMG, IMG)), T.ToTensor()] + norm)

    if aug == "baseline":
        return T.Compose([T.Resize((IMG, IMG)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                          T.ToTensor()] + norm)

    if aug == "traditional":
        return T.Compose([
            LesionSafeRandomResizedCrop(IMG),                                   # lesions never cropped out
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(25)], p=0.5),
            T.RandomApply([T.RandomPerspective(0.2, p=1.0)], p=0.25),           # viewpoint
            T.RandomApply([T.ColorJitter(0.35, 0.35, 0.3, hue=0.02)], p=0.8),   # light; tiny hue keeps lesion colour
            T.RandomApply([T.GaussianBlur(5, (0.1, 1.8))], p=0.25),             # focus
            RandomJPEG(),                                                       # camera compression
            T.ToTensor(),
            GaussianNoise(),                                                    # sensor noise
        ] + norm)

    if aug == "tradv2":
        return T.Compose([
            MixedCrop(IMG),                                                     # wide crop or lesion close-up
            BackgroundSwap(IMG),                                                # lab paper -> healthy field background
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(25)], p=0.5),
            T.RandomApply([T.RandomPerspective(0.2, p=1.0)], p=0.25),
            T.RandomApply([T.ColorJitter(0.45, 0.45, 0.45, hue=0.03)], p=0.8),  # wider lighting, small hue
            RandomWhiteBalance(),                                               # camera white balance
            T.RandomApply([T.GaussianBlur(7, (0.1, 2.5))], p=0.35),             # out-of-focus phone shots
            RandomJPEG(),
            T.ToTensor(),
            GaussianNoise(),
        ] + norm)

    raise ValueError(f"unknown aug: {aug}")


# ============================================================
# Dataset / loaders
# ============================================================
class ImgDS(Dataset):
    def __init__(self, samples, tf):
        self.s, self.tf = samples, tf

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        p, c = self.s[i]
        return self.tf(Image.open(p).convert("RGB")), C2I[c]


def make_loaders(aug, batch):
    kw = dict(num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    sampler = None
    if BALANCED:
        cnt = pd.Series([c for _, c in TRAIN_S]).value_counts()
        sampler = WeightedRandomSampler([1.0 / cnt[c] for _, c in TRAIN_S], len(TRAIN_S), replacement=True)
    tr = DataLoader(ImgDS(TRAIN_S, get_transform(aug, True)), batch, sampler=sampler,
                    shuffle=sampler is None, drop_last=True, **kw)
    va = DataLoader(ImgDS(VAL_S, get_transform(aug, False)), batch * 2, **kw)
    ex = DataLoader(ImgDS(EXT_S, get_transform(aug, False)), batch * 2, **kw)
    return tr, va, ex


# ============================================================
# Metrics
# ============================================================
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            ps.append(model(x.to(device, non_blocking=True)).float().softmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def metrics(y, prob):
    pred = prob.argmax(1)
    present = np.unique(y)
    out = dict(acc=accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, labels=present, average="macro", zero_division=0),
               balanced_acc=balanced_accuracy_score(y, pred),
               cross_crop_err=float((CROPS[pred] != CROPS[y]).mean()))
    # external only: effect of the 6 classes missing from the external set
    if len(present) < len(CLASSES) and set(present) <= set(EXT_PRESENT):
        out["pred_as_train_only"] = float(np.isin(pred, TRAIN_ONLY).mean())
        p_r = prob.copy()
        p_r[:, TRAIN_ONLY] = -1
        pred_r = p_r.argmax(1)
        out["acc_restricted"] = accuracy_score(y, pred_r)
        out["macro_f1_restricted"] = f1_score(y, pred_r, labels=present, average="macro", zero_division=0)
    for cr in ["Cotton", "Groundnut", "Rice"]:
        m = CROPS[y] == cr
        if m.any():
            out[f"acc_{cr}"] = float((pred[m] == y[m]).mean())
            out[f"f1_{cr}"] = f1_score(y[m], pred[m], labels=np.unique(y[m]), average="macro", zero_division=0)
    return {k: float(v) for k, v in out.items()}


def plot_cm(y, prob, title, path):
    cm = confusion_matrix(y, prob.argmax(1), labels=range(len(CLASSES)))
    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=90, fontsize=7)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=7)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================
# Training (shared by all backbones)
# ============================================================
def run_experiment(model_name, build_fn, aug="traditional", seed=0, epochs=EPOCHS, batch=None):
    """build_fn(n_classes) -> (model, head_module)"""
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    if batch is None:
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        batch = 64 if gb >= 10 else 32

    name = f"{aug}_{model_name}_s{seed}"
    out = RUN_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        print(f"[skip] {name} already finished")
        return json.load(open(out / "results.json"))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"\n===== {name} | GPU {torch.cuda.get_device_name(0)} | batch {batch} =====")
    print(f"train {len(TRAIN_S)} | val {len(VAL_S)} | external {len(EXT_S)}")

    tr, va, ex = make_loaders(aug, batch)
    model, head = build_fn(len(CLASSES))
    model.to(device)

    head_ids = {id(p) for p in head.parameters()}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": LR_BACKBONE},
        {"params": list(head.parameters()), "lr": LR_HEAD}], weight_decay=WD)
    steps, warm = epochs * len(tr), len(tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    scaler = torch.amp.GradScaler("cuda")

    best, bad, hist, t0 = -1.0, 0, [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tl = n = 0
        te = time.time()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(y)
            n += len(y)
        mv = metrics(*predict(model, va, device))
        hist.append(dict(epoch=ep, loss=tl / n, val_acc=mv["acc"], val_f1=mv["macro_f1"]))
        print(f"ep {ep:2d} | loss {tl / n:.4f} | val acc {mv['acc']:.4f} | val F1 {mv['macro_f1']:.4f} "
              f"| {time.time() - te:.0f}s")
        if mv["macro_f1"] > best:                     # selection on INTERNAL val only
            best, bad = mv["macro_f1"], 0
            torch.save({"state_dict": model.state_dict(), "model": model_name, "aug": aug,
                        "classes": CLASSES, "epoch": ep}, out / "best.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stopping")
                break

    # ---------- final evaluation with best checkpoint ----------
    ck = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    yv, pv = predict(model, va, device)
    ye, pe = predict(model, ex, device)
    mv, me = metrics(yv, pv), metrics(ye, pe)

    plot_cm(ye, pe, f"{name} - EXTERNAL (unseen)", out / "cm_external.png")
    plot_cm(yv, pv, f"{name} - internal val", out / "cm_val.png")
    rep = classification_report(ye, pe.argmax(1), labels=np.unique(ye),
                                target_names=[CLASSES[i] for i in np.unique(ye)],
                                zero_division=0, output_dict=True)
    json.dump(rep, open(out / "external_class_report.json", "w"), indent=1)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    res = dict(run=name, model=model_name, aug=aug, seed=seed, best_epoch=ck["epoch"],
               params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
               train_min=round((time.time() - t0) / 60, 1),
               **{f"val_{k}": v for k, v in mv.items()},
               **{f"ext_{k}": v for k, v in me.items()})
    res["gap_f1"] = res["val_macro_f1"] - res["ext_macro_f1"]
    json.dump(res, open(out / "results.json", "w"), indent=1)

    print(f"\n>> {name}")
    print(f"   internal val  : acc {res['val_acc']:.4f} | macro-F1 {res['val_macro_f1']:.4f}")
    print(f"   EXTERNAL      : acc {res['ext_acc']:.4f} | macro-F1 {res['ext_macro_f1']:.4f} "
          f"| restricted F1 {res.get('ext_macro_f1_restricted', float('nan')):.4f}")
    print(f"   gap (val-ext) : {res['gap_f1']:.4f} | predicted as train-only class: "
          f"{res.get('ext_pred_as_train_only', 0):.2%}")
    del model
    torch.cuda.empty_cache()
    return res


def cli_main(model_name, build_fn):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", nargs="+", default=["baseline", "traditional"], choices=AUG_CHOICES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=None)
    a = ap.parse_args()
    for seed in a.seeds:
        for aug in a.aug:
            run_experiment(model_name, build_fn, aug, seed, a.epochs, a.batch)