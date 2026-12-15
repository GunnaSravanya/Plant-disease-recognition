# ============================================================
# STEP 1: DATA PREPROCESSING
# Rice / Cotton / Groundnut, train_data + external_data
# ============================================================
import os, re, json, csv, hashlib
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps
import matplotlib
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
# Project root = folder that contains src/ and dataset/
try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent      # running as src/prepare_data.py
except NameError:
    PROJECT_ROOT = Path.cwd()                                  # running in Jupyter
    if PROJECT_ROOT.name == "src":
        PROJECT_ROOT = PROJECT_ROOT.parent

DATASET_ROOT = PROJECT_ROOT / "dataset"       # contains train_data/ and external_data/
TRAIN_DIR    = "train_data"
EXTERNAL_DIR = "external_data"
OUT_DIR      = PROJECT_ROOT / "processed"     # cleaned + resized images
SPLIT_DIR    = PROJECT_ROOT / "splits"        # train/val/external lists
REPORT_DIR   = PROJECT_ROOT / "reports"
IMG_SIZE     = 256                            # saved size; models use 224
VAL_FRAC     = 0.15                           # internal validation (same domain as train)
MIN_SIDE     = 64                             # drop images smaller than this
DHASH_THR    = 4                              # near-duplicate threshold (0 = identical, max 64)
SEED         = 42
WORKERS      = 8
DRY_RUN      = False                           # True = only print class mapping
# ----------------------------------------

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jfif"}

# Folder name -> canonical class. Handles spelling differences
# (Alternia/Alternaria, Fussarium/Fusarium, "Blast" vs "Leaf Blast", etc.)
DISEASE_RULES = {
    "Cotton": [("Alternaria_Leaf_Spot", r"alter"),
               ("Bacterial_Blight",     r"bacter"),
               ("Fusarium_Wilt",        r"fus+ar"),
               ("Verticillium_Wilt",    r"vert"),
               ("Healthy",              r"health")],
    "Groundnut": [("Alternaria_Leaf_Spot", r"alter"),
                  ("Leaf_Spot_Early_Late", r"early|late|leaf ?spot"),  # checked after Alternaria
                  ("Rosette",              r"roset"),
                  ("Rust",                 r"rust"),
                  ("Healthy",              r"health")],
    "Rice": [("Bacterial_Leaf_Blight", r"bacter"),
             ("Brown_Spot",            r"brown"),
             ("Leaf_Scald",            r"scald"),
             ("Sheath_Blight",         r"sheath"),
             ("Leaf_Blast",            r"blast"),
             ("Healthy",               r"health")],
}
CROP_RULES = [("Cotton", r"cotton"), ("Groundnut", r"ground|peanut"), ("Rice", r"rice|paddy")]


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def map_crop(name):
    for crop, pat in CROP_RULES:
        if re.search(pat, norm(name)):
            return crop
    return None


def map_class(crop, disease_folder):
    for cname, pat in DISEASE_RULES.get(crop, []):
        if re.search(pat, norm(disease_folder)):
            return f"{crop}___{cname}"
    return None


def scan(root):
    classes, rows = defaultdict(list), []
    for crop_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        crop = map_crop(crop_dir.name)
        for d in sorted(p for p in crop_dir.iterdir() if p.is_dir()):
            cls = map_class(crop, d.name) if crop else None
            files = [str(p) for p in d.rglob("*") if p.suffix.lower() in IMG_EXT]
            rows.append((f"{crop_dir.name}/{d.name}", cls, len(files)))
            if cls:
                classes[cls] += files
    return classes, rows


def dhash(img, size=8):
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def inspect(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if min(w, h) < MIN_SIDE:
                return dict(path=path, ok=False, reason=f"too small {w}x{h}")
            return dict(path=path, ok=True, md5=hashlib.md5(raw).hexdigest(),
                        dhash=dhash(im), w=w, h=h)
    except Exception as e:
        return dict(path=path, ok=False, reason=f"unreadable ({type(e).__name__})")


def resize_save(job):
    src, dst = job
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        # full-frame resize (no crop) -> lesions at image borders are kept
        im.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS).save(dst, "JPEG", quality=95)


def main():
    # ---------- 0. path check ----------
    print("Project root :", PROJECT_ROOT)
    print("Dataset root :", DATASET_ROOT, "| exists:", DATASET_ROOT.exists())
    if not DATASET_ROOT.exists():
        print("Inside project folder:", [p.name for p in PROJECT_ROOT.iterdir()])
        raise SystemExit("Dataset folder not found -> fix DATASET_ROOT using the list above.")
    print("Inside dataset:", [p.name for p in DATASET_ROOT.iterdir()])
    for sub in (TRAIN_DIR, EXTERNAL_DIR):
        if not (DATASET_ROOT / sub).exists():
            raise SystemExit(f"Missing folder: {DATASET_ROOT / sub}  -> fix TRAIN_DIR / EXTERNAL_DIR")

    # ---------- 1. class mapping ----------
    train_raw, train_rows = scan(DATASET_ROOT / TRAIN_DIR)
    ext_raw, ext_rows = scan(DATASET_ROOT / EXTERNAL_DIR)

    print("\n==== Folder -> class mapping ====")
    for tag, rows in [("TRAIN", train_rows), ("EXTERNAL", ext_rows)]:
        for rel, cls, n in rows:
            print(f"[{tag:8s}] {rel:45s} -> {cls or '!!! UNMAPPED'} ({n})")

    unmapped = [r[0] for r in train_rows + ext_rows if r[1] is None]
    if unmapped:
        raise SystemExit(f"\nUnmapped folders: {unmapped}\nTell me these names and I'll fix DISEASE_RULES.")

    CLASSES = sorted(train_raw)
    ext_only = sorted(set(ext_raw) - set(CLASSES))
    print(f"\n{len(CLASSES)} training classes")
    print("External covers:", sorted(set(ext_raw) & set(CLASSES)))
    print("Train-only (not tested externally):", sorted(set(CLASSES) - set(ext_raw)))
    if ext_only:
        print("WARNING external classes not in train (dropped):", ext_only)

    if DRY_RUN:
        print("\nDRY_RUN=True -> check the mapping above, then set DRY_RUN=False and rerun.")
        return

    # ---------- 2. inspect images (corrupt / tiny / hashes) ----------
    jobs = [(p, c, "train") for c, ps in train_raw.items() for p in ps] + \
           [(p, c, "external") for c, ps in ext_raw.items() if c in CLASSES for p in ps]
    print(f"\nInspecting {len(jobs)} images ...")
    with ThreadPoolExecutor(WORKERS) as ex:
        info = list(ex.map(inspect, [j[0] for j in jobs]))

    removed, recs = [], {"train": [], "external": []}
    for (p, c, split), r in zip(jobs, info):
        if r["ok"]:
            recs[split].append(dict(r, cls=c))
        else:
            removed.append(dict(split=split, cls=c, path=p, reason=r["reason"]))

    # ---------- 3. exact duplicates inside each split ----------
    for split in recs:
        seen, keep = {}, []
        for r in recs[split]:
            if r["md5"] in seen:
                other = seen[r["md5"]]["cls"]
                reason = "exact duplicate" if other == r["cls"] else f"duplicate, conflicting label ({other})"
                removed.append(dict(split=split, cls=r["cls"], path=r["path"], reason=reason))
            else:
                seen[r["md5"]] = r
                keep.append(r)
        recs[split] = keep

    # ---------- 4. LEAKAGE: external images that also appear in train ----------
    tr_h = np.array([r["dhash"] for r in recs["train"]], dtype=np.uint64)
    lut = np.array([bin(i).count("1") for i in range(256)], np.uint8)

    def popcount(x):
        return lut[x.view(np.uint8)].reshape(-1, 8).sum(1)

    print("Checking train <-> external leakage ...")
    leak = np.array([(popcount(tr_h ^ np.uint64(r["dhash"])) <= DHASH_THR).any()
                     for r in recs["external"]], dtype=bool)
    leak_by_cls = Counter(r["cls"] for r, l in zip(recs["external"], leak) if l)
    for r, l in zip(recs["external"], leak):
        if l:
            removed.append(dict(split="external", cls=r["cls"], path=r["path"],
                                reason="near-duplicate of a train image (leakage)"))
    recs["external"] = [r for r, l in zip(recs["external"], leak) if not l]
    print(f"Leakage: removed {int(leak.sum())} external images found in train")

    # ---------- 5. resize + save ----------
    new = {"train": [], "external": []}
    save_jobs = []
    for split in recs:
        for r in recs[split]:
            d = OUT_DIR / split / r["cls"]
            d.mkdir(parents=True, exist_ok=True)
            dst = d / f"{Path(r['path']).stem[:60]}_{r['md5'][:8]}.jpg"
            save_jobs.append((r["path"], str(dst)))
            new[split].append((str(dst.resolve()), r["cls"]))     # absolute path

    print(f"Resizing {len(save_jobs)} images to {IMG_SIZE}x{IMG_SIZE} ...")
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(resize_save, save_jobs))

    # ---------- 6. stratified train / internal-val split ----------
    rng = np.random.default_rng(SEED)
    by = defaultdict(list)
    for p, c in new["train"]:
        by[c].append(p)
    train, val = [], []
    for c in CLASSES:
        ps = sorted(by[c])
        rng.shuffle(ps)
        k = max(1, round(len(ps) * VAL_FRAC))
        val += [(p, c) for p in ps[:k]]
        train += [(p, c) for p in ps[k:]]
    external = new["external"]

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, s in [("train", train), ("val", val), ("external", external)]:
        with open(SPLIT_DIR / f"{name}.json", "w") as f:
            json.dump(s, f)
    with open(SPLIT_DIR / "classes.json", "w") as f:
        json.dump(CLASSES, f, indent=1)

    # ---------- 7. report ----------
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ct = Counter(c for _, c in train)
    cv = Counter(c for _, c in val)
    ce = Counter(c for _, c in external)

    with open(REPORT_DIR / "removed_files.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "cls", "path", "reason"])
        w.writeheader()
        w.writerows(removed)

    totals = [ct[c] + cv[c] for c in CLASSES]
    sizes = np.array([(r["w"], r["h"]) for s in recs for r in recs[s]])
    lines = [
        "# Data report",
        f"- Classes: {len(CLASSES)} train, {sum(ce[c] > 0 for c in CLASSES)} in external",
        f"- Train / val / external: {len(train)} / {len(val)} / {len(external)}",
        f"- Train imbalance (max/min): {max(totals) / max(min(totals), 1):.1f}x",
        f"- Original sizes: width {sizes[:, 0].min()}-{sizes[:, 0].max()}, "
        f"height {sizes[:, 1].min()}-{sizes[:, 1].max()}",
        f"- Removed: {dict(Counter(r['reason'].split(' (')[0] for r in removed))}",
        "",
        "| class | train | val | external | leaked->removed |",
        "|---|---:|---:|---:|---:|",
    ] + [f"| {c} | {ct[c]} | {cv[c]} | {ce[c] or '-'} | {leak_by_cls.get(c, 0)} |" for c in CLASSES]
    (REPORT_DIR / "data_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))

    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - 0.2, totals, 0.4, label="train + val")
    ax.bar(x + 0.2, [ce[c] for c in CLASSES], 0.4, label="external (unseen)")
    ax.set_xticks(x, [c.replace("___", "\n") for c in CLASSES], rotation=90, fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("images (log scale)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "class_distribution.png", dpi=150)
    print(f"\nSaved: {SPLIT_DIR}, {OUT_DIR}, {REPORT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()