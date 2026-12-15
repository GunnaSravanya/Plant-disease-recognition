import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import RUN_ROOT

rows = [json.load(open(p)) for p in RUN_ROOT.glob("*/results.json")]
if not rows:
    raise SystemExit("no finished runs yet")
df = pd.DataFrame(rows)
df.to_csv(RUN_ROOT / "all_runs.csv", index=False)

cols = ["val_macro_f1", "ext_acc", "ext_macro_f1", "ext_macro_f1_restricted", "gap_f1",
        "ext_f1_Cotton", "ext_f1_Groundnut", "ext_f1_Rice",
        "ext_pred_as_train_only", "ext_cross_crop_err", "params_M", "train_min"]
cols = [c for c in cols if c in df]
summary = df.groupby(["aug", "model"])[cols].agg(["mean", "std"]).round(4)
summary.to_csv(RUN_ROOT / "summary.csv")

pd.set_option("display.width", 250)
print("\n===== TRADITIONAL AUGMENTATION RESULTS (mean over seeds) =====")
print(df.groupby(["aug", "model"])[cols].mean().round(4).to_string())

piv = df.groupby(["model", "aug"])["ext_macro_f1"].mean().unstack()
err = df.groupby(["model", "aug"])["ext_macro_f1"].std().unstack().fillna(0)
ax = piv.plot.bar(yerr=err, capsize=3, figsize=(7, 4), rot=0)
ax.set_ylabel("External macro-F1 (unseen data)")
ax.set_title("Baseline vs traditional augmentation")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(RUN_ROOT / "ext_f1_comparison.png", dpi=150)
print("\nsaved:", RUN_ROOT / "summary.csv", "and ext_f1_comparison.png")