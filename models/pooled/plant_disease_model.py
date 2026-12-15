"""
Plant disease recognition module (rice, cotton, groundnut).

Usage in your project:
    from plant_disease_model import PlantDiseaseModel
    m = PlantDiseaseModel()                          # model next to this file, else models/final
    m = PlantDiseaseModel("models/pooled")           # choose a model folder explicitly
    r = m.predict("leaf.jpg")                        # -> dict
    r = m.predict("leaf.jpg", crop="Rice")           # restrict to one crop
    m.explain("leaf.jpg", "leaf_cam.png")            # Grad-CAM heatmap overlay

Command line:
    python plant_disease_model.py leaf.jpg
    python plant_disease_model.py leaf.jpg --crop Cotton --cam leaf_cam.png
    python plant_disease_model.py leaf.jpg --model-dir "C:\\...\\models\\pooled"
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent


def _default_model_dir():
    # 1) packaged layout: model files next to this script (models/final or models/pooled)
    if (HERE / "model_info.json").exists():
        return HERE
    # 2) project layout: <root>/models/final
    for q in HERE.parents:
        if (q / "models" / "final" / "model_info.json").exists():
            return q / "models" / "final"
    raise FileNotFoundError("model_info.json not found - run select_best_model.py first")


def _clean_state(obj):
    """Accepts a state_dict, a dict wrapping one, or a whole saved nn.Module."""
    if isinstance(obj, nn.Module):
        obj = obj.state_dict()
    if isinstance(obj, dict):
        for k in ("model", "state_dict", "model_state", "model_state_dict"):
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]
                break
    out = {}
    for k, v in obj.items():
        for pre in ("module.", "_orig_mod."):
            if k.startswith(pre):
                k = k[len(pre):]
        out[k] = v
    return out


def build_arch(arch, n_classes, state=None):
    """Returns (model, gradcam_target_layer). Adapts the head to how it was saved."""
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
        target = m.features[-1]
    elif arch == "resnet50":
        m = models.resnet50(weights=None)
        inf = m.fc.in_features
        if state is not None and "fc.1.weight" in state:
            m.fc = nn.Sequential(nn.Dropout(0.0), nn.Linear(inf, n_classes))
        else:
            m.fc = nn.Linear(inf, n_classes)
        target = m.layer4
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
        target = m.features[-1]
    else:
        raise ValueError(f"unknown arch: {arch}")
    return m, target


class PlantDiseaseModel:
    def __init__(self, model_dir=None, device=None, threshold=None):
        self.dir = Path(model_dir) if model_dir else _default_model_dir()
        info = json.loads((self.dir / "model_info.json").read_text())
        self.info = info
        self.classes = info["classes"]
        self.arch = info["arch"]
        self.threshold = threshold if threshold is not None else info.get("uncertain_below", 0.5)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        state = _clean_state(torch.load(self.dir / "model.pt", map_location="cpu", weights_only=False))
        self.model, self.target_layer = build_arch(self.arch, len(self.classes), state)
        try:
            self.model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            mine, theirs = set(self.model.state_dict()), set(state)
            raise RuntimeError(
                "checkpoint does not match the architecture.\n"
                f"  missing in checkpoint: {sorted(mine - theirs)[:8]}\n"
                f"  unexpected in checkpoint: {sorted(theirs - mine)[:8]}") from e
        self.model.to(self.device).eval()

        size = info.get("img_size", 224)
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(info.get("mean", [0.485, 0.456, 0.406]),
                                 info.get("std", [0.229, 0.224, 0.225])),
        ])

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _open(image):
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    def _crop_mask(self, crop):
        mask = torch.tensor([c.lower().startswith(crop.lower() + "___") for c in self.classes])
        if not mask.any():
            crops = sorted({c.split("___")[0] for c in self.classes})
            raise ValueError(f"unknown crop '{crop}', choose from {crops}")
        return mask

    @torch.no_grad()
    def probabilities(self, batch):
        """batch: tensor (N,3,H,W) already transformed -> softmax probs (N,C) on CPU."""
        return F.softmax(self.model(batch.to(self.device)), dim=1).cpu()

    # ---------------------------------------------------------------- public API
    def predict(self, image, crop=None, top_k=3):
        x = self.transform(self._open(image)).unsqueeze(0)
        p = self.probabilities(x)[0]
        if crop:
            p = p * self._crop_mask(crop)
            p = p / p.sum()
        conf, idx = p.topk(min(top_k, len(self.classes)))
        label = self.classes[int(idx[0])]
        crop_name, disease = label.split("___", 1)
        return {
            "label": label,
            "crop": crop_name,
            "disease": disease.replace("_", " "),
            "confidence": round(float(conf[0]), 4),
            "uncertain": float(conf[0]) < self.threshold,
            "top_k": [{"label": self.classes[int(i)], "confidence": round(float(c), 4)}
                      for c, i in zip(conf, idx)],
        }

    def explain(self, image, out_path=None, class_label=None, alpha=0.45):
        """Grad-CAM for the predicted class (or class_label). Returns a PIL image."""
        img = self._open(image)
        x = self.transform(img).unsqueeze(0).to(self.device)
        store = {}

        def fwd_hook(_, __, out):
            store["act"] = out
            out.register_hook(lambda g: store.__setitem__("grad", g))

        h = self.target_layer.register_forward_hook(fwd_hook)
        try:
            with torch.enable_grad():
                logits = self.model(x)
                c = self.classes.index(class_label) if class_label else int(logits.argmax(1))
                self.model.zero_grad()
                logits[0, c].backward()
        finally:
            h.remove()

        act, grad = store["act"][0], store["grad"][0]
        cam = F.relu((grad.mean(dim=(1, 2))[:, None, None] * act).sum(0))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = cam.detach().cpu().numpy()

        cam_img = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
        import matplotlib.cm as cm
        heat = np.uint8(cm.jet(np.asarray(cam_img) / 255.0)[..., :3] * 255)
        overlay = Image.blend(img, Image.fromarray(heat), alpha)
        if out_path:
            overlay.save(out_path)
        return overlay


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--crop", default=None, help="Rice / Cotton / Groundnut (optional)")
    ap.add_argument("--cam", default=None, help="save Grad-CAM overlay to this path")
    ap.add_argument("--model-dir", default=None, help="model folder (default: next to this file, else models/final)")
    a = ap.parse_args()

    m = PlantDiseaseModel(a.model_dir)
    print(f"model: {m.dir}  ({m.info.get('source_run', '')})")
    r = m.predict(a.image, crop=a.crop)
    print(json.dumps(r, indent=2))
    if a.cam:
        m.explain(a.image, a.cam)
        print("Grad-CAM saved:", a.cam)