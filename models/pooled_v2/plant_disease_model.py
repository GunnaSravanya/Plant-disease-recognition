"""
Plant disease recognition module (rice, cotton, groundnut) with a photo-quality gate.

Usage in your project:
    from plant_disease_model import PlantDiseaseModel
    m = PlantDiseaseModel("models/pooled")
    r = m.predict("leaf.jpg", crop="Rice")       # -> dict with prediction + quality check
    if r["retake"]:
        print(r["message"])                      # ask the farmer for a better photo
    m.explain("leaf.jpg", "leaf_cam.png")        # Grad-CAM heatmap overlay

Quality gate (if <model_dir>/photo_gate exists): blur, brightness, close-up vs field view.

Command line:
    python plant_disease_model.py leaf.jpg --model-dir "C:\\...\\models\\pooled" [--crop Rice] [--cam out.png] [--no-quality]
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

MESSAGES = {
    "blurry": "Photo is blurry - hold the phone still and tap the screen to focus on the leaf.",
    "too_dark": "Photo is too dark - take the photo in daylight.",
    "too_bright": "Photo is too bright - avoid direct sun glare on the leaf.",
    "field_view": "Too far away - take a close-up of ONE affected leaf so the spots are clearly visible.",
}


def quality_scores(img):
    """sharpness = variance of the Laplacian, brightness = mean grey level (both on a 512x512 grey copy)."""
    g = np.asarray(img.convert("L").resize((512, 512), Image.BILINEAR), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return {"sharpness": float(lap.var()), "brightness": float(g.mean())}


def _default_model_dir():
    if (HERE / "model_info.json").exists():
        return HERE
    for q in HERE.parents:
        if (q / "models" / "final" / "model_info.json").exists():
            return q / "models" / "final"
    raise FileNotFoundError("model_info.json not found - run select_best_model.py first")


def _clean_state(obj):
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
    elif arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=None)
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
            transforms.Resize((size, size)), transforms.ToTensor(),
            transforms.Normalize(info.get("mean", [0.485, 0.456, 0.406]), info.get("std", [0.229, 0.224, 0.225]))])

        # ---- optional photo-quality gate
        self.gate, self.gate_info = None, None
        gdir = self.dir / "photo_gate"
        if (gdir / "gate_info.json").exists() and (gdir / "gate.pt").exists():
            self.gate_info = json.loads((gdir / "gate_info.json").read_text())
            self.gate, _ = build_arch(self.gate_info["arch"], 2)
            self.gate.load_state_dict(torch.load(gdir / "gate.pt", map_location="cpu", weights_only=False))
            self.gate.to(self.device).eval()
            gs = self.gate_info.get("img_size", 224)
            self.gate_tf = transforms.Compose([
                transforms.Resize((gs, gs)), transforms.ToTensor(),
                transforms.Normalize(self.gate_info["mean"], self.gate_info["std"])])

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _open(image):
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    def _crop_mask(self, crop):
        mask = torch.tensor([c.lower().startswith(crop.lower() + "___") for c in self.classes])
        if not mask.any():
            raise ValueError(f"unknown crop '{crop}', choose from {sorted({c.split('___')[0] for c in self.classes})}")
        return mask

    @torch.no_grad()
    def probabilities(self, batch):
        return F.softmax(self.model(batch.to(self.device)), dim=1).cpu()

    # ---------------------------------------------------------------- quality gate
    @torch.no_grad()
    def check_quality(self, image):
        img = self._open(image)
        q = quality_scores(img)
        issues = []
        if self.gate_info is not None:
            gi = self.gate_info
            if q["sharpness"] < gi["sharpness_min"]:
                issues.append("blurry")
            if q["brightness"] < gi["brightness_min"]:
                issues.append("too_dark")
            if q["brightness"] > gi["brightness_max"]:
                issues.append("too_bright")
            p_field = float(F.softmax(self.gate(self.gate_tf(img).unsqueeze(0).to(self.device)), 1)[0, 1])
            q["field_view_prob"] = round(p_field, 4)
            if p_field >= gi.get("field_view_threshold", 0.5):
                issues.append("field_view")
        q["sharpness"] = round(q["sharpness"], 1)
        q["brightness"] = round(q["brightness"], 1)
        q["ok"] = not issues
        q["issues"] = issues
        q["gate_available"] = self.gate_info is not None
        return q

    # ---------------------------------------------------------------- public API
    def predict(self, image, crop=None, top_k=3, check_quality=True):
        img = self._open(image)
        p = self.probabilities(self.transform(img).unsqueeze(0))[0]
        if crop:
            p = p * self._crop_mask(crop)
            p = p / p.sum()
        conf, idx = p.topk(min(top_k, len(self.classes)))
        label = self.classes[int(idx[0])]
        crop_name, disease = label.split("___", 1)
        out = {
            "label": label, "crop": crop_name, "disease": disease.replace("_", " "),
            "confidence": round(float(conf[0]), 4),
            "uncertain": float(conf[0]) < self.threshold,
            "top_k": [{"label": self.classes[int(i)], "confidence": round(float(c), 4)} for c, i in zip(conf, idx)],
            "retake": False, "message": None,
        }
        if check_quality:
            q = self.check_quality(img)
            out["quality"] = q
            if not q["ok"]:
                out["retake"] = True
                out["uncertain"] = True
                out["message"] = " ".join(MESSAGES[i] for i in q["issues"])
        return out

    def explain(self, image, out_path=None, class_label=None, alpha=0.45):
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
        cam = ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).detach().cpu().numpy()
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
    ap.add_argument("--crop", default=None)
    ap.add_argument("--cam", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--no-quality", action="store_true")
    a = ap.parse_args()
    m = PlantDiseaseModel(a.model_dir)
    print(f"model: {m.dir} ({m.info.get('source_run', '')}) | quality gate: {'yes' if m.gate else 'no'}")
    print(json.dumps(m.predict(a.image, crop=a.crop, check_quality=not a.no_quality), indent=2))
    if a.cam:
        m.explain(a.image, a.cam)
        print("Grad-CAM saved:", a.cam)