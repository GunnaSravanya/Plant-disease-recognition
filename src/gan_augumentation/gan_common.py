"""Shared code for GAN / cGAN augmentation: paths, models, DiffAugment, lesion utilities.

Discriminator: residual, LeakyReLU, no spectral norm (stabilised by R1 penalty in training),
as in StyleGAN2 / StyleGAN2-ADA, the standard recipe for small datasets.
Weights are explicitly initialised (Kaiming / Xavier): PyTorch's default init shrinks the
signal ~3x per layer, which in a normalisation-free 12-layer D erases the image signal.
"""
import json
import multiprocessing as _mp
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IS_MAIN = _mp.current_process().name == "MainProcess"
D_SLOPE = 0.2
RES_SCALE = 1 / np.sqrt(2)          # keeps signal variance constant through residual blocks


# ============================================================
# Paths
# ============================================================
def _find_project_root():
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "splits" / "classes.json").exists():
            return p
    raise FileNotFoundError("splits/classes.json not found - run prepare_data.py first")


PROJECT_ROOT = _find_project_root()
SPLIT_DIR = PROJECT_ROOT / "splits"
GAN_ROOT = PROJECT_ROOT / "runs" / "gan_models"            # generator checkpoints + sample grids
SYN_ROOT = PROJECT_ROOT / "synthetic"                      # generated images used for training
CLS_RUNS = PROJECT_ROOT / "runs" / "traditional_augmentation"

CLASSES = json.load(open(SPLIT_DIR / "classes.json"))
C2I = {c: i for i, c in enumerate(CLASSES)}
TRAIN_S = [tuple(x) for x in json.load(open(SPLIT_DIR / "train.json"))]   # GANs see TRAIN split only

IMG = 128
Z_DIM = 128
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def class_paths(cls):
    return [p for p, c in TRAIN_S if c == cls]


def load_images(paths, size=IMG):
    """All images of a class as one tensor in [-1, 1] (fits easily in GPU memory)."""
    arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS))
                    for p in paths])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


def to_pil(t):
    a = ((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


# ============================================================
# Lesion utilities (same heuristic as the classifier code)
# ============================================================
def lesion_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    green = (h >= 30) & (h <= 90) & (s >= 35) & (v >= 35)
    yb = ((h < 30) | (h > 160)) & (s >= 45) & (v >= 30)
    pale = (s < 45) & (v > 150)
    dark = v < 70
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


def lesion_ratio(img):
    """Fraction of the image covered by lesion (disease-severity proxy)."""
    rgb = np.asarray(img.convert("RGB")) if isinstance(img, Image.Image) else img
    return float(lesion_mask(rgb).mean())


# ============================================================
# Classifier loading (used as the quality-check judge)
# ============================================================
def load_classifier(ckpt_path, device):
    from torchvision import models as tvm
    ck = torch.load(ckpt_path, map_location=device)
    n, name = len(ck["classes"]), ck["model"]
    if name == "resnet50":
        m = tvm.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n))
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, n))
    else:
        m = tvm.mobilenet_v3_large(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    m.load_state_dict(ck["state_dict"])
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck["classes"]


def gan_to_clf(x):
    """GAN output [-1,1] @128 -> ImageNet-normalised @224."""
    x = (x + 1) / 2
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=x.device)[None, :, None, None]
    std = torch.tensor(STD, device=x.device)[None, :, None, None]
    return (x - mean) / std


# ============================================================
# Weight initialisation (the fix: keeps the signal alive through the deep D)
# ============================================================
def init_discriminator(module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            if m.kernel_size == (1, 1):                     # shortcut convs
                nn.init.xavier_uniform_(m.weight)
            else:                                           # 3x3 convs followed by LeakyReLU
                nn.init.kaiming_normal_(m.weight, a=D_SLOPE, nonlinearity="leaky_relu")
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


def init_generator(module):
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


# ============================================================
# Generator: 128x128 residual, (conditional) BatchNorm. n_classes=0 -> unconditional
# ============================================================
class CondBN(nn.Module):
    def __init__(self, c, n_classes=0):
        super().__init__()
        self.bn = nn.BatchNorm2d(c, affine=False)
        self.n_classes = n_classes
        if n_classes > 0:
            self.gamma = nn.Embedding(n_classes, c)
            self.beta = nn.Embedding(n_classes, c)
            nn.init.ones_(self.gamma.weight)
            nn.init.zeros_(self.beta.weight)
        else:
            self.gamma = nn.Parameter(torch.ones(c))
            self.beta = nn.Parameter(torch.zeros(c))

    def forward(self, x, y=None):
        h = self.bn(x)
        if self.n_classes > 0:
            return h * self.gamma(y)[:, :, None, None] + self.beta(y)[:, :, None, None]
        return h * self.gamma[None, :, None, None] + self.beta[None, :, None, None]


class GBlock(nn.Module):
    def __init__(self, cin, cout, n_classes=0):
        super().__init__()
        self.bn1 = CondBN(cin, n_classes)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.bn2 = CondBN(cout, n_classes)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.sc = nn.Conv2d(cin, cout, 1)

    def forward(self, x, y=None):
        h = F.relu(self.bn1(x, y))
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.conv2(F.relu(self.bn2(self.conv1(h), y)))
        return h + self.sc(F.interpolate(x, scale_factor=2, mode="nearest"))


class Generator(nn.Module):
    def __init__(self, z_dim=Z_DIM, n_classes=0, ch=32):
        super().__init__()
        self.z_dim, self.n_classes = z_dim, n_classes
        mult = [16, 8, 4, 2, 1, 1]                                  # 4->8->16->32->64->128
        self.ch0 = ch * mult[0]
        self.fc = nn.Linear(z_dim, 4 * 4 * self.ch0)
        self.blocks = nn.ModuleList([GBlock(ch * mult[i], ch * mult[i + 1], n_classes) for i in range(5)])
        self.bn = nn.BatchNorm2d(ch * mult[-1])
        self.out = nn.Conv2d(ch * mult[-1], 3, 3, 1, 1)
        init_generator(self)

    def forward(self, z, y=None):
        h = self.fc(z).view(z.size(0), self.ch0, 4, 4)
        for b in self.blocks:
            h = b(h, y)
        return torch.tanh(self.out(F.relu(self.bn(h))))


@torch.no_grad()
def refresh_bn(G, device, batches=20, bs=64):
    """Recompute BatchNorm statistics for the (EMA) generator so they match its weights."""
    bns = [m for m in G.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                     # cumulative average over the batches below
    G.train()
    for _ in range(batches):
        z = torch.randn(bs, G.z_dim, device=device)
        y = torch.randint(0, G.n_classes, (bs,), device=device) if G.n_classes > 0 else None
        G(z, y)
    for m in bns:
        m.momentum = 0.1
    G.eval()


# ============================================================
# Discriminator: residual, LeakyReLU, no spectral norm (R1 penalty in training)
# ============================================================
class DBlock(nn.Module):
    def __init__(self, cin, cout, down=True, first=False):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.sc = nn.Conv2d(cin, cout, 1) if (cin != cout or down) else None
        self.down, self.first = down, first

    def forward(self, x):
        h = x if self.first else F.leaky_relu(x, D_SLOPE)
        h = self.conv2(F.leaky_relu(self.conv1(h), D_SLOPE))
        if self.down:
            h = F.avg_pool2d(h, 2)
        s = x
        if self.sc is not None:
            if self.down:
                s = F.avg_pool2d(s, 2)
            s = self.sc(s)
        return (h + s) * RES_SCALE


class Discriminator(nn.Module):
    def __init__(self, n_classes=0, ch=32):
        super().__init__()
        self.n_classes = n_classes
        self.blocks = nn.Sequential(
            DBlock(3, ch, first=True),          # 64
            DBlock(ch, ch * 2),                 # 32
            DBlock(ch * 2, ch * 4),             # 16
            DBlock(ch * 4, ch * 8),             # 8
            DBlock(ch * 8, ch * 16),            # 4
            DBlock(ch * 16, ch * 16, down=False),
        )
        self.linear = nn.Linear(ch * 16, 1)
        if n_classes > 0:
            self.embed = nn.Embedding(n_classes, ch * 16)          # projection discriminator
        init_discriminator(self)
        if n_classes > 0:
            nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, x, y=None):
        h = F.leaky_relu(self.blocks(x), D_SLOPE).mean(dim=(2, 3))
        out = self.linear(h).squeeze(1)
        if self.n_classes > 0:
            out = out + (self.embed(y) * h).sum(1)
        return out


@torch.no_grad()
def ema_update(g_ema, g, decay=0.999):
    for pe, p in zip(g_ema.parameters(), g.parameters()):
        pe.lerp_(p, 1 - decay)
    for be, b in zip(g_ema.buffers(), g.buffers()):
        be.copy_(b)


# ============================================================
# DiffAugment (Zhao et al. 2020): same random aug on real AND fake -> D can't memorise
# ============================================================
def diff_augment(x):
    return _cutout(_translation(_color(x))).contiguous()


def _color(x):
    b = x.size(0)
    x = x + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
    m = x.mean(1, keepdim=True)
    x = (x - m) * (torch.rand(b, 1, 1, 1, device=x.device) * 2) + m
    m = x.mean([1, 2, 3], keepdim=True)
    return (x - m) * (torch.rand(b, 1, 1, 1, device=x.device) + 0.5) + m


def _translation(x, ratio=0.125):
    b, _, h, w = x.shape
    sx, sy = int(h * ratio + 0.5), int(w * ratio + 0.5)
    tx = torch.randint(-sx, sx + 1, (b, 1, 1), device=x.device)
    ty = torch.randint(-sy, sy + 1, (b, 1, 1), device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(h, device=x.device),
                                torch.arange(w, device=x.device), indexing="ij")
    gx = torch.clamp(gx + tx + 1, 0, h + 1)
    gy = torch.clamp(gy + ty + 1, 0, w + 1)
    xp = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return xp.permute(0, 2, 3, 1).contiguous()[gb, gx, gy].permute(0, 3, 1, 2)


def _cutout(x, ratio=0.25):
    b, _, h, w = x.shape
    ch, cw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    ox = torch.randint(0, h + (1 - ch % 2), (b, 1, 1), device=x.device)
    oy = torch.randint(0, w + (1 - cw % 2), (b, 1, 1), device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(ch, device=x.device),
                                torch.arange(cw, device=x.device), indexing="ij")
    gx = torch.clamp(gx + ox - ch // 2, 0, h - 1)
    gy = torch.clamp(gy + oy - cw // 2, 0, w - 1)
    mask = torch.ones(b, h, w, dtype=x.dtype, device=x.device)
    mask[gb, gx, gy] = 0
    return x * mask.unsqueeze(1)