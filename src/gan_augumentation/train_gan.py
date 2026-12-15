"""Step 3a: train one unconditional GAN per class (train split only).

  python train_gan.py                                              # all 16 classes
  python train_gan.py --classes Cotton___Alternaria_Leaf_Spot --iters 3000   # quick check
Resumable: rerun the same command after a stop. Finished classes are skipped.

Recipe (StyleGAN2-ADA style, for small datasets):
  non-saturating logistic loss, R1 gradient penalty on real images, DiffAugment,
  residual LeakyReLU discriminator without spectral norm, EMA generator with BN refresh.
"""
import argparse
import copy
import json
import time
from collections import deque

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from gan_common import (CLASSES, GAN_ROOT, Z_DIM, Discriminator, Generator, class_paths,
                        diff_augment, ema_update, load_images, refresh_bn)


def random_flip(x):
    b = x.size(0)
    fh = torch.rand(b, device=x.device) < 0.5
    fv = torch.rand(b, device=x.device) < 0.5
    x = torch.where(fh[:, None, None, None], x.flip(3), x)
    return torch.where(fv[:, None, None, None], x.flip(2), x)


def r1_penalty(D, real_aug):
    """R1: squared gradient norm of D on real images (Mescheder et al. 2018)."""
    x = real_aug.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(D(x).sum(), x, create_graph=True)
    return g.pow(2).sum(dim=[1, 2, 3]).mean()


def save_samples(G_ema, z_vis, path, device):
    refresh_bn(G_ema, device)
    with torch.no_grad():
        save_image((G_ema(z_vis) + 1) / 2, path, nrow=8)


def train_class(cls, a, device):
    out = GAN_ROOT / "gan" / cls
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        print(f"[skip] {cls} already trained")
        return

    X = load_images(class_paths(cls)).to(device)
    n = len(X)
    print(f"\n===== GAN {cls} | {n} real images | {a.iters} iterations =====")

    G = Generator(Z_DIM, 0, a.ch).to(device)
    D = Discriminator(0, a.ch).to(device)
    G_ema = copy.deepcopy(G).eval()
    opt_g = torch.optim.Adam(G.parameters(), a.lr_g, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), a.lr_d, betas=(0.0, 0.99))
    start = 1

    ck = out / "ckpt.pt"
    if ck.exists():                                       # resume after an interruption
        s = torch.load(ck, map_location=device)
        G.load_state_dict(s["G"])
        D.load_state_dict(s["D"])
        G_ema.load_state_dict(s["G_ema"])
        opt_g.load_state_dict(s["opt_g"])
        opt_d.load_state_dict(s["opt_d"])
        start = s["step"] + 1
        print(f"resuming at step {start}")

    gen = torch.Generator(device="cpu").manual_seed(0)
    z_vis = torch.randn(64, Z_DIM, generator=gen).to(device)     # fixed noise -> comparable grids
    gap_hist = deque(maxlen=200)
    t0 = time.time()

    for step in range(start, a.iters + 1):
        # ---- discriminator: non-saturating loss + lazy R1 on augmented real images ----
        real_aug = diff_augment(random_flip(X[torch.randint(0, n, (a.batch,), device=device)]))
        with torch.no_grad():
            fake = G(torch.randn(a.batch, Z_DIM, device=device))
        d_real = D(real_aug)
        d_fake = D(diff_augment(fake))
        loss_d = F.softplus(-d_real).mean() + F.softplus(d_fake).mean()
        if step % a.r1_every == 0:
            loss_d = loss_d + 0.5 * a.r1_gamma * a.r1_every * r1_penalty(D, real_aug)
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()
        gap_hist.append((d_real.mean() - d_fake.mean()).item())

        # ---- generator ----
        fake = G(torch.randn(a.batch, Z_DIM, device=device))
        loss_g = F.softplus(-D(diff_augment(fake))).mean()
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        ema_update(G_ema, G, a.ema)

        if step % 500 == 0 or step == start:
            it_s = (step - start + 1) / (time.time() - t0)
            eta = (a.iters - step) / max(it_s, 1e-6) / 60
            gap = sum(gap_hist) / len(gap_hist)
            print(f"[{cls}] step {step:6d} | D {loss_d.item():.3f} | G {loss_g.item():.3f} "
                  f"| D(real) {d_real.mean().item():+.2f} D(fake) {d_fake.mean().item():+.2f} "
                  f"| D std {d_real.std().item():.2f} | {it_s:.1f} it/s | ETA {eta:.1f} min")
            if step >= 1000 and abs(gap) < 0.05:
                print(f"   WARNING: D cannot separate real/fake (avg gap {gap:+.3f})")

        if step % a.sample_every == 0 or step == a.iters:
            save_samples(G_ema, z_vis, out / f"samples_{step:06d}.png", device)
            torch.save(dict(G=G.state_dict(), D=D.state_dict(), G_ema=G_ema.state_dict(),
                            opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(), step=step), ck)

    # ---- final: generator for sampling + real-vs-fake grid ----
    refresh_bn(G_ema, device)
    torch.save(dict(G_ema=G_ema.state_dict(), n_classes=0, z_dim=Z_DIM, ch=a.ch, cls=cls), out / "G_ema.pt")
    with torch.no_grad():
        fake = (G_ema(z_vis[:16]) + 1) / 2
    real = (X[torch.randperm(n, device=device)[:16]] + 1) / 2
    save_image(torch.cat([real, fake]), out / "real_top_fake_bottom.png", nrow=8)
    json.dump(dict(cls=cls, n_real=n, iters=a.iters, lr_g=a.lr_g, lr_d=a.lr_d,
                   r1_gamma=a.r1_gamma, minutes=round((time.time() - t0) / 60, 1)),
              open(out / "done.json", "w"), indent=1)
    ck.unlink(missing_ok=True)
    del G, D, G_ema, X
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="*", default=None)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr_g", type=float, default=2e-4)
    ap.add_argument("--lr_d", type=float, default=2e-4)
    ap.add_argument("--r1_gamma", type=float, default=0.2)
    ap.add_argument("--r1_every", type=int, default=4, help="lazy regularisation interval")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ch", type=int, default=32)
    ap.add_argument("--sample_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    for cls in a.classes or CLASSES:
        train_class(cls, a, device)
    print(f"\nAll done. Samples in {GAN_ROOT / 'gan'}")


if __name__ == "__main__":
    main()