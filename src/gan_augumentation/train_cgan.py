"""Step 4a: train ONE class-conditional GAN for all 16 classes (train split only).

  python train_cgan.py                 # full run: 80k iters x batch 64 (= same budget as 16 per-class GANs)
  python train_cgan.py --iters 3000    # quick check
Resumable. Recipe = per-class GAN recipe + conditional BN (G) + projection discriminator (D)
+ class-balanced real batches.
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
from train_gan import random_flip


def r1_penalty(D, x, y):
    x = x.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(D(x, y).sum(), x, create_graph=True)
    return g.pow(2).sum(dim=[1, 2, 3]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=80000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr_g", type=float, default=2e-4)
    ap.add_argument("--lr_d", type=float, default=2e-4)
    ap.add_argument("--r1_gamma", type=float, default=0.2)
    ap.add_argument("--r1_every", type=int, default=4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ch", type=int, default=32)
    ap.add_argument("--sample_every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    out = GAN_ROOT / "cgan"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        print("cGAN already trained (delete runs/gan_models/cgan to retrain)")
        return

    # ---- all training images, grouped by class (class-balanced sampling) ----
    C = len(CLASSES)
    xs, starts, counts, s = [], [], [], 0
    for c in CLASSES:
        x = load_images(class_paths(c))
        xs.append(x)
        starts.append(s)
        counts.append(len(x))
        s += len(x)
    X = torch.cat(xs).to(device)
    starts = torch.tensor(starts, device=device)
    counts = torch.tensor(counts, device=device)
    print(f"===== cGAN | {len(X)} real images, {C} classes | {a.iters} iters x batch {a.batch} =====")

    def sample_real(b):
        y = torch.randint(0, C, (b,), device=device)                    # uniform over classes
        idx = starts[y] + (torch.rand(b, device=device) * counts[y]).long()
        return X[idx], y

    G = Generator(Z_DIM, C, a.ch).to(device)
    D = Discriminator(C, a.ch).to(device)
    G_ema = copy.deepcopy(G).eval()
    opt_g = torch.optim.Adam(G.parameters(), a.lr_g, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), a.lr_d, betas=(0.0, 0.99))
    start = 1

    ck = out / "ckpt.pt"
    if ck.exists():
        try:
            st = torch.load(ck, map_location=device)
            G.load_state_dict(st["G"])
            D.load_state_dict(st["D"])
            G_ema.load_state_dict(st["G_ema"])
            opt_g.load_state_dict(st["opt_g"])
            opt_d.load_state_dict(st["opt_d"])
            start = st["step"] + 1
            print(f"resuming at step {start}")
        except Exception as e:
            print(f"WARNING: checkpoint unreadable ({type(e).__name__}) - starting from step 1")
            ck.unlink(missing_ok=True)

    gen = torch.Generator(device="cpu").manual_seed(0)
    z_vis = torch.randn(8 * C, Z_DIM, generator=gen).to(device)
    y_vis = torch.arange(C, device=device).repeat_interleave(8)          # one row per class
    gap_hist = deque(maxlen=200)
    t0 = time.time()

    for step in range(start, a.iters + 1):
        # ---- discriminator ----
        real, y = sample_real(a.batch)
        real_aug = diff_augment(random_flip(real))
        with torch.no_grad():
            fake = G(torch.randn(a.batch, Z_DIM, device=device), y)
        d_real = D(real_aug, y)
        d_fake = D(diff_augment(fake), y)
        loss_d = F.softplus(-d_real).mean() + F.softplus(d_fake).mean()
        if step % a.r1_every == 0:
            loss_d = loss_d + 0.5 * a.r1_gamma * a.r1_every * r1_penalty(D, real_aug, y)
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()
        gap_hist.append((d_real.mean() - d_fake.mean()).item())

        # ---- generator ----
        yg = torch.randint(0, C, (a.batch,), device=device)
        fake = G(torch.randn(a.batch, Z_DIM, device=device), yg)
        loss_g = F.softplus(-D(diff_augment(fake), yg)).mean()
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        ema_update(G_ema, G, a.ema)

        if step % 500 == 0 or step == start:
            it_s = (step - start + 1) / (time.time() - t0)
            eta = (a.iters - step) / max(it_s, 1e-6) / 60
            gap = sum(gap_hist) / len(gap_hist)
            print(f"[cGAN] step {step:6d} | D {loss_d.item():.3f} | G {loss_g.item():.3f} "
                  f"| D(real) {d_real.mean().item():+.2f} D(fake) {d_fake.mean().item():+.2f} "
                  f"| D std {d_real.std().item():.2f} | {it_s:.1f} it/s | ETA {eta:.0f} min")
            if step >= 2000 and abs(gap) < 0.05:
                print(f"   WARNING: D cannot separate real/fake (avg gap {gap:+.3f})")

        if step % a.sample_every == 0 or step == a.iters:
            refresh_bn(G_ema, device)
            with torch.no_grad():
                save_image((G_ema(z_vis, y_vis) + 1) / 2, out / f"samples_{step:06d}.png", nrow=8)
            tmp = out / "ckpt.tmp"
            torch.save(dict(G=G.state_dict(), D=D.state_dict(), G_ema=G_ema.state_dict(),
                            opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(), step=step), tmp)
            tmp.replace(ck)

    # ---- final generator + real-vs-fake grid (per class: 4 real | 4 fake) ----
    refresh_bn(G_ema, device)
    torch.save(dict(G_ema=G_ema.state_dict(), n_classes=C, z_dim=Z_DIM, ch=a.ch, classes=CLASSES),
               out / "G_ema.pt")
    rows = []
    with torch.no_grad():
        for c in range(C):
            ridx = starts[c] + torch.randperm(int(counts[c]), device=device)[:4]
            fake = G_ema(torch.randn(4, Z_DIM, device=device), torch.full((4,), c, device=device))
            rows.append(torch.cat([(X[ridx] + 1) / 2, (fake + 1) / 2]))
    save_image(torch.cat(rows), out / "real_left_fake_right_per_class.png", nrow=8)
    json.dump(dict(iters=a.iters, batch=a.batch, lr_g=a.lr_g, lr_d=a.lr_d, r1_gamma=a.r1_gamma,
                   minutes=round((time.time() - t0) / 60, 1)), open(out / "done.json", "w"), indent=1)
    ck.unlink(missing_ok=True)
    print(f"\nDone. Generator: {out / 'G_ema.pt'}")


if __name__ == "__main__":
    main()