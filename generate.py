#!/usr/bin/env python3
"""Challenge entry point: load the trained model and write N hot-dog PNGs.

CONTRACT (the challenge runner calls exactly this):
    python generate.py --out /output --n 1024
It must write `--n` RGB PNG images into `--out`, with no network access at run time.

The default checkpoint is the 336 ε-DDPM EMA. Sampling uses the saved latent
size, 42, for T=1000, decodes with the frozen SD-2 VAE, and resizes to 112×112.
Part 1 vae.pt still draws the scratch VAE at 28×28 and upsamples. An older flow
checkpoint, if one is passed explicitly, integrates its ODE on a 14×14 latent.
"""
import argparse
import os

import torch
import torch.nn.functional as F

from ddpm import sample_ddpm
from models import UNet
from vae import decode, load_vae
from vae_skeleton import VAE


@torch.no_grad()
def sample_part1(model, n, dev):
    """Draw 28x28 images from the prior and upsample to the scored resolution."""
    z = torch.randn(n, model.latent_dim, device=dev)
    x = model.decode(z)
    if model.likelihood == "gaussian":
        x = (x + 1) * 0.5
    x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
    return x.clamp(0, 1)


def load_part1(ck, dev):
    model = VAE(
        in_channels=ck["in_channels"],
        latent_dim=ck["latent_dim"],
        base=ck["base"],
        likelihood=ck["likelihood"],
    ).to(dev).eval()
    model.load_state_dict(ck["model"])
    return model


@torch.no_grad()
def sample(model, vae, n, steps, dev):
    """Rectified-flow sampler for an older 4×14×14 checkpoint. The default EMA does not use it."""
    z = torch.randn(n, 4, 14, 14, device=dev)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    for i in range(steps):                                  # Heun (2nd-order) ODE step
        t = ts[i].expand(n)
        dt = ts[i] - ts[i + 1]
        v1 = model(z, t)
        v2 = model(z - v1 * dt, ts[i + 1].expand(n))
        z = z - 0.5 * (v1 + v2) * dt
    return decode(vae, z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ckpt", default="checkpoints/b336_ddpm_down_60k/ema.pt",
                    help="Part 2 EMA, or vae.pt for the Part 1 hot-dog VAE")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=200, help="ODE steps for a flow checkpoint. The default DDPM EMA ignores this.")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=dev)
    if "ema_state_dict" in ck:
        model = UNet(
            base=ck.get("base", 128),
            attn=bool(ck.get("attn", False)),
            down=bool(ck.get("down", False)),
        ).to(dev).eval()
        # The committed EMA is fp16. Cast back to fp32 before sampling.
        state = {k: v.float() for k, v in ck["ema_state_dict"].items()}
        model.load_state_dict(state)
        vae = load_vae(dev)

        def draw(k):
            if ck.get("method") == "ddpm":
                imgs = sample_ddpm(
                    model, vae, k, dev,
                    T=int(ck.get("T", 1000)),
                    beta_start=float(ck.get("beta_start", 1e-4)),
                    beta_end=float(ck.get("beta_end", 0.02)),
                    schedule=ck.get("schedule", "linear"),
                    pred=ck.get("pred", "eps"),
                    size=int(ck.get("latent_size", 14)),
                )
            else:
                imgs = sample(model, vae, k, args.steps, dev)
            if imgs.shape[-2] != 112 or imgs.shape[-1] != 112:
                imgs = F.interpolate(imgs, size=(112, 112), mode="bilinear", align_corners=False)
            return imgs.clamp(0, 1)
    else:
        model = load_part1(ck, dev)

        def draw(k):
            return sample_part1(model, k, dev)

    from torchvision.utils import save_image
    written = 0
    while written < args.n:
        k = min(args.batch, args.n - written)
        imgs = draw(k).cpu()
        if imgs.size(1) == 1:
            imgs = imgs.repeat(1, 3, 1, 1)
        for i in range(k):
            save_image(imgs[i], os.path.join(args.out, f"hotdog_{written + i:05d}.png"))
        written += k
        print(f"generated {written}/{args.n}", flush=True)


if __name__ == "__main__":
    main()
