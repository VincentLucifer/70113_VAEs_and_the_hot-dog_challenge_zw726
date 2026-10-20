#!/usr/bin/env python3
"""Challenge entry point: load the trained model and write N hot-dog PNGs.

CONTRACT (the challenge runner calls exactly this):
    python generate.py --out /output --n 256
It must write `--n` RGB PNG images into `--out`, with no network access at run time.

Part 1 loads vae.pt: samples from the scratch VAE at 28x28 and upsamples to 112x112.
Part 2 loads a flow-matching checkpoint (ema_state_dict) and integrates the ODE from
noise (t=1) to data (t=0), then decodes with the frozen SD-2 VAE.
"""
import argparse
import os

import torch
import torch.nn.functional as F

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
    ap.add_argument("--ckpt", default="checkpoint.pt",
                    help="flow checkpoint (Part 2) or vae.pt (Part 1)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=200, help="ODE integration steps (Part 2 only)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=dev)
    if "ema_state_dict" in ck:
        model = UNet(base=ck.get("base", 128)).to(dev).eval()
        model.load_state_dict(ck["ema_state_dict"])
        vae = load_vae(dev)

        def draw(k):
            return sample(model, vae, k, args.steps, dev)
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
