#!/usr/bin/env python3
"""Challenge entry point: load the trained model and write N hot-dog PNGs.

CONTRACT (the challenge runner calls exactly this):
    python generate.py --out /output --n 1024
It must write `--n` RGB PNG images into `--out`, with no network access at run time.

The default checkpoint is checkpoints/b336_ddpm_down_60k/ema.pt, the 336 eps-DDPM
EMA. Sampling uses the saved latent size, 42, for T=1000, decodes with the frozen
SD-2 VAE, and resizes to 112x112. vae.pt and vae_mnist.pt are not in this
repository. A Part 1 checkpoint can still be passed with --ckpt; it draws the
scratch VAE at 28x28 and upsamples to 112.
"""
import argparse
import os

import torch
import torch.nn.functional as F

from ddpm import sample_ddpm
from models import UNet
from vae import load_vae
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ckpt", default="checkpoints/b336_ddpm_down_60k/ema.pt",
                    help="submitted DDPM EMA; a Part 1 state dict also works, but those weights are not in this repository")
    ap.add_argument("--batch", type=int, default=64)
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

        if ck.get("method") != "ddpm":
            raise SystemExit("generate.py samples the submitted DDPM checkpoint")

        def draw(k):
            imgs = sample_ddpm(
                model, vae, k, dev,
                T=int(ck.get("T", 1000)),
                beta_start=float(ck.get("beta_start", 1e-4)),
                beta_end=float(ck.get("beta_end", 0.02)),
                schedule=ck.get("schedule", "linear"),
                pred=ck.get("pred", "eps"),
                size=int(ck.get("latent_size", 14)),
            )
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
