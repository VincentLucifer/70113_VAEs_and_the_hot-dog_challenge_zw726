"""Frozen SD-2 VAE encode/decode helpers.

The submitted generator encodes 336×336 RGB in [0, 1] to a 4×42×42 latent and
decodes that latent back to 336×336. The same frozen VAE accepts any side
length divisible by 8, which is why earlier runs used 112→14 and 224→28.
The generator models the latents. This module only encodes and decodes.
"""
import torch

# NB: the pytorch/pytorch base image ships a conda `safetensors` that can shadow the
# pip one (breaks `safetensors.torch`). If VAE loading fails with a safetensors error,
# run: pip install --force-reinstall --no-cache-dir safetensors==0.4.3
from diffusers import AutoencoderKL

VAE_ID = "Manojb/stable-diffusion-2-base"


def load_vae(device):
    try:
        vae = AutoencoderKL.from_pretrained(VAE_ID, subfolder="vae")
    except Exception as e:  # safetensors env trouble -> fall back to .bin weights
        print(f"VAE safetensors load failed ({e}); retrying with use_safetensors=False")
        vae = AutoencoderKL.from_pretrained(VAE_ID, subfolder="vae", use_safetensors=False)
    vae = vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


@torch.no_grad()
def encode(vae, x01, mode="mean"):
    """x01: [B,3,H,W] in [0, 1], H and W divisible by 8, -> [B,4,H/8,W/8].

    The submitted 336 cache uses mode="sample". mode="mean" is the posterior
    mean. mode="sample" draws once. An older 112 cache, also one sample, was
    the target for commits 1192b8f and 5db97c7.
    """
    dist = vae.encode(x01 * 2 - 1).latent_dist
    z = dist.mean if mode == "mean" else dist.sample()
    return z * vae.config.scaling_factor


@torch.no_grad()
def decode(vae, z):
    """latent [B,4,h,w] -> image [B,3,8h,8w] in [0, 1]. A 42×42 latent decodes to 336×336."""
    x = vae.decode(z / vae.config.scaling_factor, return_dict=False)[0]
    return ((x + 1) * 0.5).clamp(0, 1)
