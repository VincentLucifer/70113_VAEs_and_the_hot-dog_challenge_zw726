"""Latent DDPM schedule and ancestral sampler.

linear + eps is the Ho et al. process used by the 16.9 checkpoint.
scaled_linear + v is the Stable Diffusion 2 recipe: betas are the square of a
linear interpolation between sqrt(beta_start) and sqrt(beta_end), and the
network predicts v = sqrt(alpha_bar) * eps - sqrt(1 - alpha_bar) * x0.
Sampling walks every discrete step from T-1 to 0. The time fed to the UNet is
the bin centre (index + 0.5) / T, in (0, 1).
"""
import torch

from vae import decode


def make_schedule(T=1000, beta_start=1e-4, beta_end=0.02, schedule="linear", device="cpu"):
    if schedule == "scaled_linear":
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T, device=device) ** 2
    elif schedule == "linear":
        betas = torch.linspace(beta_start, beta_end, T, device=device)
    else:
        raise ValueError("schedule must be linear or scaled_linear")
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bar


def time_input(t_idx, T, like):
    """Map a discrete index onto the unit interval used by the UNet."""
    return torch.full((like.shape[0],), (t_idx + 0.5) / T, device=like.device, dtype=like.dtype)


@torch.inference_mode()
def sample_ddpm(model, vae, n, dev, T=1000, beta_start=1e-4, beta_end=0.02,
                schedule="linear", pred="eps", size=14):
    """Draw n latents from N(0, I) and reverse the noising process, then decode.

    size is the latent spatial size. 14, 28 and 42 are the 112, 224 and 336 encodings.
    """
    betas, alphas, alpha_bar = make_schedule(T, beta_start, beta_end, schedule, dev)
    z = torch.randn(n, 4, size, size, device=dev)
    for t_idx in range(T - 1, -1, -1):
        out = model(z, time_input(t_idx, T, z))
        ab = alpha_bar[t_idx]
        if pred == "v":
            eps = ab.sqrt() * out + (1.0 - ab).sqrt() * z
        elif pred == "eps":
            eps = out
        else:
            raise ValueError("pred must be eps or v")
        beta = betas[t_idx]
        mean = (z - beta / (1.0 - ab).sqrt() * eps) / alphas[t_idx].sqrt()
        if t_idx == 0:
            z = mean
        else:
            var = beta * (1.0 - alpha_bar[t_idx - 1]) / (1.0 - ab)
            z = mean + var.sqrt() * torch.randn_like(z)
    return decode(vae, z)
