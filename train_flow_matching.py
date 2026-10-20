#!/usr/bin/env python3
"""Reference rectified-flow (conditional flow matching) trainer for hot dogs.

Trains a velocity field v_theta(z,t) in the SD-2 VAE latent space and saves a
checkpoint that `generate.py` loads. Runs within the T4 / H200-slice budget.

Rectified flow:
  z_t = (1-t)*z_data + t*z_noise ,   target velocity = z_noise - z_data
  loss = || v_theta(z_t, t) - (z_noise - z_data) ||^2
Sampling (in generate.py): integrate the ODE from noise (t=1) to data (t=0).

The staff reference that peaks near 5 GB is this command, unchanged:

  python train_flow_matching.py

which is 60k steps, batch 256, base 128, AdamW at 2e-4, EMA 0.999, and
minibatch optimal transport. Latents are encoded once and cached; the frozen
VAE is then dropped so it does not sit in memory during the fit.
"""
import argparse
import copy
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from courseutils import get_dataset
from models import UNet
from vae import decode, encode, load_vae  # noqa: F401 (decode used by generate.py)


def ot_pair(z0, z1):
    """Reorder the noise batch z1 to minimise total transport cost to z0 (minibatch
    optimal transport) -- straightens the flow paths, sharpening samples."""
    from scipy.optimize import linear_sum_assignment
    with torch.no_grad():
        cost = torch.cdist(z0.reshape(z0.size(0), -1), z1.reshape(z1.size(0), -1)).cpu().numpy()
        _, col = linear_sum_assignment(cost)
    return z1[torch.as_tensor(col, device=z1.device)]


_RUN_LOG = None


def log(msg):
    """One timestamped line on stdout and, once opened, in this run's own file."""
    line = time.strftime("%Y-%m-%d %H:%M:%S") + "  " + msg
    print(line, flush=True)
    if _RUN_LOG is not None:
        _RUN_LOG.write(line + "\n")
        _RUN_LOG.flush()


def open_run_log():
    global _RUN_LOG
    os.makedirs("logs", exist_ok=True)
    path = time.strftime("logs/flow_%Y%m%d_%H%M%S.log")
    _RUN_LOG = open(path, "a", buffering=1)
    log(f"run log {path}")
    return path


def load_latents(args, dev):
    """Encode the training images once. The cache lets a later run skip the VAE."""
    if args.latent_cache and os.path.exists(args.latent_cache):
        lats = torch.load(args.latent_cache, map_location="cpu")
        log(f"loaded {args.latent_cache}")
        return lats

    vae = load_vae(dev)
    tf = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
    ds = get_dataset(args.data_root, transform=tf, split="train")
    workers = 0 if os.name == "nt" else 2
    dl = DataLoader(ds, batch_size=args.encode_batch, shuffle=False, num_workers=workers)
    lats = []
    log("encoding dataset to latents...")
    for batch in dl:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        lats.append(encode(vae, x.to(dev)).cpu())
    lats = torch.cat(lats)
    del vae
    if dev == "cuda":
        torch.cuda.empty_cache()
    if args.latent_cache:
        os.makedirs(os.path.dirname(args.latent_cache) or ".", exist_ok=True)
        torch.save(lats, args.latent_cache)
        log(f"saved {args.latent_cache}")
    return lats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--base", type=int, default=128, help="UNet width (capacity)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ot", action=argparse.BooleanOptionalAction, default=True,
                    help="minibatch OT coupling (on in the 5 GB reference)")
    ap.add_argument("--encode-batch", type=int, default=128)
    ap.add_argument("--data-root", default="./_data")
    ap.add_argument("--latent-cache", default="./_data/sd2_latents_train.pt")
    ap.add_argument("--out", default="checkpoint.pt")
    ap.add_argument("--save-every", type=int, default=2000,
                    help="write a usable checkpoint this often, so a disconnect keeps the latest weights")
    ap.add_argument("--resume", default="",
                    help="resume from a checkpoint written by --save-every (model, EMA, optimiser, step)")
    args = ap.parse_args()
    open_run_log()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"training on {dev}: steps={args.steps} batch={args.batch} base={args.base} ot={args.ot}")

    lats = load_latents(args, dev)
    log(f"latents: {tuple(lats.shape)}")

    # --- train ---
    model = UNet(base=args.base).to(dev)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    N = lats.shape[0]
    n_params = sum(p.numel() for p in model.parameters())
    log(f"unet parameters: {n_params}")
    start_step = 0
    loss_ema = None
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"]) + 1
        loss_ema = ck.get("loss_ema")
        log(f"resumed from {args.resume} at step {start_step}")
    model.train()

    def save_both(step, loss_value):
        payload = {
            "ema_state_dict": ema_model.state_dict(),
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "loss_ema": loss_value,
            "base": args.base,
            "steps": args.steps,
            "batch": args.batch,
            "lr": args.lr,
            "ema": args.ema,
            "ot": bool(args.ot),
        }
        tmp = args.out + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, args.out)
        log(f"saved {args.out} at step {step}")

    for step in range(start_step, args.steps):
        idx = torch.randint(0, N, (args.batch,))
        z0 = lats[idx].to(dev)                      # data
        z1 = torch.randn_like(z0)                   # noise
        if args.ot:
            z1 = ot_pair(z0, z1)
        t = torch.rand(args.batch, device=dev)
        zt = (1 - t[:, None, None, None]) * z0 + t[:, None, None, None] * z1
        loss = F.mse_loss(model(zt, t), z1 - z0)    # target velocity = z1 - z0
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm, alpha=1 - args.ema)
            for be, bm in zip(ema_model.buffers(), model.buffers()):
                be.copy_(bm)
        loss_ema = loss.item() if loss_ema is None else 0.99 * loss_ema + 0.01 * loss.item()
        if step % 1000 == 0:
            extra = ""
            if dev == "cuda":
                extra = " peak_mb=%.0f" % (torch.cuda.max_memory_allocated() / 1024 ** 2)
            log(f"step {step}/{args.steps} loss_ema={loss_ema:.4f}{extra}")
        if args.save_every and (step + 1) % args.save_every == 0:
            save_both(step, loss_ema)

    save_both(args.steps - 1, loss_ema)
    log(f"saved {args.out} (final loss_ema={loss_ema:.4f})")


if __name__ == "__main__":
    main()
