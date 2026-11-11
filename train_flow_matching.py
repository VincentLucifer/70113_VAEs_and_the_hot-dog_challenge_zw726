#!/usr/bin/env python3
"""Reference rectified-flow (conditional flow matching) trainer for hot dogs.

Trains a velocity field v_theta(z,t) in the SD-2 VAE latent space and saves a
checkpoint that `generate.py` loads. Runs within the T4 / H200-slice budget.

Rectified flow:
  z_t = (1-t)*z_data + t*z_noise ,   target velocity = z_noise - z_data
  loss = || v_theta(z_t, t) - (z_noise - z_data) ||^2
Snapshot evaluation below integrates the ODE from noise (t=1) to data (t=0).
The scored generate.py no longer loads these checkpoints.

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
from vae import decode, encode, load_vae


def ot_pair(z0, z1):
    """Reorder the noise batch z1 to minimise total transport cost to z0 (minibatch
    optimal transport) -- straightens the flow paths, sharpening samples."""
    from scipy.optimize import linear_sum_assignment
    with torch.no_grad():
        cost = torch.cdist(z0.reshape(z0.size(0), -1), z1.reshape(z1.size(0), -1)).cpu().numpy()
        _, col = linear_sum_assignment(cost)
    return z1[torch.as_tensor(col, device=z1.device)]


_RUN_LOG = None


@torch.no_grad()
def sample(model, vae, n, steps, dev):
    """Rectified-flow sampler for an older 4x14x14 checkpoint. generate.py does not call it."""
    z = torch.randn(n, 4, 14, 14, device=dev)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    for i in range(steps):
        t = ts[i].expand(n)
        dt = ts[i] - ts[i + 1]
        v1 = model(z, t)
        v2 = model(z - v1 * dt, ts[i + 1].expand(n))
        z = z - 0.5 * (v1 + v2) * dt
    return decode(vae, z)


def evaluate_snapshots(snap_dir, dev, n=64, steps=200):
    """After training, sample each EMA snapshot and write the public-classifier score to the log."""
    import gc
    from pathlib import Path

    import torch
    from torchvision.utils import save_image

    from selfeval import score_folder
    from vae import load_vae

    snaps = sorted(Path(snap_dir).glob("ema_*.pt"))
    if not snaps:
        log("selfeval: no ema snapshots")
        return
    vae = load_vae(dev)
    rows = []
    for p in snaps:
        ck = torch.load(p, map_location=dev, weights_only=False)
        model = UNet(
            base=int(ck.get("base", 128)),
            attn=bool(ck.get("attn", False)),
            down=bool(ck.get("down", False)),
        ).to(dev).eval()
        model.load_state_dict({k: v.float() for k, v in ck["ema_state_dict"].items()})
        out = Path("samples") / f"{Path(snap_dir).name}_{p.stem}"
        out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(0)
        written = 0
        with torch.inference_mode():
            while written < n:
                k = min(16, n - written)
                imgs = sample(model, vae, k, steps, dev).cpu().clamp(0, 1)
                for i in range(k):
                    save_image(imgs[i], out / f"hotdog_{written + i:05d}.png")
                written += k
        loss = ck.get("loss_ema")
        rows.append((p.name, out, loss))
        log(f"selfeval sampled {p.name}")
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    del vae
    if dev == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    from courseutils import get_classifier
    clf = get_classifier(dev)
    for name, folder, loss in rows:
        result = score_folder(folder, dev, clf)
        loss_s = f"{float(loss):.4f}" if loss is not None else "?"
        log(
            f"selfeval {name} loss={loss_s} images={result['n']} "
            f"mean_p={result['mean']:.4f} best_p={result['best']:.4f} "
            f"dup={result['dup']:.4f} metric={result['metric']:.4f}"
        )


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
    res = int(getattr(args, "res", 112))
    tf = transforms.Compose([transforms.Resize((res, res)), transforms.ToTensor()])
    ds = get_dataset(args.data_root, transform=tf, split="train")
    workers = 0 if os.name == "nt" else 2
    dl = DataLoader(ds, batch_size=args.encode_batch, shuffle=False, num_workers=workers)
    lats = []
    log(f"encoding dataset to latents at {res}...")
    for batch in dl:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        lats.append(encode(vae, x.to(dev), mode=args.encode).cpu())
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
    ap.add_argument("--attn", action=argparse.BooleanOptionalAction, default=False,
                    help="self-attention on the 14x14 bottleneck; off reproduces the flat 15.2 net")
    ap.add_argument("--down", action=argparse.BooleanOptionalAction, default=False,
                    help="one stride-2 stage around the middle blocks; not combined with --attn")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ot", action=argparse.BooleanOptionalAction, default=True,
                    help="minibatch OT coupling (on in the 5 GB reference)")
    ap.add_argument("--encode-batch", type=int, default=128)
    ap.add_argument("--data-root", default="./_data")
    ap.add_argument("--encode", choices=("mean", "sample"), default="mean",
                    help="posterior mean, or one sample (the 1192b8f / 5db97c7 cache)")
    ap.add_argument("--time", choices=("uniform", "logit-normal"), default="uniform",
                    help="uniform is the scored runs; logit-normal centres t near 0.5")
    ap.add_argument("--latent-cache", default="./_data/sd2_latents_mean_train.pt")
    ap.add_argument("--run", default="",
                    help="folder under checkpoints/, named by the run, e.g. b192_down_attn_60k")
    ap.add_argument("--out", default="",
                    help="checkpoint path; default checkpoints/<run>/checkpoint.pt when --run is set")
    ap.add_argument("--save-every", type=int, default=2000,
                    help="write a usable checkpoint this often, so a disconnect keeps the latest weights")
    ap.add_argument("--resume", default="",
                    help="resume from a checkpoint written by --save-every (model, EMA, optimiser, step)")
    args = ap.parse_args()
    if not args.out:
        args.out = f"checkpoints/{args.run}/checkpoint.pt" if args.run else "checkpoint.pt"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open_run_log()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.encode == "mean" and os.path.basename(args.latent_cache) == "sd2_latents_train.pt":
        raise SystemExit("refusing to train a mean() run on the sample() cache sd2_latents_train.pt")
    log(f"training on {dev}: steps={args.steps} batch={args.batch} base={args.base} attn={args.attn} down={args.down} ot={args.ot} encode={args.encode} time={args.time} out={args.out}")

    lats = load_latents(args, dev)
    log(f"latents: {tuple(lats.shape)} mean={lats.mean():.4f} std={lats.std():.4f}")

    # --- train ---
    model = UNet(base=args.base, attn=args.attn, down=args.down).to(dev)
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
            "encode": args.encode,
            "time": args.time,
            "attn": bool(args.attn),
            "down": bool(args.down),
        }
        tmp = args.out + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, args.out)
        log(f"saved {args.out} at step {step}")
        # Keep an EMA-only snapshot every 10k steps. A wider net can peak before 60k.
        if (step + 1) % 10000 == 0:
            snap_dir = os.path.dirname(args.out) or "."
            slim = {k: payload[k] for k in payload if k not in ("model", "opt")}
            snap = os.path.join(snap_dir, f"ema_{step:05d}.pt")
            torch.save(slim, snap)
            log(f"saved {snap}")

    for step in range(start_step, args.steps):
        idx = torch.randint(0, N, (args.batch,))
        z0 = lats[idx].to(dev)                      # data
        z1 = torch.randn_like(z0)                   # noise
        if args.ot:
            z1 = ot_pair(z0, z1)
        if args.time == "logit-normal":
            t = torch.sigmoid(torch.randn(args.batch, device=dev))  # SD3: logit-normal, m=0, s=1
        else:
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
    del model, ema_model, opt, lats
    if dev == "cuda":
        torch.cuda.empty_cache()
    try:
        evaluate_snapshots(os.path.dirname(args.out) or ".", dev)
    except Exception as exc:
        log(f"selfeval failed: {exc}")


if __name__ == "__main__":
    main()
