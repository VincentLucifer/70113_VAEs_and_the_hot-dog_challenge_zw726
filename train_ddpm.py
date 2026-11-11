#!/usr/bin/env python3
"""Latent DDPM trainer.

The target is either the added noise or the v-prediction target. There is no
optimal-transport coupling. --res 112 keeps the 4x14x14 latent; --res 224
encodes a 4x28x28 latent and the sampler resizes the decoded image back to 112.
The submitted run is the 336 eps model with one downsample.
"""
import copy
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from courseutils import get_dataset
from ddpm import make_schedule
from models import UNet
from vae import encode, load_vae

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
    path = time.strftime("logs/ddpm_%Y%m%d_%H%M%S.log")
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


def evaluate_snapshots(snap_dir, dev, n=64):
    """Sample each EMA with the ancestral DDPM sampler and score it."""
    import gc
    from pathlib import Path

    from torchvision.utils import save_image

    from ddpm import sample_ddpm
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
        while written < n:
            k = min(16, n - written)
            imgs = sample_ddpm(
                model, vae, k, dev,
                T=int(ck.get("T", 1000)),
                beta_start=float(ck.get("beta_start", 1e-4)),
                beta_end=float(ck.get("beta_end", 0.02)),
                schedule=ck.get("schedule", "linear"),
                pred=ck.get("pred", "eps"),
                size=int(ck.get("latent_size", 14)),
            ).cpu()
            if imgs.shape[-1] != 112:
                imgs = F.interpolate(imgs, size=(112, 112), mode="bilinear", align_corners=False)
            imgs = imgs.clamp(0, 1)
            for i in range(k):
                save_image(imgs[i], out / f"hotdog_{written + i:05d}.png")
            written += k
        rows.append((p.name, out, ck.get("loss_ema")))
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


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=256,
                    help="images per optimizer update")
    ap.add_argument("--accum", type=int, default=1,
                    help="split --batch into this many microbatches")
    ap.add_argument("--base", type=int, default=128)
    ap.add_argument("--down", action="store_true",
                    help="one stride-2 stage; use --base 112 to stay near 6.26M parameters")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--beta-start", type=float, default=1e-4)
    ap.add_argument("--beta-end", type=float, default=0.02)
    ap.add_argument("--schedule", choices=("linear", "scaled_linear"), default="linear")
    ap.add_argument("--pred", choices=("eps", "v"), default="eps")
    ap.add_argument("--encode-batch", type=int, default=128)
    ap.add_argument("--data-root", default="./_data")
    ap.add_argument("--encode", choices=("mean", "sample"), default="sample")
    ap.add_argument("--res", type=int, default=112, help="image size before the SD-2 VAE")
    ap.add_argument("--latent-cache", default="./_data/sd2_latents_train.pt")
    ap.add_argument("--out", default="checkpoints/b128_ddpm_60k/resume.pt")
    ap.add_argument("--save-every", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open_run_log()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.encode == "mean" and os.path.basename(args.latent_cache) == "sd2_latents_train.pt":
        raise SystemExit("refusing to train a mean() run on the sample() cache sd2_latents_train.pt")
    if args.accum < 1 or args.batch % args.accum != 0:
        raise SystemExit("batch must be divisible by accum, and accum must be >= 1")
    micro = args.batch // args.accum
    log(
        f"ddpm on {dev}: steps={args.steps} batch={args.batch} accum={args.accum} "
        f"micro={micro} base={args.base} down={args.down} "
        f"T={args.T} schedule={args.schedule} pred={args.pred} "
        f"beta={args.beta_start}->{args.beta_end} encode={args.encode} "
        f"res={args.res} out={args.out}"
    )
    if args.res == 112 and "224" in os.path.basename(args.latent_cache):
        raise SystemExit("refusing to read a 224 cache for a 112 run")
    if args.res != 112 and os.path.basename(args.latent_cache) == "sd2_latents_train.pt":
        raise SystemExit("refusing to write a non-112 run onto sd2_latents_train.pt")
    lats = load_latents(args, dev)
    log(f"latents: {tuple(lats.shape)} mean={lats.mean():.4f} std={lats.std():.4f}")
    if tuple(lats.shape[-2:]) != (args.res // 8, args.res // 8):
        raise SystemExit(
            f"cache spatial size {tuple(lats.shape[-2:])} does not match res {args.res}"
        )

    betas, alphas, alpha_bar = make_schedule(
        args.T, args.beta_start, args.beta_end, args.schedule, dev)
    model = UNet(base=args.base, attn=False, down=args.down).to(dev)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    N = lats.shape[0]
    log(f"unet parameters: {sum(p.numel() for p in model.parameters())}")
    loss_ema = None
    model.train()

    def save_both(step, loss_value):
        payload = {
            "method": "ddpm",
            "ema_state_dict": ema_model.state_dict(),
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "loss_ema": loss_value,
            "base": args.base,
            "attn": False,
            "down": bool(args.down),
            "steps": args.steps,
            "batch": args.batch,
            "accum": args.accum,
            "lr": args.lr,
            "ema": args.ema,
            "encode": args.encode,
            "T": args.T,
            "beta_start": args.beta_start,
            "beta_end": args.beta_end,
            "schedule": args.schedule,
            "pred": args.pred,
            "res": args.res,
            "latent_size": int(lats.shape[-1]),
        }
        tmp = args.out + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, args.out)
        log(f"saved {args.out} at step {step}")
        if (step + 1) % 10000 == 0:
            snap_dir = os.path.dirname(args.out) or "."
            slim = {k: payload[k] for k in payload if k not in ("model", "opt")}
            snap = os.path.join(snap_dir, f"ema_{step:05d}.pt")
            torch.save(slim, snap)
            log(f"saved {snap}")

    for step in range(args.steps):
        opt.zero_grad()
        loss_sum = 0.0
        for _ in range(args.accum):
            idx = torch.randint(0, N, (micro,))
            z0 = lats[idx].to(dev)
            t_idx = torch.randint(0, args.T, (micro,), device=dev)
            eps = torch.randn_like(z0)
            ab = alpha_bar[t_idx][:, None, None, None]
            sqrt_ab = ab.sqrt()
            sqrt_one = (1.0 - ab).sqrt()
            zt = sqrt_ab * z0 + sqrt_one * eps
            target = sqrt_ab * eps - sqrt_one * z0 if args.pred == "v" else eps
            t = (t_idx.float() + 0.5) / args.T
            loss = F.mse_loss(model(zt, t), target)
            (loss / args.accum).backward()
            loss_sum += loss.item()
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm, alpha=1 - args.ema)
        loss_item = loss_sum / args.accum
        loss_ema = loss_item if loss_ema is None else 0.99 * loss_ema + 0.01 * loss_item
        if step % 1000 == 0:
            extra = ""
            if dev == "cuda":
                extra = " peak_mb=%.0f" % (torch.cuda.max_memory_allocated() / 1024 ** 2)
            log(f"step {step}/{args.steps} loss_ema={loss_ema:.4f}{extra}")
        if args.save_every and (step + 1) % args.save_every == 0:
            save_both(step, loss_ema)

    save_both(args.steps - 1, loss_ema)
    log(f"saved {args.out} (final loss_ema={loss_ema:.4f})")
    del model, ema_model, opt, lats, betas, alphas, alpha_bar
    if dev == "cuda":
        torch.cuda.empty_cache()
    try:
        evaluate_snapshots(os.path.dirname(args.out) or ".", dev)
    except Exception as exc:
        log(f"selfeval failed: {exc}")


if __name__ == "__main__":
    main()
