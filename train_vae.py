#!/usr/bin/env python3
"""Train the Part 1 VAE on MNIST, then the same network on hot dogs.

Spec (section 5): one architecture, under 1M parameters, two observation models.
MNIST uses a Bernoulli likelihood. Hot dogs use a Gaussian likelihood, tanh,
pixels in [-1, 1], and a smaller latent. Figures land in figures/ for
MODEL_CARD_VAE.md. The hot-dog weights are written to vae.pt, which generate.py
upsamples from 28x28 to the required 112x112.

    python train_vae.py
    python train_vae.py --stage mnist --epochs 60
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from vae_skeleton import VAE, vae_loss

PARAM_LIMIT = 1_000_000


def parse_args():
    ap = argparse.ArgumentParser(description="Part 1 beta-VAE, MNIST then hot dogs")
    ap.add_argument("--stage", choices=["both", "mnist", "hotdog"], default="both")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3, help="Adam lr; the MNIST reference uses 2e-3")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--no-anneal", action="store_true", help="keep beta at its maximum from step 0")
    ap.add_argument("--latent-mnist", type=int, default=32)
    ap.add_argument("--latent-hotdog", type=int, default=10)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--data-root", default="./_data")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-hotdog", default="vae.pt")
    ap.add_argument("--out-mnist", default="vae_mnist.pt")
    return ap.parse_args()


def beta_at(epoch, epochs, beta_max, anneal):
    if not anneal:
        return beta_max
    warm = max(1, epochs // 3)
    return beta_max * min(1.0, (epoch + 1) / warm)


def materialise(dataset):
    """Load a dataset into RAM once. Later epochs then do not re-decode JPEGs."""
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    images, labels = [], []
    labelled = None
    for batch in loader:
        if isinstance(batch, (list, tuple)):
            images.append(batch[0])
            if labelled is None:
                labelled = torch.is_tensor(batch[1])
            if labelled:
                labels.append(batch[1])
        else:
            images.append(batch)
            labelled = False
    x = torch.cat(images)
    if labelled:
        return TensorDataset(x, torch.cat(labels))
    return TensorDataset(x)


def make_loader(dataset, batch, shuffle):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, drop_last=shuffle)


def train_stage(model, loader, epochs, lr, beta_max, anneal, dev):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for ep in range(epochs):
        beta = beta_at(ep, epochs, beta_max, anneal)
        model.train()
        tot = rec_sum = kl_sum = 0.0
        n = 0
        for batch in loader:
            x = batch[0].to(dev)
            recon, mu, logvar = model(x)
            loss, rec, kl = vae_loss(recon, x, mu, logvar, beta, model.likelihood)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
            rec_sum += rec.item()
            kl_sum += kl.item()
            n += 1
        row = {
            "epoch": ep + 1,
            "loss": tot / n,
            "reconstruction": rec_sum / n,
            "kl": kl_sum / n,
            "beta": beta,
        }
        history.append(row)
        print(
            "epoch %d/%d loss=%.1f rec=%.1f kl=%.1f beta=%.2f"
            % (ep + 1, epochs, row["loss"], row["reconstruction"], row["kl"], beta),
            flush=True,
        )
    seconds = time.time() - t0
    peak_mb = None
    if dev == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return history, seconds, peak_mb


def to_unit(x, likelihood):
    if likelihood == "gaussian":
        return (x.clamp(-1, 1) + 1) * 0.5
    return x.clamp(0, 1)


def save_curves(history, path, title):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(ep, [h["reconstruction"] for h in history], label="reconstruction")
    ax.plot(ep, [h["kl"] for h in history], label="KL")
    ax.plot(ep, [h["loss"] for h in history], label="total", alpha=0.45)
    ax.set_xlabel("epoch")
    ax.set_ylabel("batch-averaged loss")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_histogram(x, path, title, xlabel):
    sample = x.detach().flatten()
    if sample.numel() > 200_000:
        sample = sample[torch.randperm(sample.numel())[:200_000]]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.hist(sample.numpy(), bins=60, color="#3b6ea5")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def save_recons(model, x, path, dev):
    model.eval()
    x = x[:8].to(dev)
    recon, _, _ = model(x)
    grid = torch.cat([to_unit(x, model.likelihood), to_unit(recon, model.likelihood)], 0).cpu()
    save_image(grid, path, nrow=8)


@torch.no_grad()
def save_prior_samples(model, path, dev, n=64):
    model.eval()
    z = torch.randn(n, model.latent_dim, device=dev)
    imgs = to_unit(model.decode(z), model.likelihood).cpu()
    save_image(imgs, path, nrow=8)


@torch.no_grad()
def save_interpolation(model, x, path, dev, steps=10):
    model.eval()
    x = x[:2].to(dev)
    mu, _ = model.encode(x)
    alpha = torch.linspace(0, 1, steps, device=dev)[:, None]
    z = (1 - alpha) * mu[0:1] + alpha * mu[1:2]
    imgs = to_unit(model.decode(z), model.likelihood).cpu()
    save_image(imgs, path, nrow=steps)


@torch.no_grad()
def save_tsne(model, dataset, path, dev, limit=5000):
    from sklearn.manifold import TSNE

    model.eval()
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    mus, labels = [], []
    for x, y in loader:
        mu, _ = model.encode(x.to(dev))
        mus.append(mu.cpu())
        labels.append(y)
    mu = torch.cat(mus)
    y = torch.cat(labels)
    if mu.size(0) > limit:
        idx = torch.randperm(mu.size(0))[:limit]
        mu, y = mu[idx], y[idx]
    emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=0).fit_transform(mu.numpy())
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for digit in range(10):
        m = y.numpy() == digit
        ax.scatter(emb[m, 0], emb[m, 1], s=6, alpha=0.75, label=str(digit))
    ax.set_title("MNIST test latent means, t-SNE (n=%d)" % mu.size(0))
    ax.legend(markerscale=2, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def checkpoint(model, path):
    torch.save(
        {
            "model": model.state_dict(),
            "in_channels": model.in_channels,
            "latent_dim": model.latent_dim,
            "base": model.base,
            "likelihood": model.likelihood,
            "img_size": 28,
        },
        path,
    )
    print("saved %s" % path, flush=True)


def build(in_channels, latent_dim, base, likelihood, dev):
    model = VAE(in_channels, latent_dim, base, likelihood).to(dev)
    n = model.num_parameters()
    print("parameters: %d (limit %d)" % (n, PARAM_LIMIT), flush=True)
    if n >= PARAM_LIMIT:
        raise SystemExit("VAE has %d parameters, which is not under 1 million" % n)
    return model, n


def load_mnist(root):
    tf = transforms.ToTensor()
    train = datasets.MNIST(root, train=True, download=True, transform=tf)
    test = datasets.MNIST(root, train=False, download=True, transform=tf)
    return materialise(train), materialise(test)


def load_hotdogs(root):
    from courseutils import get_dataset

    tf = transforms.Compose([
        transforms.Resize((28, 28), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train = get_dataset(root, transform=tf, split="train")
    test = get_dataset(root, transform=tf, split="test")
    return materialise(train), materialise(test)


def first_batch(dataset, k):
    return dataset.tensors[0][:k]


def run_mnist(args, dev, fig):
    print("stage A: MNIST, Bernoulli, latent %d" % args.latent_mnist, flush=True)
    train_ds, test_ds = load_mnist(args.data_root)
    print("mnist images: train %d, test %d" % (len(train_ds), len(test_ds)), flush=True)
    save_histogram(
        train_ds.tensors[0],
        os.path.join(fig, "mnist_pixels.png"),
        "MNIST training pixels (model input)",
        "pixel value in [0, 1]",
    )
    model, n = build(1, args.latent_mnist, args.base, "bernoulli", dev)
    loader = make_loader(train_ds, args.batch, shuffle=True)
    history, seconds, peak = train_stage(model, loader, args.epochs, args.lr, args.beta, not args.no_anneal, dev)
    checkpoint(model, args.out_mnist)
    save_curves(history, os.path.join(fig, "mnist_curves.png"), "MNIST beta-VAE loss")
    save_recons(model, first_batch(test_ds, 8), os.path.join(fig, "mnist_recon.png"), dev)
    save_prior_samples(model, os.path.join(fig, "mnist_samples.png"), dev)
    save_interpolation(model, first_batch(test_ds, 2), os.path.join(fig, "mnist_interp.png"), dev)
    print("fitting t-SNE...", flush=True)
    save_tsne(model, test_ds, os.path.join(fig, "mnist_tsne.png"), dev)
    return summarise("mnist", model, n, history, seconds, peak, args)


def run_hotdog(args, dev, fig):
    print("stage B: hot dogs, Gaussian, latent %d" % args.latent_hotdog, flush=True)
    train_ds, test_ds = load_hotdogs(args.data_root)
    print("hot-dog images: train %d, test %d" % (len(train_ds), len(test_ds)), flush=True)
    save_histogram(
        train_ds.tensors[0],
        os.path.join(fig, "hotdog_pixels.png"),
        "Hot-dog training pixels after mapping to [-1, 1]",
        "pixel value",
    )
    model, n = build(3, args.latent_hotdog, args.base, "gaussian", dev)
    loader = make_loader(train_ds, args.batch, shuffle=True)
    history, seconds, peak = train_stage(model, loader, args.epochs, args.lr, args.beta, not args.no_anneal, dev)
    checkpoint(model, args.out_hotdog)
    save_curves(history, os.path.join(fig, "hotdog_curves.png"), "Hot-dog beta-VAE loss")
    save_curves(history, os.path.join(fig, "vae_curves.png"), "Hot-dog beta-VAE loss")
    save_recons(model, first_batch(test_ds, 8), os.path.join(fig, "hotdog_recon.png"), dev)
    save_prior_samples(model, os.path.join(fig, "hotdog_samples.png"), dev)
    save_prior_samples(model, os.path.join(fig, "vae_samples.png"), dev)
    save_interpolation(model, first_batch(test_ds, 2), os.path.join(fig, "hotdog_interp.png"), dev)
    return summarise("hotdog", model, n, history, seconds, peak, args)


def summarise(name, model, n, history, seconds, peak, args):
    last = history[-1]
    return {
        "stage": name,
        "parameters": n,
        "in_channels": model.in_channels,
        "latent_dim": model.latent_dim,
        "base": model.base,
        "likelihood": model.likelihood,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "beta_max": args.beta,
        "anneal": not args.no_anneal,
        "final_loss": last["loss"],
        "final_reconstruction": last["reconstruction"],
        "final_kl": last["kl"],
        "wall_seconds": round(seconds, 1),
        "peak_gpu_mb": None if peak is None else round(peak, 1),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.fig_dir, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print("device: %s (%s)" % (dev, gpu), flush=True)

    report = {"device": dev, "gpu": gpu, "seed": args.seed, "stages": []}
    if os.path.exists("vae_train_log.json"):
        with open("vae_train_log.json", encoding="utf-8") as f:
            report["stages"] = json.load(f).get("stages", [])

    def commit(row):
        report["stages"] = [s for s in report["stages"] if s["stage"] != row["stage"]]
        report["stages"].append(row)
        report["device"] = dev
        report["gpu"] = gpu
        with open("vae_train_log.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if args.stage in ("both", "mnist"):
        commit(run_mnist(args, dev, args.fig_dir))
    if args.stage in ("both", "hotdog"):
        commit(run_hotdog(args, dev, args.fig_dir))
    print("wrote vae_train_log.json", flush=True)
    for stage in report["stages"]:
        print(
            "%s: %d params, %.1f min, final rec=%.1f kl=%.1f"
            % (stage["stage"], stage["parameters"], stage["wall_seconds"] / 60, stage["final_reconstruction"], stage["final_kl"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
