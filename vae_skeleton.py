#!/usr/bin/env python3
"""Part 1: a convolutional VAE trained from scratch, under 1M parameters.

The same body is trained twice (see train_vae.py):

* MNIST, 28x28x1, Bernoulli likelihood, sigmoid output, latent 32.
* Hot dogs resized to 28x28x3, Gaussian likelihood, tanh output on [-1, 1], latent 10.

Nothing here is pretrained. Blurry hot-dog samples are the expected result.

    python train_vae.py
    python vae_skeleton.py --epochs 60
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    """Convolutional VAE for 28x28 images.

    The encoder parameterises q(z|x) = N(mu, diag(exp(logvar))), so it has two
    heads rather than a single code. `likelihood` selects the decoder activation:
    sigmoid for a Bernoulli observation model, tanh for a Gaussian one on [-1, 1].
    """

    def __init__(self, in_channels=1, latent_dim=32, base=32, likelihood="bernoulli"):
        super().__init__()
        if likelihood not in ("bernoulli", "gaussian"):
            raise ValueError("likelihood must be 'bernoulli' or 'gaussian'")
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.base = base
        self.likelihood = likelihood

        c1, c2, c3 = base, base * 2, base * 4
        # 28 -> 14 -> 7, then a 3x3 keeps the 7x7 map and adds capacity.
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, c1, 4, 2, 1), nn.BatchNorm2d(c1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c1, c2, 4, 2, 1), nn.BatchNorm2d(c2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c2, c3, 3, 1, 1), nn.BatchNorm2d(c3), nn.LeakyReLU(0.2, inplace=True),
        )
        self.feat_ch = c3
        self.feat_size = 7
        self.flat_dim = c3 * 7 * 7

        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, self.flat_dim)
        out = nn.Sigmoid() if likelihood == "bernoulli" else nn.Tanh()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c3, c2, 3, 1, 1), nn.BatchNorm2d(c2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.BatchNorm2d(c1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c1, in_channels, 4, 2, 1),
            out,
        )

    def encode(self, x):
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterise(self, mu, logvar):
        """Sample z ~ N(mu, exp(logvar)) with a path for the gradient.

        z = mu + sigma * eps, eps ~ N(0, I). sigma = exp(0.5 * logvar).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z):
        h = self.fc_dec(z).view(-1, self.feat_ch, self.feat_size, self.feat_size)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar)
        return self.decode(z), mu, logvar

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())


def vae_loss(recon, x, mu, logvar, beta, likelihood):
    """beta-VAE objective: E[log p(x|z)] - beta * KL(q(z|x) || N(0, I)).

    Bernoulli (MNIST): binary cross-entropy, summed over pixels.
    Gaussian (hot dogs): squared error, summed over pixels.
    Both are averaged over the batch. The KL is the closed form for a diagonal
    Gaussian against N(0, I). Returns (total, reconstruction, kl).
    """
    batch = x.size(0)
    if likelihood == "bernoulli":
        rec = F.binary_cross_entropy(recon.clamp(1e-6, 1 - 1e-6), x, reduction="sum") / batch
    elif likelihood == "gaussian":
        rec = F.mse_loss(recon, x, reduction="sum") / batch
    else:
        raise ValueError(likelihood)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch
    return rec + beta * kl, rec, kl


if __name__ == "__main__":
    import train_vae
    train_vae.main()
