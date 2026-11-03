"""Time-conditioned residual UNet shared by flow matching and DDPM.

The submitted generator predicts ε on a 4×42×42 latent (`base=112`, one stride-2
stage). Earlier flow runs used the same class on 4×14×14. `base` is the width.
"""
import math

import torch
import torch.nn as nn


class SinEmb(nn.Module):
    """Sinusoidal timestep embedding."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, t):
        half = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], -1)


class Block(nn.Module):
    """Two conv layers + GroupNorm/SiLU with a timestep-conditioned bias and a residual."""

    def __init__(self, ci, co, td):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.c2 = nn.Conv2d(co, co, 3, padding=1)
        self.n1 = nn.GroupNorm(8, co)
        self.n2 = nn.GroupNorm(8, co)
        self.tm = nn.Linear(td, co)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x, t):
        h = self.act(self.n1(self.c1(x)))
        h = h + self.tm(t)[..., None, None]
        h = self.act(self.n2(self.c2(h)))
        return h + self.skip(x)


class SelfAttn(nn.Module):
    """One attention layer over the spatial grid. Not used by the submitted checkpoint."""

    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        attn = torch.softmax(torch.bmm(q.transpose(1, 2), k) * (c ** -0.5), dim=-1)
        out = torch.bmm(attn, v.transpose(1, 2)).transpose(1, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class UNet(nn.Module):
    """Predicts a 4-channel residual for latent z and scalar time t.

    The submitted checkpoint uses down=True, so the middle blocks run at half
    resolution (21×21 when the latent is 42×42). attn=True would run at full
    resolution instead. The constructor rejects setting both.
    """

    def __init__(self, ch=4, base=128, td=256, attn=False, down=False):
        super().__init__()
        if attn and down:
            raise ValueError("attn and down are separate experiments")
        self.temb = nn.Sequential(SinEmb(td), nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        self.inp = nn.Conv2d(ch, base, 3, padding=1)
        self.d1 = Block(base, base * 2, td)
        self.pool = nn.Conv2d(base * 2, base * 2, 4, 2, 1) if down else None
        self.d2 = Block(base * 2, base * 2, td)
        self.mid = Block(base * 2, base * 2, td)
        self.up = nn.ConvTranspose2d(base * 2, base * 2, 4, 2, 1) if down else None
        self.attn = SelfAttn(base * 2) if attn else nn.Identity()
        self.u1 = Block(base * 2 + base * 2, base * 2, td)
        self.u2 = Block(base * 2 + base, base, td)
        self.out = nn.Conv2d(base, ch, 1)

    def forward(self, x, t):
        te = self.temb(t)
        x0 = self.inp(x)
        h1 = self.d1(x0, te)
        if self.pool is not None:
            h2 = self.d2(self.pool(h1), te)
            m = self.up(self.mid(h2, te))
            skip = h1
        else:
            h2 = self.d2(h1, te)
            m = self.attn(self.mid(h2, te))
            skip = h2
        u = self.u1(torch.cat([m, skip], 1), te)
        u = self.u2(torch.cat([u, x0], 1), te)
        return self.out(u)
