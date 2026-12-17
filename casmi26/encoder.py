"""From-scratch spectrum encoder trained with masked peaks, contrastive retrieval, and fingerprint prediction."""

from __future__ import annotations

from contextlib import nullcontext
import math

import torch
from torch import nn
import torch.nn.functional as F

N_ADDUCT = 35


def log_period_fourier(x: torch.Tensor, periods: torch.Tensor) -> torch.Tensor:
    ctx = torch.autocast("cuda", enabled=False) if (x.is_cuda and torch.is_autocast_enabled()) else nullcontext()
    with ctx:
        ph = torch.remainder(x.double()[..., None] / periods, 1.0).float() * (2.0 * math.pi)
        return torch.cat([torch.cos(ph), torch.sin(ph)], dim=-1)


class TransformerBlock(nn.Module):
    def __init__(self, d: int, h: int, ff: int, p: float, act: str = "geglu", kv: int | None = None, local: bool = False):
        super().__init__()
        self.h, self.p, self.kv, self.act, self.local = h, p, kv or h, act, local
        self.hd = d // h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d + 2 * self.kv * self.hd)
        self.o = nn.Linear(d, d)
        self.f1 = nn.Linear(d, 2 * ff if act == "geglu" else ff)
        self.f2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor, kmask: torch.Tensor, lmask: torch.Tensor | None = None) -> torch.Tensor:
        b, L, d = x.shape
        qkv = self.qkv(self.n1(x))
        q = qkv[..., :d].view(b, L, self.h, self.hd).transpose(1, 2)
        k, v = qkv[..., d:].view(b, L, 2, self.kv, self.hd).permute(2, 0, 3, 1, 4)
        mask = lmask if (self.local and lmask is not None) else kmask
        kw = {"enable_gqa": True} if self.kv != self.h else {}
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0, **kw)
        x = x + F.dropout(self.o(a.transpose(1, 2).reshape(b, L, d)), self.p, self.training)
        y = self.f1(self.n2(x))
        if self.act == "geglu":
            half = y.shape[-1] // 2
            y = F.gelu(y[..., :half]) * y[..., half:]
        else:
            y = F.gelu(y)
        return x + F.dropout(self.f2(F.dropout(y, self.p, self.training)), self.p, self.training)


def layer_pattern(n: int, spec: str) -> list[bool]:
    if not spec:
        return [False] * n
    nl, ng = map(int, spec.split(":"))
    pat = [(i % (nl + ng)) < nl for i in range(n)]
    pat[-1] = False
    return pat


class ScratchEncoder(nn.Module):
    """Spectrum encoder (8 layers, width 512, 43.3M params at retrieval config)."""

    def __init__(
        self,
        d: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        ff: int = 2048,
        n_mz: int = 128,
        n_gap: int = 64,
        p: float = 0.1,
        d_model: int | None = None,
        ff_mult: int = 4,
        act: str = "geglu",
        window: int = 0,
        pattern: str = "",
    ):
        super().__init__()
        dm = d_model or d
        self.d, self.h, self.dm, self.window = d, n_heads, dm, window
        ff_dim = ff if (d_model is None and act == "gelu" and ff_mult == 4) else ff_mult * dm
        self.local = layer_pattern(n_layers, pattern if window else "")
        self.register_buffer("p_mz", torch.logspace(math.log10(1e-2), math.log10(2e3), n_mz, dtype=torch.float64))
        self.register_buffer("p_gap", torch.logspace(math.log10(2e-3), math.log10(2e3), n_gap, dtype=torch.float64))
        self.inp = nn.Linear(2 * n_mz + 2 * n_gap + 2, dm)
        self.ttype = nn.Embedding(4, dm)
        self.adduct = nn.Embedding(N_ADDUCT + 1, dm)
        self.pol = nn.Embedding(3, dm)
        self.ce = nn.Linear(1, dm)
        self.ce_missing = nn.Embedding(2, dm)
        self.blocks = nn.ModuleList([TransformerBlock(dm, n_heads, ff_dim, p, act=act, local=loc) for loc in self.local])
        self.norm = nn.LayerNorm(dm)
        self.out = nn.Linear(dm, d) if dm != d else None
        self.pn = nn.LayerNorm(d)
        self.ph = n_heads
        self.pq = nn.Parameter(torch.randn(self.ph, d // self.ph) * 0.02)
        self.pk = nn.Linear(d, d)
        self.pv = nn.Linear(d, d)

    def forward(self, mz: torch.Tensor, it: torch.Tensor, npk: torch.Tensor, prec: torch.Tensor, meta: torch.Tensor):
        b, n_p = mz.shape
        L = n_p + 2
        dev = mz.device
        ar = torch.arange(L, device=dev)
        w = min(L - 2, mz.shape[1])
        tm = torch.zeros(b, L, device=dev)
        ti = torch.zeros(b, L, device=dev)
        tm[:, 1 : w + 1], ti[:, 1 : w + 1] = mz[:, :w], it[:, :w]
        peak = (ar[None] >= 1) & (ar[None] <= npk[:, None])
        real = ar[None] <= npk[:, None]
        pmask = prec < 0
        masked = peak & (tm < 0)
        vis = peak & ~masked
        pm = torch.where(pmask, torch.zeros_like(prec), prec)
        tm[:, 0] = pm
        f_mz = log_period_fourier(tm, self.p_mz) * (vis | ((ar[None] == 0) & ~pmask[:, None]))[..., None]
        f_gap = log_period_fourier(pm[:, None] - tm, self.p_gap) * (vis & ~pmask[:, None])[..., None]
        li = torch.where(peak, torch.log(ti.clamp_min(0) + 1e-8), torch.zeros_like(ti))
        ri = torch.where(peak, ti, torch.zeros_like(ti))
        x = self.inp(torch.cat([f_mz, f_gap, ri[..., None], li[..., None] / 10.0], dim=-1))
        tt = torch.where(ar[None] == 0, torch.where(pmask[:, None], 3, 0), torch.where(masked, 2, 1))
        x = x + self.ttype(tt)
        ad = meta[:, 0].long()
        ad = torch.where(ad < 0, N_ADDUCT, ad)
        pol = torch.where(meta[:, 1] > 0, 1, torch.where(meta[:, 1] < 0, 2, 0)).long()
        cem = torch.isnan(meta[:, 2])
        ce = torch.where(cem, torch.zeros_like(meta[:, 2]), meta[:, 2] / 100.0)
        x[:, 0] = x[:, 0] + self.adduct(ad) + self.pol(pol) + torch.where(cem[:, None], 0.0, self.ce(ce[:, None])) + self.ce_missing(cem.long())
        x = x * real[..., None]
        kmask = real[:, None, None, :]
        lmask = None
        if any(self.local):
            glob = (ar[None] == 0) | masked | ~real
            rank = torch.cumsum(vis.long(), 1)
            near = (rank[:, :, None] - rank[:, None, :]).abs() <= self.window
            lmask = (real[:, None, :] & (glob[:, :, None] | glob[:, None, :] | near))[:, None]
        for blk in self.blocks:
            x = blk(x, kmask, lmask)
        H = self.norm(x)
        if self.out is not None:
            H = self.out(H)
        hd = self.d // self.ph
        k = self.pk(self.pn(H)).view(b, L, self.ph, hd).transpose(1, 2)
        v = self.pv(H).view(b, L, self.ph, hd).transpose(1, 2)
        q = self.pq[None, :, None, :].expand(b, -1, 1, -1).to(k.dtype)
        g = F.scaled_dot_product_attention(q, k, v, attn_mask=kmask).reshape(b, self.d)
        return g, H


class FPHead(nn.Module):
    """Joint retrieval embedding + 2,048-bit Morgan fingerprint prediction head."""

    def __init__(self, d: int = 512, d_out: int = 512, fp_bits: int = 2048):
        super().__init__()
        self.proj = nn.Linear(d, d_out)
        self.fp = nn.Sequential(nn.Linear(d, 2048), nn.GELU(), nn.LayerNorm(2048), nn.Linear(2048, fp_bits))

    def forward(self, g: torch.Tensor):
        return F.normalize(self.proj(g).float(), dim=-1), self.fp(g)


class MassHeadTree(nn.Module):
    """Hierarchical coarse-to-0.05-Da masked-peak reconstruction head for Stage 1 SSL."""

    def __init__(self, d: int = 512, de: int = 64):
        super().__init__()
        self.l1 = nn.Linear(d, 1000)
        self.e1 = nn.Embedding(1000, de)
        self.l2 = nn.Linear(d + de, 5)
        self.e2 = nn.Embedding(5000, de)
        self.l3 = nn.Linear(d + de, 4)
        self.nl = nn.Linear(d, 1000)
