"""Formula enumeration, sub-formula peak annotation, and FormulaMS encoder."""

from __future__ import annotations

from contextlib import nullcontext
import math
import re

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

EL = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"]
MASS = np.array(
    [
        12.0,
        1.00782503207,
        14.0030740048,
        15.99491461956,
        31.97207100,
        30.97376163,
        18.99840322,
        34.96885268,
        78.9183371,
        126.904473,
    ]
)
HILL = [0, 1, 8, 7, 6, 9, 2, 3, 5, 4]
HET_MAX = dict(N=12, O=35, S=5, P=3, F=12, Cl=5, Br=4, I=3)
RATIO_MAX = np.array([0, 4.0, 4.0, 3.0, 3.0, 2.0, 6.0, 2.0, 2.0, 2.0])
DH = MASS[1] - 1.0

H_MASS = MASS[1]
PROTON = 1.00727646688
EMASS = 0.00054857990946
HEAVY_I = [0] + list(range(2, len(EL)))
HM = MASS[HEAVY_I]
VAL = np.array([2, 1, 0, 0, 1, -1, -1, -1, -1], np.float64)

AC = 64   # element count classes in per-peak head
NB = 256  # fragment bit width
SUB_F = 24

NL_FORMULAS = """H2 CH2 CH3 CH4 NH2 NH3 OH H2O HF HCN CO N2 C2H4 CH2O CH3O CH5N NO CH4O H2S HCl C3H4 C2H2O C2H3N C3H6 C2H4O CO2 CH2O2 HNCO
C2H5NO C3H4O C4H8 C3H6O C2H4O2 NO2 C3H9N C5H8 C4H4O C3H2O3 C2H2O3 SO2 C6H6 H3O4P HO3P SO3 C7H7 C7H8 C4H8O2 C3H5NO2 C7H4O C6H6O C5H8O
C8H8 C6H10O3 C4H6O4 C7H6O2 C5H8O4 C6H8O4 C6H10O4 C7H4O4 C9H6O2 C5H10O5 C6H10O5 C9H6O3 C6H8O6 C6H12O6 C10H8O3 C8H13NO5 C11H18O9
C12H20O9 C12H20O10 C9H12O8 C15H8O6 C6H10O7S HBr HI C2H6O C4H6O2 C3H7NO2 C6H5NO2 C10H16 C15H24""".split()


def _grid(sizes):
    return np.stack(np.meshgrid(*[np.arange(s + 1) for s in sizes], indexing="ij"), -1).reshape(-1, len(sizes))


def _nops_ok(g):
    n, o, s, p = (g[:, i] for i in range(4))
    ok = np.ones(len(g), bool)
    for cond, lim in (
        ((n > 1) & (o > 1) & (p > 1) & (s > 1), (n < 10) & (o < 20) & (p < 4) & (s < 3)),
        ((n > 1) & (o > 1) & (p > 1), (n < 11) & (o < 22) & (p < 6)),
        ((o > 1) & (p > 1) & (s > 1), (o < 14) & (p < 3) & (s < 3)),
        ((p > 1) & (s > 1) & (n > 1), (p < 3) & (s < 3) & (n < 4)),
        ((n > 6) & (o > 6) & (s > 6), (n < 19) & (o < 14) & (s < 8)),
    ):
        ok &= ~cond | lim
    return ok


class FormulaEnum:
    """Enumerate chemically valid neutral formulas near a target mass."""

    def __init__(self, cmax: int = 150, max_hal_types: int = 2, het_max: dict[str, int] = HET_MAX):
        nops = _grid([het_max[e] for e in "NOSP"])
        nops = nops[_nops_ok(nops)]
        hal = _grid([het_max[e] for e in ("F", "Cl", "Br", "I")])
        hal = hal[(hal > 0).sum(1) <= max_hal_types]
        g = np.concatenate([np.repeat(nops, len(hal), 0), np.tile(hal, (len(nops), 1))], 1).astype(np.int16)
        m = g @ MASS[2:]
        o = np.argsort(m)
        self.g, self.m, self.cmax = g[o], m[o], cmax

    def to(self, dev):
        self.tg, self.tm, self.dev = torch.from_numpy(self.g).to(dev), torch.from_numpy(self.m).to(dev), dev
        self.tM = torch.tensor(MASS, dtype=torch.float64, device=dev)
        self.tR = torch.tensor(RATIO_MAX, dtype=torch.float64, device=dev)
        return self

    def __call__(self, mass: float, ppm: float = 10.0):
        if not hasattr(self, "tg"):
            self.to("cpu")
        tol = mass * ppm * 1e-6
        k = int(np.searchsorted(self.m, mass + tol - 12.0, "right"))
        g, r = self.tg[:k], mass - self.tm[:k]
        nom = r.floor()[:, None, None] + torch.arange(-2, 2, device=self.dev)[None, :, None]
        h = ((r[:, None, None] - nom) / DH).round() + torch.arange(-1, 2, device=self.dev)[None, None, :]
        c = (nom - h) / 12
        ok = (h >= 0) & (c >= 1) & (c <= self.cmax) & ((c - c.round()).abs() < 1e-6)
        i, a, b = ok.nonzero(as_tuple=True)
        f = torch.cat([c[i, a, b].round()[:, None], h[i, a, b][:, None], g[i].double()], 1)
        fm = f @ self.tM
        c, h = f[:, 0], f[:, 1]
        dbe2 = 2 * c + 2 + f[:, 2] + f[:, 5] - h - f[:, 6:].sum(1)
        ok = (
            ((fm - mass).abs() <= tol)
            & (dbe2 >= 0)
            & (dbe2 % 2 == 0)
            & (h >= 0.1 * c)
            & (f[:, 1:] <= self.tR[1:] * c[:, None]).all(1)
        )
        f, fm = f[ok], fm[ok]
        o = (fm - mass).abs().argsort()
        return f[o].long().cpu().numpy(), fm[o].cpu().numpy()


def to_str(f) -> str:
    return "".join(EL[i] + (str(f[i]) if f[i] > 1 else "") for i in HILL if f[i] > 0)


def parse(s: str) -> np.ndarray | None:
    out = np.zeros(len(EL), np.int64)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", s):
        if el not in EL:
            return None
        out[EL.index(el)] += int(n) if n else 1
    return None if re.search(r"[+-]", s) else out


def heavy_subs(f):
    g = np.stack(np.meshgrid(*[np.arange(n + 1) for n in f[HEAVY_I]], indexing="ij"), -1).reshape(-1, len(HEAVY_I))
    return g, g @ HM


def nl_table() -> np.ndarray:
    m = [float(parse(s) @ MASS) for s in NL_FORMULAS]
    return np.unique(np.round(np.array(m), 6))


def annotate_full(f, mz, pol: int, subs=None, ppm: float = 10.0, min_da: float = 0.002):
    """Assign closest sub-formulas <= parent formula f to each peak."""
    g, gm = subs if subs is not None else heavy_subs(f)
    P = len(mz)
    out = np.zeros((P, len(EL)), np.int16)
    flag = np.zeros(P, np.uint8)
    err_o = np.zeros(P, np.float32)
    nc = np.zeros(P, np.int32)
    if not P:
        return out, flag, err_o, nc
    tol = np.maximum(mz * ppm * 1e-6, min_da)
    best = np.full(P, np.inf)
    nz = g.sum(1) > 0
    dbe = (g @ VAL)[None] + 2
    for r_i, neu in enumerate(((mz - PROTON) if pol > 0 else (mz + PROTON), (mz + EMASS) if pol > 0 else (mz - EMASS))):
        r = neu[:, None] - gm[None]
        h = np.round(r / H_MASS)
        d = r - h * H_MASS
        e = np.abs(d)
        m = (e <= tol[:, None]) & (h >= 0) & (h <= f[1] + 1) & (dbe - h >= -2) & nz[None]
        nc += m.sum(1)
        e = np.where(m, e, np.inf)
        j = e.argmin(1)
        ej = e[np.arange(P), j]
        upd = ej < best - 1e-9
        if upd.any():
            best[upd] = ej[upd]
            out[upd] = 0
            out[np.ix_(upd, HEAVY_I)] = g[j[upd]]
            out[upd, 1] = h[np.arange(P), j][upd]
            flag[upd] = 1 | (2 * r_i)
            err_o[upd] = d[np.arange(P), j][upd] / mz[upd] * 1e6
    return out, flag, err_o, nc


def _no_autocast(x: torch.Tensor):
    if x.is_cuda and torch.is_autocast_enabled():
        return torch.autocast("cuda", enabled=False)
    return nullcontext()


def fourier(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    with _no_autocast(x):
        a = x.float()[..., None] * w
        return torch.cat([torch.cos(a), torch.sin(a)], -1)


def ac(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.get_autocast_dtype("cuda")) if (x.is_cuda and torch.is_autocast_enabled()) else x


class FormulaBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, drop: float):
        super().__init__()
        self.h, self.p = heads, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=self.p if self.training else 0.0)
        x = x + F.dropout(self.o(a.transpose(1, 2).reshape(b, n, d)), self.p, self.training)
        return x + F.dropout(self.ff(self.n2(x)), self.p, self.training)


class SubBlock(nn.Module):
    """Per-peak sub-formula embedding with a learned unassigned fallback."""

    def __init__(self, d: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(SUB_F, 256), nn.GELU(), nn.Linear(256, d))
        self.unassigned = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, sub, fcnt, flag, err, nc):
        sub, fcnt = sub.float(), fcnt.float()
        loss = (fcnt - sub).clamp(min=0)
        frac = sub.sum(-1, keepdim=True) / fcnt.sum(-1, keepdim=True).clamp(min=1)
        x = torch.cat(
            [
                torch.log1p(sub),
                torch.log1p(loss),
                (err.float() / 50)[..., None],
                torch.log1p(nc.float())[..., None],
                ((flag >> 1) & 1).float()[..., None],
                frac,
            ],
            -1,
        )
        m = (flag & 1).bool()[..., None]
        return torch.where(m, self.mlp(x), self.unassigned.to(x.dtype))


def make_heads(d: int):
    return (
        nn.Sequential(nn.Linear(d, 2048), nn.GELU(), nn.Dropout(0.2), nn.LayerNorm(2048), nn.Linear(2048, 2048)),
        nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1 + len(EL) * AC + NB)),
    )


class SpecCond(nn.Module):
    def __init__(self, d: int, n_adduct: int):
        super().__init__()
        self.adduct, self.pol = nn.Embedding(n_adduct, d), nn.Embedding(3, d)
        self.ce = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, d))
        nn.init.normal_(self.adduct.weight, std=0.02)
        nn.init.normal_(self.pol.weight, std=0.02)

    def forward(self, t: dict) -> torch.Tensor:
        return self.adduct(t["adduct"]) + self.pol(t["pol"] + 1) + self.ce(t["ce"])


class FormulaMS(nn.Module):
    """Formula-aware MS/MS peak-set transformer (38.4M params at default dims)."""

    def __init__(
        self,
        freq: torch.Tensor | None = None,
        n_adduct: int = 36,
        d: int = 512,
        layers: int = 8,
        heads: int = 8,
        ffn: int = 2048,
        drop: float = 0.1,
        j_mz: int = 16,
        k_mz: int = 32,
        j_f: int = 16,
        n_slot: int = 4,
    ):
        super().__init__()
        if freq is None:
            freq = torch.tensor(
                [1 / (1e-4 * i) for i in range(2, 10000, 2)] + [1 / i for i in range(2, 1000)],
                dtype=torch.float32,
            )[:5997]
        self.d, self.heads = d, heads
        self.register_buffer("freq", freq.float().view(1, -1))
        self.register_buffer("w_nl", 2 * math.pi / torch.logspace(-2, 3, 256))
        self.register_buffer("w_md", 2 * math.pi / torch.tensor([2.0, 1.0, 0.5, 0.25, 0.125, 0.0625]))
        self.register_buffer("w_pair", 2 * math.pi / torch.logspace(math.log10(0.02), 3, k_mz))
        self.register_buffer("nl", torch.from_numpy(nl_table()).double())
        self.f_mz = nn.Sequential(nn.Linear(2 * self.freq.shape[1], 512), nn.ReLU(), nn.Linear(512, d))
        self.f_nl = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, d))
        self.f_md = nn.Sequential(nn.Linear(12 + 2, 128), nn.GELU(), nn.Linear(128, d))
        self.f_int = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, d))
        self.rank = nn.Embedding(64, d)
        self.slot = nn.Embedding(n_slot, d)
        self.typ = nn.Embedding(3, d)
        self.cond = SpecCond(d, n_adduct)
        self.sub = SubBlock(d)
        self.form = nn.Sequential(nn.Linear(10, 256), nn.GELU(), nn.Linear(256, d))
        self.form_unk = nn.Parameter(torch.randn(d) * 0.02)
        for e in (self.rank, self.slot, self.typ):
            nn.init.normal_(e.weight, std=0.02)

        self.u_mz = nn.Parameter(torch.randn(j_mz, k_mz) / math.sqrt(k_mz))
        self.b_mz = nn.Parameter(torch.zeros(j_mz))
        self.v_mz = nn.Linear(j_mz, heads)
        self.nl_emb = nn.Embedding(2 * len(self.nl), heads)
        nn.init.zeros_(self.nl_emb.weight)
        self.u_f = nn.Linear(10, j_f, bias=False)
        self.b_f = nn.Parameter(torch.zeros(j_f))
        self.v_f = nn.Linear(j_f, heads)
        for v in (self.v_mz, self.v_f):
            nn.init.zeros_(v.weight)
            nn.init.zeros_(v.bias)
        self.blocks = nn.ModuleList(FormulaBlock(d, heads, ffn, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.fp, self.peak = make_heads(d)

    def peak_feats(self, mz, prec, it, chunk=32768):
        out = []
        for c, p, i in zip(mz.split(chunk), prec.split(chunk), it.split(chunk)):
            x = self.f_mz(ac(fourier(c, self.freq[0])))
            x = x + self.f_nl(fourier(p - c, self.w_nl))
            md = c - torch.round(c)
            x = x + self.f_md(torch.cat([fourier(md, self.w_md), (md * 10)[:, None], (c / 1000)[:, None]], -1))
            x = x + self.f_int(torch.stack([torch.log(i.float().clamp(min=1e-4)) / 5, i.float()], -1))
            out.append(x)
        return torch.cat(out)

    def bias(self, mz, has_mz, fsub, has_f, pad):
        B, n = mz.shape
        with _no_autocast(mz):
            X = fourier(mz, self.w_pair)
            U = torch.cat([self.u_mz, self.u_mz], 1)
            Y = (X[:, :, None, :] * U[None, None]).reshape(B, n * U.shape[0], -1)
            pre = torch.bmm(Y, X.transpose(1, 2)).view(B, n, U.shape[0], n).transpose(2, 3)
        pm = has_mz[:, :, None] & has_mz[:, None, :]
        bias = self.v_mz(F.gelu(ac(pre + self.b_mz))).float()
        with _no_autocast(mz):
            dm = mz.double()[:, None, :] - mz.double()[:, :, None]
            ad = dm.abs()
            k = torch.searchsorted(self.nl, ad.contiguous()).clamp(1, len(self.nl) - 1)
            lo, hi = self.nl[k - 1], self.nl[k]
            kk = torch.where((ad - lo).abs() < (hi - ad).abs(), k - 1, k)
            tol = torch.maximum(torch.maximum(mz[:, None, :], mz[:, :, None]).double() * 5e-6, torch.full_like(ad, 1e-3))
            hit = ((ad - self.nl[kk]).abs() <= tol) & pm
            idx = kk + (dm < 0).long() * len(self.nl)
        nlb = torch.zeros_like(bias)
        nlb[hit] = self.nl_emb.weight[idx[hit]].float()
        bias = bias + nlb
        G = self.u_f(fsub.float())
        fm = has_f[:, :, None] & has_f[:, None, :]
        bf = self.v_f(F.gelu(G[:, :, None] - G[:, None, :] + self.b_f)).float()
        bias = bias + bf * fm[..., None]
        bias = (bias * pm[..., None]).permute(0, 3, 1, 2).clamp(-10, 10)
        return bias.masked_fill(pad[:, None, None, :], -1e4)

    def forward(self, t: dict):
        typ, pad, mz = t["typ"], t["pad"], t["mz"]
        dt = torch.bfloat16 if (mz.is_cuda and torch.is_autocast_enabled()) else torch.float32
        x = self.typ(typ.clamp(max=2)).to(dt)
        pk = t["peak_mask"]
        if pk.any():
            x[pk] = (
                x[pk]
                + self.peak_feats(mz[pk], t["sprec"][pk], t["it"][pk]).to(dt)
                + self.rank(t["rank"][pk]).to(dt)
                + self.slot(t["slot"][pk]).to(dt)
                + self.sub(t["sub"][pk], t["fgiven"][pk], t["flag"][pk], t["err"][pk], t["nc"][pk]).to(dt)
            )
        x = x + (self.cond(t) * (typ >= 1)[..., None]).to(dt)
        pr = typ == 1
        hf = t["has_formula"]
        fe = torch.where(hf[:, None], self.form(torch.log1p(t["fgiven"][:, 0].float())), self.form_unk.to(torch.float32))
        if pr.any():
            x[pr] = x[pr] + (fe + self.f_mz(ac(fourier(mz[pr], self.freq[0]))).float()).to(dt)
        has_f = (pk & ((t["flag"] & 1) > 0)) | (pr & hf[:, None])
        fsub = torch.where(pr[..., None], t["fgiven"], t["sub"])
        bias = self.bias(mz, typ >= 1, fsub, has_f, pad)
        for blk in self.blocks:
            x = blk(x, bias)
        x = self.norm(x)
        return self.fp(x[:, 0]), self.peak(x[pk])
