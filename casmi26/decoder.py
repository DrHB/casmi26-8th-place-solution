"""Spec2Mol: single-stage peak-conditioned SMILES decoder (142.2M params at full dims)."""

from __future__ import annotations

from contextlib import nullcontext
import math
import re

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SPECIAL = ["<PAD>", "<BOS>", "<EOS>", "<SEP_FORM>", "<SEP_ANC>", "<MODE_DN>", "<MODE_EDIT>", "<UNK>"]
FORM_ELEMS = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se"]
HEAVY_ELEMS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se"]
HEAVY_IDX = {e: i for i, e in enumerate(HEAVY_ELEMS)}
N_HEAVY = len(HEAVY_ELEMS)
FORM_TOKS = [f"F_{e}" for e in FORM_ELEMS] + [f"D_{d}" for d in "0123456789"]

SMI_MULTI = [
    "[nH]", "[nH+]", "[NH+]", "[NH2+]", "[NH3+]", "[NH-]",
    "[N+]", "[N-]", "[O-]", "[OH+]", "[OH2+]",
    "[S+]", "[S-]", "[SH+]", "[P+]", "[P-]", "[PH]",
    "[C-]", "[C+]", "[CH]", "[CH2]", "[CH3]", "[CH-]", "[CH2-]", "[c-]", "[cH-]",
    "[B-]", "[BH-]", "[BH2-]", "[BH3-]",
    "[n+]", "[o+]", "[s+]", "[p+]",
    "[Si]", "[SiH]", "[SiH2]", "[SiH3]", "[Se]", "[se]", "[SeH]",
    "[Cl-]", "[Br-]", "[I-]", "[I+]", "[F-]",
    "Cl", "Br",
    "%10", "%11", "%12", "%13", "%14", "%15", "%16", "%17", "%18", "%19",
]
SMI_SINGLE = list("CcNnOoSsPpFIBH()=#-+123456789[]")
VOCAB = SPECIAL + FORM_TOKS + SMI_MULTI + SMI_SINGLE
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
ID2TOK = {i: t for i, t in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

PAD_ID = TOK2ID["<PAD>"]
BOS_ID = TOK2ID["<BOS>"]
EOS_ID = TOK2ID["<EOS>"]
SEP_FORM_ID = TOK2ID["<SEP_FORM>"]
SEP_ANC_ID = TOK2ID["<SEP_ANC>"]
MODE_DN_ID = TOK2ID["<MODE_DN>"]
MODE_EDIT_ID = TOK2ID["<MODE_EDIT>"]

_SMI_RE = re.compile(r"\[[^\]]+\]|Cl|Br|%\d\d|.")
_FORM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
MAX_SEQ_LEN = 384


def encode_formula(formula: str) -> list[int] | None:
    ids: list[int] = []
    for el, cnt in _FORM_RE.findall(str(formula)):
        tk = f"F_{el}"
        if tk not in TOK2ID:
            return None
        ids.append(TOK2ID[tk])
        if cnt:
            for ch in cnt:
                ids.append(TOK2ID[f"D_{ch}"])
    return ids


def encode_smiles(smi: str) -> list[int] | None:
    ids: list[int] = []
    for m in _SMI_RE.finditer(str(smi)):
        tok = m.group(0)
        tid = TOK2ID.get(tok)
        if tid is None:
            if tok.startswith("[") and tok.endswith("]"):
                for ch in tok:
                    c_id = TOK2ID.get(ch)
                    if c_id is None:
                        return None
                    ids.append(c_id)
            else:
                return None
        else:
            ids.append(tid)
    return ids


def decode_smiles(ids) -> str:
    parts: list[str] = []
    for tid in ids:
        t = int(tid)
        if t == EOS_ID:
            break
        if t < len(SPECIAL) + len(FORM_TOKS):
            continue
        parts.append(ID2TOK[t])
    return "".join(parts)


def _precompute_rope(dim: int, max_len: int = 512, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None, :, :].to(x.dtype), sin[None, None, :, :].to(x.dtype)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int, drop: float = 0.05):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d, bias=False)
        self.drop = drop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.dropout(F.silu(a) * b, self.drop, self.training))


class DreamsEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 1024,
        n_layers: int = 7,
        n_heads: int = 8,
        d_peak: int = 44,
        d_fourier: int = 980,
        n_freq: int = 5997,
        max_mz: float = 1000.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d, self.h, self.max_mz, self.p = d_model, n_heads, max_mz, dropout
        self.register_buffer("freq", torch.zeros(1, n_freq))
        dims = [2 * n_freq, 512, 512, 512, 512, d_fourier]
        self.ff_fourier = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.ff_peak = nn.Linear(2, d_peak)
        self.qkvo = nn.ParameterList(
            nn.Parameter(torch.randn(4 * d_model, d_model) * (2 / (5 * d_model)) ** 0.5) for _ in range(n_layers)
        )
        self.ff_in = nn.ModuleList(nn.Linear(d_model, 4 * d_model, bias=False) for _ in range(n_layers))
        self.ff_out = nn.ModuleList(nn.Linear(4 * d_model, d_model, bias=False) for _ in range(n_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(2 * n_layers + 1))

    def fourier_tokens(self, mz: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        out = []
        for c in mz.split(chunk):
            ctx = torch.autocast("cuda", enabled=False) if (c.is_cuda and torch.is_autocast_enabled()) else nullcontext()
            with ctx:
                x = 2 * math.pi * c.float()[:, None] * self.freq[0]
                x = torch.cat([torch.cos(x), torch.sin(x)], -1)
            x = x.to(torch.get_autocast_dtype("cuda")) if (c.is_cuda and torch.is_autocast_enabled()) else x
            for lin in self.ff_fourier:
                x = F.relu(lin(x))
            out.append(x)
        return torch.cat(out)

    def forward(self, mz, it, cond, pad, tokens: bool = False):
        peak = F.relu(self.ff_peak(torch.stack([mz / self.max_mz, it.float()], -1)))
        valid = ~pad
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.ff_fourier[0].weight.requires_grad):
            tok = self.fourier_tokens(torch.cat([mz[valid], mz.new_zeros(1)]))
        four = tok[-1].expand(*mz.shape, -1).clone()
        four[valid] = tok[:-1]
        x = torch.cat([peak, four.to(peak.dtype)], -1)
        x = x + F.pad(cond[:, None], (0, 0, 0, x.shape[1] - 1)).to(x.dtype)
        s = four.float().sum(-1)
        bias = (-(s - s.mean(1, keepdim=True)))[:, None, None].expand(-1, 1, s.shape[1], -1).masked_fill(pad[:, None, :, None], 0.0)
        qmask = pad[:, None, :, None]
        x = F.dropout(x, self.p, self.training)
        b, n, _ = x.shape
        for i, w in enumerate(self.qkvo):
            r = x
            q, k, v = F.linear(self.norms[2 * i](x), w[: 3 * self.d]).view(b, n, 3, self.h, -1).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q.masked_fill(qmask, 0), k, v, attn_mask=bias.to(q.dtype), dropout_p=self.p if self.training else 0.0)
            x = r + F.dropout(F.linear(a.transpose(1, 2).reshape(b, n, -1), w[3 * self.d :]), self.p, self.training)
            x = x + F.dropout(self.ff_out[i](F.dropout(F.relu(self.ff_in[i](self.norms[2 * i + 1](x))), self.p, self.training)), self.p, self.training)
        return self.norms[-1](x) if tokens else self.norms[-1](x[:, 0])


class Cond(nn.Module):
    def __init__(self, d: int, n_adduct: int, n_instr: int):
        super().__init__()
        self.adduct = nn.Embedding(n_adduct, d)
        self.pol = nn.Embedding(3, d)
        self.instr = nn.Embedding(n_instr, d)
        self.ce = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, d))
        for m in (self.adduct, self.pol, self.instr):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, adduct, pol, instr, ce):
        ce_n = torch.stack([ce[:, 0] / 100.0, ce[:, 1] / 100.0, ce[:, 2] / 3.0], -1)
        return self.adduct(adduct) + self.pol(pol + 1) + self.instr(instr) + self.ce(ce_n)


class PerceiverBlock(nn.Module):
    def __init__(self, d: int = 512, h: int = 8, d_ff: int = 1536, drop: float = 0.05):
        super().__init__()
        self.h, self.hd, self.drop = h, d // h, drop
        self.n_q, self.n_kv = RMSNorm(d), RMSNorm(d)
        self.wq, self.wkv, self.wo = nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d, bias=False)
        self.n_sa, self.wsa, self.wo_sa = RMSNorm(d), nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.n_ff, self.ff = RMSNorm(d), SwiGLU(d, d_ff, drop)

    def forward(self, lat, kv, kv_valid):
        B, L, D = lat.shape
        N = kv.shape[1]
        q = self.wq(self.n_q(lat)).view(B, L, self.h, self.hd).transpose(1, 2)
        k, v = self.wkv(self.n_kv(kv)).view(B, N, 2, self.h, self.hd).unbind(2)
        out = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), attn_mask=kv_valid[:, None, None, :], dropout_p=self.drop if self.training else 0.0)
        lat = lat + F.dropout(self.wo(out.transpose(1, 2).reshape(B, L, D)), self.drop, self.training)
        qs, ks, vs = self.wsa(self.n_sa(lat)).view(B, L, 3, self.h, self.hd).unbind(2)
        outs = F.scaled_dot_product_attention(qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2), dropout_p=self.drop if self.training else 0.0)
        lat = lat + F.dropout(self.wo_sa(outs.transpose(1, 2).reshape(B, L, D)), self.drop, self.training)
        return lat + self.ff(self.n_ff(lat))


class DecoderBlock(nn.Module):
    def __init__(self, d: int = 512, h: int = 8, d_ff: int = 1536, drop: float = 0.05):
        super().__init__()
        self.h, self.hd, self.drop = h, d // h, drop
        self.n1, self.wqkv, self.wo1 = RMSNorm(d), nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.n2, self.wq_x, self.wkv_x, self.wo2 = RMSNorm(d), nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d, bias=False)
        self.n3, self.ff = RMSNorm(d), SwiGLU(d, d_ff, drop)

    def forward(self, x, mem, cos, sin, kv_cache=None, mem_kv=None, return_cache: bool = False):
        B, T, D = x.shape
        q, k, v = self.wqkv(self.n1(x)).view(B, T, 3, self.h, self.hd).unbind(2)
        q, k, v = _apply_rope(q.transpose(1, 2), cos, sin), _apply_rope(k.transpose(1, 2), cos, sin), v.transpose(1, 2)
        if kv_cache is not None:
            k, v = torch.cat([kv_cache[0], k], dim=2), torch.cat([kv_cache[1], v], dim=2)
            new_cache = (k, v)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            new_cache = (k, v) if return_cache else None
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        x = x + F.dropout(self.wo1(out.transpose(1, 2).reshape(B, T, D)), self.drop, self.training)
        qx = self.wq_x(self.n2(x)).view(B, T, self.h, self.hd).transpose(1, 2)
        if mem_kv is not None:
            kx, vx = mem_kv
        else:
            kx, vx = self.wkv_x(mem).view(B, mem.shape[1], 2, self.h, self.hd).unbind(2)
            kx, vx = kx.transpose(1, 2), vx.transpose(1, 2)
        outx = F.scaled_dot_product_attention(qx, kx, vx, dropout_p=self.drop if self.training else 0.0)
        x = x + F.dropout(self.wo2(outx.transpose(1, 2).reshape(B, T, D)), self.drop, self.training)
        return x + self.ff(self.n3(x)), new_cache


class Spec2Mol(nn.Module):
    """Peak-conditioned RoPE SwiGLU SMILES decoder with a 48-token Perceiver bottleneck."""

    def __init__(
        self,
        n_add: int = 36,
        n_ins: int = 8,
        d: int = 512,
        n_lat: int = 48,
        n_dec: int = 8,
        n_heads: int = 8,
        drop: float = 0.05,
        enc_d: int = 1024,
        enc_layers: int = 7,
        enc_heads: int = 8,
        enc_fourier: int = 980,
        enc_freq: int = 5997,
    ):
        super().__init__()
        self.d, self.n_lat, self.n_dec = d, n_lat, n_dec
        self.dreams = DreamsEncoder(
            d_model=enc_d,
            n_layers=enc_layers,
            n_heads=enc_heads,
            d_peak=enc_d - enc_fourier,
            d_fourier=enc_fourier,
            n_freq=enc_freq,
            dropout=drop,
        )
        self.pk_proj = nn.Sequential(RMSNorm(enc_d), nn.Linear(enc_d, d, bias=False))
        self.register_buffer("nl_freq", torch.exp(torch.linspace(math.log(0.01), math.log(120.0), 48)))
        self.nl_mlp = nn.Sequential(nn.Linear(48 * 2 + 2 + 4, 256), nn.SiLU(), nn.Linear(256, d, bias=False))
        self.cond_tok = Cond(d, n_add, n_ins)
        self.qual_mlp = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, d, bias=False))
        self.lat_q = nn.Parameter(torch.randn(1, n_lat, d) * 0.02)
        self.perc = nn.ModuleList([PerceiverBlock(d, n_heads, 3 * d, drop) for _ in range(2)])
        self.mem_norm = RMSNorm(d)
        self.null_mem = nn.Parameter(torch.randn(1, n_lat, d) * 0.02)
        self.fp_aux = nn.Sequential(nn.Linear(d, 1024), nn.SiLU(), nn.Linear(1024, 512))
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([DecoderBlock(d, n_heads, 3 * d, drop) for _ in range(n_dec)])
        self.out_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        cos, sin = _precompute_rope(d // n_heads, max_len=MAX_SEQ_LEN + 32)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def encode_spectra(self, mz, it, npk, prec, add, pol, ins, ce, smask, res_feat=None):
        B, M, P = mz.shape
        dev = mz.device
        idx = torch.nonzero(smask.view(-1), as_tuple=False).squeeze(-1)
        if len(idx) == 0:
            return self.null_mem.expand(B, -1, -1).to(mz.dtype)
        mz_v, it_v, npk_v, pr_v = mz.view(B * M, P)[idx], it.view(B * M, P)[idx], npk.view(B * M)[idx], prec.view(B * M)[idx]
        ad_v, po_v, in_v, ce_v = add.view(B * M)[idx], pol.view(B * M)[idx], ins.view(B * M)[idx], ce.view(B * M, 3)[idx]
        pad = torch.arange(P + 1, device=dev)[None] > npk_v[:, None]
        mz_c = torch.cat([pr_v[:, None], mz_v], dim=1)
        it_c = torch.cat([torch.full_like(pr_v[:, None], 1.1), it_v.float()], dim=1)
        z_cond = mz_c.new_zeros((len(idx), self.dreams.d))
        h = self.pk_proj(self.dreams(mz_c, it_c, z_cond, pad, tokens=True))
        ctx = torch.autocast("cuda", enabled=False) if (h.is_cuda and torch.is_autocast_enabled()) else nullcontext()
        with ctx:
            nl = (pr_v[:, None].float() - mz_c.float()).clamp(min=0.0, max=1200.0)
            ang = 2.0 * math.pi * nl[..., None] * self.nl_freq[None, None, :]
            nl_f = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
            rf_c = F.pad(res_feat.view(B * M, P, 4)[idx].float(), (0, 0, 1, 0)) if res_feat is not None else nl.new_zeros((len(idx), P + 1, 4))
            nl_in = torch.cat([nl_f, (nl / 1000.0)[..., None], torch.log1p(it_c.float())[..., None], rf_c], dim=-1)
        h = h + self.nl_mlp(nl_in.to(h.dtype))
        n_frag = (mz_v < pr_v[:, None] - 1.5) & (it_v > 1e-3)
        q_in = torch.stack(
            [torch.log1p(npk_v.float()) / 4.0, torch.log1p(n_frag.sum(1).float()) / 4.0, torch.log1p((it_v * n_frag.float()).sum(1).float()) / 3.0],
            dim=-1,
        )
        sp_emb = self.cond_tok(ad_v, po_v, in_v, ce_v) + self.qual_mlp(q_in.to(h.dtype))
        h = h + sp_emb[:, None, :]
        full_h = h.new_zeros((B * M, P + 1, self.d))
        full_h[idx] = h
        full_val = torch.zeros((B * M, P + 1), dtype=torch.bool, device=dev)
        full_val[idx] = ~pad
        kv = full_h.view(B, M * (P + 1), self.d)
        kv_val = full_val.view(B, M * (P + 1))
        empty = ~kv_val.any(dim=1)
        if empty.any():
            kv_val[empty, 0] = True
        lat = self.lat_q.expand(B, -1, -1).to(kv.dtype)
        for blk in self.perc:
            lat = blk(lat, kv, kv_val)
        return self.mem_norm(lat)

    def decode_logits(self, inp_ids: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        _, T = inp_ids.shape
        x = self.tok_emb(inp_ids)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for blk in self.blocks:
            x, _ = blk(x, mem, cos, sin)
        return self.lm_head(self.out_norm(x))
