"""PathDAG forward MS/MS simulator and 5-energy mixture scorer."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .pathdag_graph import (
    ATOM_VOCAB,
    BIN_SCALE,
    BOND_VOCAB_V1,
    BOND_VOCAB_V2,
    E_MASS,
    ELEM_MASS,
    H_MASS,
    ION_MASS_MAP,
    N_REARR,
    NBINS,
    NSHIFT,
    PROTON_MASS,
    REARR_CHANNELS,
    SHIFTS,
    UPPER_MZ,
    _C_M,
    _H_M,
    _N_M,
    _O_M,
    _P_M,
    _S_M,
)

CE_GRID_DEFAULT = [12.0, 24.0, 38.0, 55.0, 75.0]
LN4 = math.log(4.0)


def fourier(x: torch.Tensor, nf: int, lo: float, hi: float) -> torch.Tensor:
    f = torch.logspace(lo, hi, nf, device=x.device, dtype=torch.float32) * (2.0 * math.pi)
    a = x.float()[..., None] * f
    return torch.cat((a.sin(), a.cos(), x.float()[..., None] * (10.0 ** lo)), -1)


def mlp(din: int, dh: int, dout: int, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = din
    for _ in range(layers - 1):
        mods += [nn.Linear(d, dh), nn.GELU()]
        d = dh
    return nn.Sequential(*mods, nn.Linear(d, dout))


class SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, A, At):
        ctx.At = At
        return torch.sparse.mm(A, X)

    @staticmethod
    def backward(ctx, g):
        return torch.sparse.mm(ctx.At, g.contiguous()), None, None


class DagMP(nn.Module):
    """Bidirectional sparse-CSR message passing over the contracted fragmentation DAG."""

    def __init__(self, d: int, max_hops: int = 5):
        super().__init__()
        self.mh = max_hops
        self.ln = nn.LayerNorm(d)
        self.down = nn.Linear(d, d)
        self.up = nn.Linear(d, d)
        self.hop = nn.Embedding(2 * (max_hops + 1), d)
        self.out = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, t, Ad, Au, Hd, Hu):
        B, T_, d = t.shape
        use_ac = t.is_cuda and torch.is_autocast_enabled()
        dt = torch.get_autocast_dtype("cuda") if use_ac else t.dtype
        xs = self.ln(t).reshape(B * T_, d).to(dt)
        ctx = torch.autocast("cuda", enabled=False) if use_ac else nullcontext()
        with ctx:
            cv = lambda A: A if A.dtype == dt else A.to(dt)
            gd = SpMM.apply(xs, cv(Ad[0]), cv(Ad[1]))
            gu = SpMM.apply(xs, cv(Au[0]), cv(Au[1]))
            hw = self.hop.weight.to(dt)
            lin = lambda L, x, H: F.linear(x, L.weight.to(dt), L.bias.to(dt)) - L.bias.to(dt) * (H.sum(-1, keepdim=True) == 0).to(dt)
            ad = lin(self.down, gd, Hd) + Hd.to(dt) @ hw[: self.mh + 1]
            au = lin(self.up, gu, Hu) + Hu.to(dt) @ hw[self.mh + 1 :]
        return t + self.out(torch.cat((ad, au), -1)).view(B, T_, d)


class SetLayer(nn.Module):
    def __init__(self, d: int, heads: int, dm: int | None = None):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.so = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.q, self.kv, self.co = nn.Linear(d, d), nn.Linear(dm or d, 2 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, smask, mem, cmask):
        B, T_, d = x.shape
        hd = d // self.h
        q, k, v = self.qkv(self.ln1(x)).view(B, T_, 3, self.h, hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=smask)
        x = x + self.so(a.transpose(1, 2).reshape(B, T_, d))
        qc = self.q(self.ln2(x)).view(B, T_, self.h, hd).transpose(1, 2)
        kc, vc = self.kv(mem).view(B, mem.shape[1], 2, self.h, hd).permute(2, 0, 3, 1, 4)
        x = x + self.co(F.scaled_dot_product_attention(qc, kc, vc, attn_mask=cmask).transpose(1, 2).reshape(B, T_, d))
        return x + self.ff(self.ln3(x))


class GINEGPSBlock(nn.Module):
    """Collision-energy FiLM-conditioned GINE + global graph transformer block."""

    def __init__(self, d: int, heads: int, drop: float = 0.05):
        super().__init__()
        self.h, self.d, self.drop = heads, d, drop
        self.film = nn.Linear(d, 2 * d)
        self.gine_ln = nn.LayerNorm(d)
        self.gine_mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_ln = nn.LayerNorm(d)
        self.edge_upd = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.edge_attn = nn.Linear(d, heads, bias=False)
        self.attn_ln, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff_ln = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, cond, h, e_uv, e_vu, bonds, bm, am, spd_b):
        B, N, d = h.shape
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h_n = self.gine_ln(h)
        h_c = h_n * (1.0 + 0.1 * gamma[:, None]) + 0.1 * beta[:, None]
        u, v = bonds[..., 0], bonds[..., 1]
        u_e, v_e = u[..., None].expand(-1, -1, d), v[..., None].expand(-1, -1, d)
        bm_f = bm[..., None].to(h_c.dtype)
        m_uv = F.gelu(h_c.gather(1, u_e) + e_uv.to(h_c.dtype)) * bm_f
        m_vu = F.gelu(h_c.gather(1, v_e) + e_vu.to(h_c.dtype)) * bm_f
        agg = torch.zeros_like(h_c)
        agg.scatter_add_(1, v_e, m_uv)
        agg.scatter_add_(1, u_e, m_vu)
        h_loc = h + self.gine_mlp((1.0 + self.eps.to(h_c.dtype)) * h_c + agg) * am[..., None].to(h_c.dtype)
        hl_u, hl_v = h_loc.gather(1, u_e), h_loc.gather(1, v_e)
        e_uv = e_uv + self.edge_upd(torch.cat((hl_u, hl_v, self.edge_ln(e_uv)), -1)) * bm_f
        e_vu = e_vu + self.edge_upd(torch.cat((hl_v, hl_u, self.edge_ln(e_vu)), -1)) * bm_f
        eb = self.edge_attn(0.5 * (e_uv + e_vu)) * bm[..., None].to(e_uv.dtype)
        pair = eb.new_zeros(B, N * N, self.h)
        pair.scatter_add_(1, (u * N + v)[..., None].expand(-1, -1, self.h), eb)
        pair.scatter_add_(1, (v * N + u)[..., None].expand(-1, -1, self.h), eb)
        x = torch.cat((cond[:, None], h_loc), 1)
        bias = spd_b.clone()
        bias[:, :, 1:, 1:] = bias[:, :, 1:, 1:] + pair.view(B, N, N, self.h).float().permute(0, 3, 1, 2)
        L = N + 1
        q, k, vv = self.qkv(self.attn_ln(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, vv, attn_mask=bias.to(q.dtype), dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, d))
        x = x + self.ff(self.ff_ln(x))
        return x[:, 0], x[:, 1:] * am[..., None].to(x.dtype), e_uv, e_vu


class GINEGPSEncoder(nn.Module):
    def __init__(self, d: int = 384, L: int = 8, heads: int = 8, n_add: int = 1, n_ins: int = 3, max_spd: int = 15, nf: int = 8, bond_vocab: tuple[int, ...] = BOND_VOCAB_V2):
        super().__init__()
        self.heads, self.nf, self.max_spd = heads, nf, max_spd
        self.atom_emb = nn.ModuleList(nn.Embedding(v, d) for v in ATOM_VOCAB)
        self.bond_emb = nn.ModuleList(nn.Embedding(v, d) for v in bond_vocab)
        self.spd_bias = nn.Embedding(max_spd + 1, heads)
        self.add_emb = nn.Embedding(n_add, d)
        self.ins_emb = nn.Embedding(n_ins, d)
        self.ce_mlp = mlp(2 * nf + 1, d, d)
        self.blocks = nn.ModuleList(GINEGPSBlock(d, heads) for _ in range(L))
        self.ln, self.edge_out_ln = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, atom_feat, atom_mask, bonds, bond_feat, bond_mask, spd, add, ins, ce):
        B, N, _ = atom_feat.shape
        h = sum(emb(atom_feat[..., i].clamp(max=emb.num_embeddings - 1)) for i, emb in enumerate(self.atom_emb))
        e0 = sum(emb(bond_feat[..., i].clamp(max=emb.num_embeddings - 1)) for i, emb in enumerate(self.bond_emb)) * bond_mask[..., None].to(h.dtype)
        e_uv, e_vu = e0, e0.clone()
        cond = self.add_emb(add) + self.ins_emb(ins) + self.ce_mlp(fourier(ce, self.nf, -2.5, -0.5).to(h.dtype))
        spd_b = h.new_zeros(B, N + 1, N + 1, self.heads, dtype=torch.float32)
        spd_b[:, 1:, 1:] = self.spd_bias(spd.clamp(max=self.max_spd)).float()
        keep = torch.cat((atom_mask.new_ones(B, 1), atom_mask), 1)
        spd_b = spd_b.masked_fill(~keep[:, None, :, None], -torch.inf).permute(0, 3, 1, 2).contiguous()
        for blk in self.blocks:
            cond, h, e_uv, e_vu = blk(cond, h, e_uv, e_vu, bonds, bond_mask, atom_mask, spd_b)
        return self.ln(cond), self.ln(h), self.edge_out_ln(0.5 * (e_uv + e_vu))


class MarkovPathFlow(nn.Module):
    """Log-space path accumulation across fragmentation DAG depths 1 -> 2 -> 3."""

    def __init__(self, ds: int, dk: int = 64, max_hops: int = 5):
        super().__init__()
        self.dk = dk
        self.wp, self.wc = nn.Linear(ds, dk), nn.Linear(ds, dk)
        self.hop, self.ce_proj = nn.Embedding(max_hops + 1, 1), nn.Linear(1, 1)
        self.bypass, self.surv = nn.Linear(ds, 1), nn.Linear(ds, 1)
        self.gate = nn.Parameter(torch.tensor(0.15))
        nn.init.zeros_(self.surv.weight)
        nn.init.zeros_(self.surv.bias)
        nn.init.constant_(self.bypass.bias, -2.0)

    def forward(self, t, ce, pf_src, pf_dst, pf_hop, pf_ddepth, depth):
        B, T_, ds = t.shape
        ntot = B * T_
        dev = t.device
        tf = t.reshape(ntot, ds)
        q, k = self.wp(tf).float(), self.wc(tf).float()
        bypass_lp = F.logsigmoid(self.bypass(tf).float().squeeze(-1))
        flow = torch.where(depth.reshape(ntot) == 0, torch.zeros_like(bypass_lp), bypass_lp)
        if pf_src is not None and pf_src.numel() > 0:
            ce_f = (ce.float() / 100.0)[:, None].expand(B, T_).reshape(ntot)
            es = (q[pf_src] * k[pf_dst]).sum(-1) * (1.0 / math.sqrt(self.dk))
            es = es + self.hop(pf_hop).float().squeeze(-1) + self.ce_proj(ce_f[pf_dst, None]).float().squeeze(-1)
            elog = F.logsigmoid(es)
            for dv in (1, 2, 3):
                sel = pf_ddepth == dv
                if not sel.any():
                    continue
                s_i, d_i = pf_src[sel], pf_dst[sel]
                val = flow[s_i] + elog[sel]
                has_in = torch.zeros(ntot, dtype=torch.bool, device=dev)
                has_in.index_fill_(0, d_i, True)
                mx = torch.full((ntot,), -1e9, device=dev, dtype=torch.float32)
                mx.scatter_reduce_(0, d_i, val, reduce="amax", include_self=True)
                ex = torch.exp((val - mx[d_i]).clamp(max=0.0))
                sm = torch.zeros(ntot, device=dev, dtype=torch.float32).index_add_(0, d_i, ex).clamp_min(1e-30)
                upd = torch.logaddexp(mx + torch.log(sm), bypass_lp - 2.0)
                flow = torch.where(has_in, upd, flow)
        return (self.gate.float() * (flow + self.surv(tf).float().squeeze(-1))).view(B, T_)


class PathDAGHead(nn.Module):
    def __init__(self, d: int = 384, dm: int = 96, ds: int = 256, nf: int = 8, dag_layers: int = 3, heads: int = 8):
        super().__init__()
        self.nf = nf
        self.atom_w, self.max_proj = nn.Linear(d, 1), nn.Linear(d, dm)
        feat_dim = 4 + (2 * nf + 1) + (2 * nf + 1) + 2 + 30
        self.feat = mlp(feat_dim, d, d)
        z_base = 5 * d + dm
        self.proj = nn.Linear(z_base, ds)
        self.dag = nn.ModuleList(DagMP(ds) for _ in range(dag_layers))
        self.set_layers = nn.ModuleList(SetLayer(ds, heads, d) for _ in range(dag_layers))
        self.ln = nn.LayerNorm(ds)
        self.flow = MarkovPathFlow(ds, dk=64)
        self.out = mlp(z_base + ds, d, NSHIFT + 1, layers=3)

    def forward(self, cond, h, r, atom_feat, atom_mask, pool_mask, pool_cut, pool_feat, pool_mass0, ce, pool_valid, edges, pf):
        dt = h.dtype
        am_f = atom_mask.to(dt)
        aw = torch.sigmoid(self.atom_w(h)) * am_f[..., None]
        pm = pool_mask.to(dt)
        h_in = (pm @ (h * aw)) / (pm @ aw).clamp_min(1e-4)
        cnt = pm.sum(-1, keepdim=True)
        h_max = self.max_proj(h)[:, None].masked_fill(~pool_mask[..., None], -torch.inf).amax(2).masked_fill(cnt == 0, 0)
        om = (1.0 - pm) * am_f[:, None, :]
        h_out = (om @ h) / om.sum(-1, keepdim=True).clamp_min(1.0)
        pc = pool_cut.to(dt)
        h_cut = (pc @ r) / pc.sum(-1, keepdim=True).clamp_min(1.0)
        comp_a = torch.cat((F.one_hot(atom_feat[..., 0].clamp(max=13), 14).to(dt) / 10.0, (atom_feat[..., 3].to(dt) / 20.0)[..., None]), -1)
        frac = (pool_mass0 / pool_mass0[:, :1].clamp_min(1.0)).float()
        ce_f = fourier(ce, self.nf, -2.5, -0.5)
        x_f = torch.cat(
            (
                pool_feat.float(),
                fourier(pool_mass0, self.nf, -3.2, 0),
                frac[..., None] * ce_f[:, None],
                pool_feat[..., 1:2].float() * ce.float()[:, None, None] / 100.0,
                pool_feat[..., 2:3].float() * ce.float()[:, None, None] / 100.0,
                (pm @ comp_a).float(),
                (om @ comp_a).float(),
            ),
            -1,
        )
        ff = self.feat(x_f.to(dt))
        T_ = h_in.shape[1]
        z = torch.cat((h_in, h_out, h_max, h_cut, ff, cond.to(dt)[:, None].expand(-1, T_, -1)), -1)
        t = self.proj(z)
        mem = torch.cat((cond[:, None], h), 1)
        cmask = torch.cat((atom_mask.new_ones(atom_mask.shape[0], 1), atom_mask), 1)[:, None, None, :]
        for dag_l, set_l in zip(self.dag, self.set_layers):
            t = dag_l(t, *edges)
            t = set_l(t, pool_valid[:, None, None, :], mem, cmask)
        tn = self.ln(t)
        flow_res = self.flow(tn, ce, pf[0], pf[1], pf[2], pf[3], pool_feat[..., 1].long())
        o = self.out(torch.cat((z, tn.to(z.dtype)), -1)).float()
        return o[..., :NSHIFT], o[..., NSHIFT] + flow_res


class RearrangementHead(nn.Module):
    """Precursor-anchored rearrangement neutral-loss and diagnostic-ion residual head (48 channels)."""

    def __init__(self, d: int = 384, dh: int = 256, nf: int = 8):
        super().__init__()
        self.nf = nf
        in_dim = 4 * d + (2 * nf + 1) + 7
        self.ln = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(nn.Linear(in_dim, dh), nn.GELU(), nn.Linear(dh, dh), nn.GELU(), nn.Linear(dh, N_REARR))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.nl_bias = nn.Parameter(torch.full((N_REARR,), -2.0))
        is_nl = [bool(ch[1]) for ch in REARR_CHANNELS]
        req = [[ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]] for ch in REARR_CHANNELS]
        masses = [(c * _C_M + h * _H_M + n * _N_M + o * _O_M + s * _S_M + p * _P_M) - (0.0 if nl_flag else E_MASS)
                  for _, nl_flag, c, h, n, o, s, p in REARR_CHANNELS]
        self.register_buffer("is_nl", torch.tensor(is_nl, dtype=torch.bool))
        self.register_buffer("ch_mass", torch.tensor(masses, dtype=torch.float64))
        self.register_buffer("ch_req", torch.tensor(req, dtype=torch.long))

    def forward(self, cond, h, r, atom_feat, atom_mask, bond_mask, prec_mz, ce):
        B = cond.shape[0]
        am_f, bm_f = atom_mask.float(), bond_mask.float()
        h_f, r_f = h.float(), r.float()
        nat = am_f.sum(1).clamp_min(1.0)
        h_mean = (h_f * am_f[..., None]).sum(1) / nat[:, None]
        h_max = h_f.masked_fill(~atom_mask[..., None], -1e4).amax(1)
        r_mean = (r_f * bm_f[..., None]).sum(1) / bm_f.sum(1).clamp_min(1.0)[:, None]
        el = atom_feat[..., 0]
        c_cnt, h_cnt = ((el == 0) & atom_mask).sum(1), (atom_feat[..., 3] * atom_mask.long()).sum(1) + 1
        n_cnt, o_cnt = ((el == 1) & atom_mask).sum(1), ((el == 2) & atom_mask).sum(1)
        s_cnt, p_cnt = ((el == 3) & atom_mask).sum(1), ((el == 4) & atom_mask).sum(1)
        mol_counts = torch.stack((c_cnt, h_cnt, n_cnt, o_cnt, s_cnt, p_cnt), dim=-1)
        comp_feat = torch.stack((c_cnt.float() / 30.0, h_cnt.float() / 60.0, n_cnt.float() / 10.0, o_cnt.float() / 15.0,
                                 s_cnt.float() / 5.0, p_cnt.float() / 5.0, nat.log() / 4.0), dim=-1)
        feat = torch.cat((cond.float(), h_mean, h_max, r_mean, fourier(ce, self.nf, -2.5, -0.5), comp_feat), dim=-1)
        logits = self.mlp(self.ln(feat).to(cond.dtype)).float() + self.nl_bias.float()[None, :]
        mz = torch.where(self.is_nl[None, :], prec_mz[:, None] - self.ch_mass[None, :], self.ch_mass[None, :].expand(B, -1))
        elem_ok = (mol_counts[:, None, :] >= self.ch_req[None, :, :]).all(dim=-1)
        mass_ok = (mz > 40.0) & (mz < (prec_mz[:, None] - 0.5))
        nl_heavy_req = self.ch_req[:, 0] + self.ch_req[:, 2] + self.ch_req[:, 3] + self.ch_req[:, 4] + self.ch_req[:, 5]
        rem_heavy_ok = (~self.is_nl[None, :]) | ((nat.long()[:, None] - nl_heavy_req[None, :]) >= 2)
        allowed = elem_ok & mass_ok & rem_heavy_ok
        return logits.masked_fill(~allowed, -torch.inf), mz, allowed


class PathDAGModel(nn.Module):
    """Forward MS/MS simulator (34.05M params at default dims)."""

    def __init__(
        self,
        adducts: tuple[str, ...] = ("[M+H]+",),
        d: int = 384,
        L: int = 8,
        heads: int = 8,
        n_ins: int = 3,
        dag_layers: int = 3,
        set_dim: int = 256,
        bond_feat_dim: int = 8,
        use_rearrangement: bool = True,
    ):
        super().__init__()
        bond_vocab = BOND_VOCAB_V2 if bond_feat_dim == 8 else BOND_VOCAB_V1
        self.enc = GINEGPSEncoder(d=d, L=L, heads=heads, n_add=max(len(adducts), 1), n_ins=n_ins, bond_vocab=bond_vocab)
        self.head = PathDAGHead(d=d, dm=min(96, d), ds=set_dim, dag_layers=dag_layers, heads=heads)
        self.rearr = RearrangementHead(d=d, dh=256, nf=8) if use_rearrangement else None
        self.register_buffer("add_mass", torch.tensor([float(ION_MASS_MAP.get(str(a), PROTON_MASS)) for a in adducts] or [PROTON_MASS], dtype=torch.float64))
        self.register_buffer("elem_mass", torch.tensor(ELEM_MASS, dtype=torch.float64))
        self.register_buffer("shifts", torch.tensor(SHIFTS))

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        i2s = batch["i2s"]
        g = lambda k: batch[k].index_select(0, i2s)
        Bf = len(i2s)
        fce = batch["ce_fwd"] if "ce_fwd" in batch else batch["ce"][i2s, 0]
        af, am, bonds, bf, bm = g("atom_feat"), g("atom_mask"), g("bonds"), g("bond_feat"), g("bond_mask")
        add = g("add")
        cond, h, r = self.enc(af, am, bonds, bf, bm, g("spd"), add, g("ins"), fce)
        pm, pc, pv = g("pool_mask"), g("pool_cut"), g("pool_valid")
        mass0, lo, hi, pf_feat = g("pool_mass0"), g("pool_shift_lo"), g("pool_shift_hi"), g("pool_feat")
        n = Bf * pm.shape[1]
        mk = lambda x: torch.sparse_csr_tensor(batch[f"dag_crow_{x}"], batch[f"dag_col_{x}"], batch[f"dag_val_{x}"], (n, n))
        mt = lambda x: torch.sparse_csr_tensor(batch[f"dag_crowT_{x}"], batch[f"dag_colT_{x}"], batch[f"dag_valT_{x}"], (n, n))
        edges = ((mk("d"), mt("d")), (mk("u"), mt("u")), batch["dag_h_d"], batch["dag_h_u"])
        pf = (batch["pf_src"], batch["pf_dst"], batch["pf_hop"], batch["pf_ddepth"])
        shift_logits, frag_logit = self.head(cond, h, r, af, am, pm, pc, pf_feat, mass0, fce, pv, edges, pf)
        sh = self.shifts
        allowed = pv[..., None] & (sh >= lo[..., None]) & (sh <= hi[..., None])
        dag_logits = (shift_logits + frag_logit[..., None]).masked_fill(~allowed, -torch.inf).view(Bf, -1)
        add_mass = self.add_mass[add]
        dag_mz = (mass0[..., None] + sh.double() * H_MASS + add_mass[:, None, None]).view(Bf, -1)
        if self.rearr is not None:
            nl_logits, nl_mz, nl_allowed = self.rearr(cond, h, r, af, am, bm, mass0[:, 0] + add_mass, fce)
            all_logits, all_mz = torch.cat((dag_logits, nl_logits), dim=-1), torch.cat((dag_mz, nl_mz), dim=-1)
        else:
            all_logits, all_mz, nl_allowed = dag_logits, dag_mz, None
        lp = all_logits.log_softmax(-1)
        out = torch.stack((all_mz.float(), (0.5 * lp).exp()), dim=-1)
        res: dict[str, Any] = {"out": out, "rows": torch.full((Bf,), out.shape[1], device=out.device), "lp": lp}
        if self.rearr is not None:
            res["nl_allowed"] = nl_allowed
        return res


def build_pathdag_model(version: str = "v2", d: int = 384, L: int = 8, heads: int = 8, dag_layers: int = 3, set_dim: int = 256, n_ins: int = 3) -> PathDAGModel:
    is_v2 = version == "v2"
    return PathDAGModel(adducts=("[M+H]+",), d=d, L=L, heads=heads, n_ins=n_ins, dag_layers=dag_layers, set_dim=set_dim,
                        bond_feat_dim=8 if is_v2 else 3, use_rearrangement=is_v2)


def parse_observed_spectrum(mzs: np.ndarray | str, intensities: np.ndarray | str) -> tuple:
    mz = np.fromstring(mzs, sep=",", dtype=np.float64) if isinstance(mzs, str) else np.asarray(mzs, dtype=np.float64)
    it = np.fromstring(intensities, sep=",", dtype=np.float64) if isinstance(intensities, str) else np.asarray(intensities, dtype=np.float64)
    keep = (it > 0) & (mz > 0) & (mz < UPPER_MZ)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        zi, zf = np.zeros(0, np.int64), np.zeros(0, np.float64)
        return zi, zf, 0.0, zf, zf, zf, zi, zf, 0.0, zf
    b = np.floor(mz * BIN_SCALE).astype(np.int64) + 1
    ok = (b >= 0) & (b < NBINS)
    b, mz, it = b[ok], mz[ok], it[ok]
    ub, inv = np.unique(b, return_inverse=True)
    v = np.zeros(len(ub), dtype=np.float64)
    np.maximum.at(v, inv, it)
    vmax = v.max()
    sv = np.sqrt(v / vmax) if vmax > 0 else np.zeros_like(v)
    snorm, ssum = float(np.linalg.norm(sv)), float(sv.sum())
    sprob = sv / ssum if ssum > 0 else np.zeros_like(sv)
    lin_p = v / max(float(v.sum()), 1e-12)
    cb = ub // 5
    ucb, cinv = np.unique(cb, return_inverse=True)
    cv = np.zeros(len(ucb), dtype=np.float64)
    np.maximum.at(cv, cinv, sv)
    cnorm = float(np.linalg.norm(cv))
    top_i = np.argpartition(it, -64)[-64:] if len(mz) > 64 else np.arange(len(mz))
    mz_e, it_e = mz[top_i], it[top_i]
    o_m = np.argsort(mz_e)
    mz_e = mz_e[o_m]
    it_e = np.sqrt(it_e[o_m] / max(float(it_e.max()), 1e-12))
    return ub, sv, snorm, sprob, mz_e, lin_p, ucb, cv, cnorm, it_e


def score_spectrum_pair(pred: tuple | None, obs: tuple, need_sim_metrics: bool = True) -> tuple[float, float, float, float, float, float]:
    if pred is None or len(pred[0]) == 0 or len(obs[0]) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, -6.0
    pb, pv = pred[0], pred[1].astype(np.float64)
    p_norm, p_sum = float(np.linalg.norm(pv)), float(pv.sum())
    if p_norm <= 0.0 or p_sum <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, -6.0
    qb, qv, qn, qprob, q_mz_e, q_lin_p, q_ucb, q_cv, q_cnorm, q_sv_e = obs
    _, ip, iq = np.intersect1d(pb, qb, assume_unique=True, return_indices=True)
    if len(ip) > 0:
        cos_001 = float(np.dot(pv[ip], qv[iq]) / (p_norm * qn + 1e-22))
        pp, qq = pv[ip] / p_sum, qprob[iq]
        pq = pp + qq
        ent_sqrt = max(0.0, min(1.0, float(np.sum(pq * np.log(pq) - pp * np.log(pp) - qq * np.log(qq)) / LN4)))
        if need_sim_metrics:
            p_lin = pv * pv
            pl, ql = p_lin[ip] / max(float(p_lin.sum()), 1e-22), q_lin_p[iq]
            pql = pl + ql
            js_sim = max(0.0, min(1.0, float(np.sum(pql * np.log(pql) - pl * np.log(pl) - ql * np.log(ql)) / LN4)))
        else:
            js_sim = 0.0
    else:
        cos_001, ent_sqrt, js_sim = 0.0, 0.0, 0.0
    if need_sim_metrics:
        upcb, cinv = np.unique(pb // 5, return_inverse=True)
        pcv = np.zeros(len(upcb), dtype=np.float64)
        np.maximum.at(pcv, cinv, pv)
        _, cip, ciq = np.intersect1d(upcb, q_ucb, assume_unique=True, return_indices=True)
        cos_005 = float(np.dot(pcv[cip], q_cv[ciq]) / (float(np.linalg.norm(pcv)) * q_cnorm + 1e-22)) if len(cip) > 0 else 0.0
    else:
        cos_005 = 0.0
    p30, q30 = np.power(pv, 0.60), np.power(qv, 0.60)
    p30_n, q30_n = float(np.linalg.norm(p30)) + 1e-12, float(np.linalg.norm(q30)) + 1e-12
    ot_acc = float(np.dot(p30[ip], q30[iq])) if len(ip) > 0 else 0.0
    ti_ot = np.argpartition(pv, -128)[-128:] if len(pb) > 128 else np.arange(len(pb))
    pb_ot, p30_ot = pb[ti_ot], p30[ti_ot]
    qb_s = qb // 3
    for shift_bins, sw in ((-101, 0.45), (101, 0.45), (-202, 0.20), (202, 0.20)):
        _, sip, siq = np.intersect1d((pb_ot + shift_bins) // 3, qb_s, assume_unique=False, return_indices=True)
        if len(sip) > 0:
            ot_acc += sw * float(np.dot(p30_ot[sip], q30[siq]))
    ot_2h = float(ot_acc / (p30_n * q30_n))
    pmz_s = (pb.astype(np.float64) - 0.5) / BIN_SCALE
    ppr_s = (pv * pv) / max(float((pv * pv).sum()), 1e-12)
    if len(q_mz_e) > 0 and len(pmz_s) > 0:
        idx_r = np.searchsorted(pmz_s, q_mz_e)
        idx_l, idx_r = np.clip(idx_r - 1, 0, len(pmz_s) - 1), np.clip(idx_r, 0, len(pmz_s) - 1)
        dl, dr = np.abs(q_mz_e - pmz_s[idx_l]), np.abs(q_mz_e - pmz_s[idx_r])
        best_i, best_d = np.where(dl <= dr, idx_l, idx_r), np.minimum(dl, dr)
        tol = np.maximum(0.006, 12e-6 * q_mz_e)
        p_hit = ppr_s[best_i] * np.exp(-0.5 * (best_d / tol) ** 2) + 1e-4
        w_q = q_sv_e / max(float(q_sv_e.sum()), 1e-12)
        sf_ll = float(np.sum(w_q * np.log(p_hit)))
    else:
        sf_ll = -6.0
    return cos_001, ent_sqrt, cos_005, js_sim, ot_2h, sf_ll


def cemix_ot_simplex(preds_multi_ce: list[list[tuple | None]], obs: tuple, temp: float = 12.0, top_k_fit: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Query-shared 5-energy mixture calibration without instrument or collision-energy metadata."""
    C = len(preds_multi_ce)
    E = len(preds_multi_ce[0]) if C > 0 else 5
    M = np.zeros((C, E), dtype=np.float64)
    for ci in range(C):
        for ei in range(E):
            _, ent, _, _, ot, _ = score_spectrum_pair(preds_multi_ce[ci][ei], obs, need_sim_metrics=False)
            M[ci, ei] = 0.70 * ent + 0.30 * ot
    tk = min(top_k_fit, C)
    if tk > 0:
        col_top = np.sort(M, axis=0)[-tk:].mean(axis=0)
        z = (col_top - col_top.max()) * temp
        alpha = np.exp(z)
        alpha /= max(float(alpha.sum()), 1e-12)
    else:
        alpha = np.full(E, 1.0 / E)
    return (M @ alpha).astype(np.float32), alpha
