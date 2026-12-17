"""Smoke tests for all lean-pipeline modules."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi26 import (
    FPHead,
    FormulaMS,
    LeanPipeline,
    PathDAGModel,
    ScratchEncoder,
    Spec2Mol,
    SpecSetModel,
    annotate_full,
    augment_bag_features,
    build_pathdag_model,
    build_peak_cand_matrix,
    canonicalize_tautomer,
    cemix_ot_simplex,
    compute_union_zscores,
    decode_smiles,
    delta_sym_pair,
    encode_formula,
    encode_smiles,
    featurize_molecule,
    formula_mass,
    interleave_candidates,
    neutral_mass,
    parse_formula,
    parse_observed_spectrum,
    saerens_em_adapt,
)


def _csr_pair(src: np.ndarray, dst: np.ndarray, n: int):
    adj = np.zeros((n, n), dtype=np.float32)
    adj[src, dst] = 1.0
    csr = torch.from_numpy(adj).to_sparse_csr()
    csr_t = torch.from_numpy(adj.T.copy()).to_sparse_csr()
    return csr.crow_indices(), csr.col_indices(), csr.values(), csr_t.crow_indices(), csr_t.col_indices(), csr_t.values()


def test_chem_and_subformula():
    assert parse_formula("C8H10N4O2") == {"C": 8, "H": 10, "N": 4, "O": 2}
    assert abs(formula_mass("C8H10N4O2") - 194.080375) < 1e-4
    assert abs(neutral_mass(195.0877, "[M+H]+") - 194.0804) < 1e-3

    f = np.array([8, 10, 4, 2, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    mz = np.array([195.0877, 138.0662, 110.0713], dtype=np.float64)
    sub, flag, err, nc = annotate_full(f, mz, pol=1)
    assert sub.shape == (3, 10)
    assert flag[0] & 1 == 1
    assert np.all(nc >= 1)


def test_formula_ms_forward():
    model = FormulaMS(n_adduct=4, d=64, layers=2, heads=4, ffn=128)
    model.eval()
    B, n = 2, 5
    typ = torch.tensor([[0, 1, 2, 2, 2], [0, 1, 2, 2, 0]], dtype=torch.long)
    pad = torch.tensor([[False, False, False, False, False], [False, False, False, False, True]])
    pk = typ == 2
    mz = torch.tensor([[0.0, 195.09, 138.07, 110.07, 83.06], [0.0, 303.05, 153.02, 137.02, 0.0]])
    batch = {
        "typ": typ,
        "pad": pad,
        "peak_mask": pk,
        "mz": mz,
        "sprec": torch.tensor([[195.09] * 5, [303.05] * 5]),
        "it": torch.full((B, n), 0.5),
        "rank": torch.arange(n)[None].expand(B, -1),
        "slot": torch.zeros((B, n), dtype=torch.long),
        "sub": torch.zeros((B, n, 10), dtype=torch.long),
        "fgiven": torch.ones((B, n, 10), dtype=torch.long),
        "flag": torch.zeros((B, n), dtype=torch.long),
        "err": torch.zeros((B, n)),
        "nc": torch.zeros((B, n), dtype=torch.long),
        "has_formula": torch.tensor([True, False]),
        "adduct": torch.zeros((B, n), dtype=torch.long),
        "pol": torch.ones((B, n), dtype=torch.long),
        "ce": torch.zeros((B, n, 3)),
    }
    with torch.no_grad():
        fp_logits, pk_logits = model(batch)
    assert fp_logits.shape == (B, 2048)
    assert pk_logits.shape[0] == int(pk.sum())


def test_scratch_encoder_forward():
    enc = ScratchEncoder(d=64, n_layers=2, n_heads=4, ff=128, n_mz=16, n_gap=8)
    head = FPHead(d=64, d_out=32, fp_bits=2048)
    enc.eval(); head.eval()
    mz = torch.tensor([[110.07, 138.07, 195.09, 0.0], [137.02, 153.02, 0.0, 0.0]])
    it = torch.tensor([[0.3, 1.0, 0.4, 0.0], [0.8, 1.0, 0.0, 0.0]])
    npk = torch.tensor([3, 2])
    prec = torch.tensor([195.09, 303.05])
    meta = torch.tensor([[0.0, 1.0, 30.0], [0.0, 1.0, float("nan")]])
    with torch.no_grad():
        g, h = enc(mz, it, npk, prec, meta)
        emb, fp = head(g)
    assert h.shape == (2, 6, 64)
    assert emb.shape == (2, 32)
    assert fp.shape == (2, 2048)


def test_spec2mol_tokenizer_and_forward():
    f_ids = encode_formula("C8H10N4O2")
    s_ids = encode_smiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    assert f_ids is not None and s_ids is not None
    assert decode_smiles(s_ids) == "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"

    dec = Spec2Mol(d=64, n_lat=8, n_dec=2, n_heads=4, enc_d=64, enc_layers=2, enc_heads=4, enc_fourier=48, enc_freq=32)
    dec.eval()
    B, M, P = 2, 2, 4
    mz = torch.rand(B, M, P) * 200 + 40
    it = torch.rand(B, M, P)
    npk = torch.full((B, M), 3, dtype=torch.long)
    prec = torch.tensor([[195.09, 195.09], [303.05, 303.05]])
    add = torch.zeros((B, M), dtype=torch.long)
    pol = torch.ones((B, M), dtype=torch.long)
    ins = torch.zeros((B, M), dtype=torch.long)
    ce = torch.full((B, M, 3), 30.0)
    smask = torch.ones((B, M), dtype=torch.bool)
    with torch.no_grad():
        mem = dec.encode_spectra(mz, it, npk, prec, add, pol, ins, ce, smask)
        logits = dec.decode_logits(torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]), mem)
    assert mem.shape == (B, 8, 64)
    assert logits.shape[:2] == (B, 4)


def test_pathdag_and_cemix():
    model = build_pathdag_model("v2", d=32, L=2, heads=4, dag_layers=2, set_dim=32)
    model.eval()
    B, N, E, T = 2, 4, 3, 3
    crow_d, col_d, val_d, crowT_d, colT_d, valT_d = _csr_pair(np.array([0, 0]), np.array([1, 2]), B * T)
    crow_u, col_u, val_u, crowT_u, colT_u, valT_u = _csr_pair(np.array([1, 2]), np.array([0, 0]), B * T)
    hd = torch.zeros((B * T, 6), dtype=torch.float32); hd[:, 0] = 1.0
    hu = torch.zeros((B * T, 6), dtype=torch.float32); hu[:, 0] = 1.0
    pm = torch.tensor([[[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]], [[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]]], dtype=torch.bool)
    pc = torch.zeros((B, T, E), dtype=torch.bool); pc[:, 1:, 0] = True
    mass0 = torch.tensor([[194.08, 110.05, 84.03], [194.08, 110.05, 84.03]], dtype=torch.float64)
    batch = {
        "i2s": torch.tensor([0, 1], dtype=torch.long),
        "ce_fwd": torch.tensor([30.0, 40.0]),
        "atom_feat": torch.zeros((B, N, 8), dtype=torch.long),
        "atom_mask": torch.ones((B, N), dtype=torch.bool),
        "bonds": torch.tensor([[[0, 1], [1, 2], [2, 3]], [[0, 1], [1, 2], [2, 3]]], dtype=torch.long),
        "bond_feat": torch.zeros((B, E, 8), dtype=torch.long),
        "bond_mask": torch.ones((B, E), dtype=torch.bool),
        "spd": torch.ones((B, N, N), dtype=torch.long),
        "add": torch.zeros((B,), dtype=torch.long),
        "ins": torch.zeros((B,), dtype=torch.long),
        "pool_mask": pm,
        "pool_cut": pc,
        "pool_valid": torch.ones((B, T), dtype=torch.bool),
        "pool_mass0": mass0,
        "pool_shift_lo": torch.full((B, T), -2, dtype=torch.long),
        "pool_shift_hi": torch.full((B, T), 2, dtype=torch.long),
        "pool_feat": torch.zeros((B, T, 4)),
        "dag_crow_d": crow_d, "dag_col_d": col_d, "dag_val_d": val_d,
        "dag_crowT_d": crowT_d, "dag_colT_d": colT_d, "dag_valT_d": valT_d, "dag_h_d": hd,
        "dag_crow_u": crow_u, "dag_col_u": col_u, "dag_val_u": val_u,
        "dag_crowT_u": crowT_u, "dag_colT_u": colT_u, "dag_valT_u": valT_u, "dag_h_u": hu,
        "pf_src": torch.tensor([0, 0], dtype=torch.long),
        "pf_dst": torch.tensor([1, 2], dtype=torch.long),
        "pf_hop": torch.tensor([1, 1], dtype=torch.long),
        "pf_ddepth": torch.tensor([1, 1], dtype=torch.long),
    }
    with torch.no_grad():
        out = model(batch)
    assert out["out"].shape == (B, T * 13 + 48, 2)

    obs = parse_observed_spectrum(np.array([110.07, 138.07, 195.09]), np.array([0.3, 1.0, 0.4]))
    b_p = obs[0]
    preds = [[(b_p, np.array([0.2, 0.9, 0.5], np.float32)) for _ in range(5)] for _ in range(3)]
    scores, alpha = cemix_ot_simplex(preds, obs)
    assert scores.shape == (3,)
    assert abs(float(alpha.sum()) - 1.0) < 1e-5


def test_specset_joint_tier_and_pipeline():
    obs = parse_observed_spectrum(np.array([110.07, 138.07, 195.09]), np.array([0.3, 1.0, 0.4]))
    cand_preds = [
        (np.array([11007, 13807, 19509], dtype=np.int64), np.array([0.3, 0.9, 0.4], dtype=np.float32)),
        (np.array([11007, 15000, 19509], dtype=np.int64), np.array([0.2, 0.8, 0.2], dtype=np.float32)),
        (np.array([12304, 13807], dtype=np.int64), np.array([0.5, 0.6], dtype=np.float32)),
    ]
    pk_mat = build_peak_cand_matrix((obs[0], obs[1].astype(np.float32)), cand_preds)
    assert pk_mat.shape == (3, 68, 8)
    raw = np.random.RandomState(0).randn(1, 3, 4).astype(np.float32)
    c_feat = augment_bag_features(raw, np.zeros(4, np.float32), np.ones(4, np.float32))
    assert c_feat.shape == (1, 3, 16)

    specset = SpecSetModel(f_dim=16, d_pk=16, d_c=32, n_axial=1)
    specset.eval()
    with torch.no_grad():
        lg = specset(torch.from_numpy(c_feat), torch.from_numpy(pk_mat[None]))
    assert lg.shape == (1, 4)

    pi_hat, post = saerens_em_adapt(np.array([0.1, 0.8, 0.9, 0.2]), pi_train=0.25)
    assert 0.0 < pi_hat < 1.0 and post.shape == (4,)

    known = [{"can": "k1", "sim_cos": 0.8, "sim_ent": 0.7, "enc_cos": 0.6, "dec_pmi": 0.1, "formula_tani": 0.5, "specset_logit": 1.2}]
    novel = [{"can": "n1", "sim_cos": 0.9, "sim_ent": 0.8, "enc_cos": 0.7, "dec_pmi": 0.4, "formula_tani": 0.6, "specset_logit": 1.6}]
    zu, zc = compute_union_zscores(known, novel)
    ds, nch = delta_sym_pair(zc["n1"], zu["k1"], np.ones(6))
    assert nch == 6 and np.isfinite(ds)

    pipe = LeanPipeline(
        formula_model=FormulaMS(n_adduct=4, d=64, layers=1, heads=4, ffn=128),
        spec_encoder=ScratchEncoder(d=64, n_layers=1, n_heads=4, ff=128, n_mz=16, n_gap=8),
        fp_head=FPHead(d=64, d_out=32, fp_bits=2048),
        decoder=Spec2Mol(d=32, n_lat=4, n_dec=1, n_heads=4, enc_d=32, enc_layers=1, enc_heads=4, enc_fourier=16, enc_freq=16),
        simulator=build_pathdag_model("v2", d=32, L=1, heads=4, dag_layers=1, set_dim=32),
        specset=specset,
        joint_bundle={"sym_weights": [1.0] * 6, "pi_novel_default": 0.3},
    )
    ranked, stat = pipe.finalize_top25(known, novel, lib_sim_top=0.35, specset_p_none=0.85)
    assert len(ranked) == 2 and stat["p_novel"] > 0.5


def test_rdkit_featurization():
    pytest.importorskip("rdkit")
    assert canonicalize_tautomer("CN1C=NC2=C1C(=O)N(C(=O)N2C)C") == "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
    feat = featurize_molecule("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    assert feat is not None and feat["bond_feat"].shape[1] == 8
