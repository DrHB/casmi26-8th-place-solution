"""CASMI 2026 `fm-2026-12-10-v21-hybrid` Wave-16 Surgical Hybrid Stage-2 Hook (`v21_round.py`).

Pure-runtime module (ZERO `experiments.*` / `fm.paths` imports!).
Combines:
  1. **100% Bit-Exact `v19`-U2 (`0.505` / `0.505` live Kaggle double all-time zero-PMID record!):**
     `tier0_v19`, `stage_b_v19` (STRICTLY `V15R._dual_anchor_blend_v15(alpha=0.35, rescue_use_b=False)`,
     `v19_rescue_qmap=False`, `dag14 11+3` — asserted at both build AND runtime per `#1577/#1579`!),
     `meta_v19_dag14`, `settf_v19_fast24` (`w=0.35`, `alpha=0.30`), 1-model `glv3 / gliso / u2-pd2 / iceiso`,
     2-model `isocl` (`1m` 5-CE), 2-model U2 `s2m_pmi`.
  2. **100% Live-Proven `v20`-C3 (`#59625945 = 0.045` all-time generated-only C3 record!):**
     Full-pool `DMS-v2_ens3 + DGA-v5_ens3` -> `pre_ranker_v20_dms_dga.json` (`z_clip_lo_by_col={"dga2_xattn": 0.0}`,
     `k_fast=48`) -> `S2M-v3 + S2M-v6 (4m)` -> `pre_ranker_v20_t0_s2m.json` (`c3_sim_topk=20`, `c3_pd_5ce_max=20`)
     -> dedicated 2-model C3 `PathDAG-v2` 5-CE (`c3_pd_comb_by_sa`) + `s2m_gen (4m, beam=5)` + `n_frigid_anchors=2`
     -> `c3_rerank_v20` (`k20`, `58f` `BASE_4comp`).
  3. **`JointTier-v21` (`joint_tier_v21_bundle.json`)** + Pick A (`CASMI_V21_LOCK_R1_U2=1`, `v21-fortress`) /
     Pick B (`pi_c3=0.25, forbid_r2_on_r1=True`, `v21-apex`)!
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import v101_pathdag_rt as VPD
import v101_round as V101R
import v101_specset_v5_rt as VSS5
import v11b_models_rt as V11BM
import v12_models_rt as V12M
import v15_deep_u2_rt as VDU15
import v15_round as V15R
import v15_specset_rt as VSS15
import v17_round as V17R
import v18_formula_rt as VFM18
import v18_lipid_rt as VLIP18
import v18_models_rt as V18M
import v19_bd3_rt as VBD19
import v19_joint_tier_rt as V19JT
import v19_qmap_rt as VQM19
import v19_specset_rt as VSS19
import v21_c3_rt as V21C3

VRAM_LIMIT_GB = 11.5
U2_BASE_TOPK = 96
U2_ADMIT_TOPK = 36
U2_RESCUE_TOPK = 16
U2_FAST_TOPK = 24
U2_DAG_TOPK = 14
U2_DAG_PRIMARY = 11
C3_FAST_TOPK = 48
C3_SIM_TOPK = 20
C3_PD_5CE_MAX = 20
FINAL_EXACT_TOPK = 28
QMAX_RAW = 16
SIM_MAX_SPEC = 6

TIER1B_DAG14_EXPERTS = V17R.TIER1B_DAG14_EXPERTS

DEFAULT_DEPLOY_CFG = {
    "version": "fm-2026-12-10-v21-hybrid",
    "variant": "nosp",
    "tier2_key": "tier2_v12_ss7_ss61",
    "anchor_mode": "m2_pred",
    "dual_anchor_alpha": 0.30,
    "rescue_use_b": True,
    "use_v19_rescue_qmap": True,
    "v19_rescue_delta_sd": 0.50,
    "v19_rescue_gate_lc0": 0.80,
    "use_v19_qmap_orig": True,
    "u2_base_topk": U2_BASE_TOPK,
    "u2_deep_enabled": True,
    "u2_deep_max_bio_ppm": 20,
    "u2_deep_max_fm_admit": 32,
    "u2_deep_max_admit": U2_ADMIT_TOPK,
    "u2_fast_topk": U2_FAST_TOPK,
    "u2_dag_topk": U2_DAG_TOPK,
    "u2_dag_primary": U2_DAG_PRIMARY,
    "c3_fast_topk": C3_FAST_TOPK,
    "c3_sim_topk": C3_SIM_TOPK,
    "c3_pd_5ce_max": C3_PD_5CE_MAX,
    "c3_max_lc0": 0.72,
    "c3_lock_rank1_u2": False,
    "forbid_r2_on_r1": True,
    "pi_c3": 0.25,
    "drop_s2m_v3_u2": True,
    "use_c1_anchor_lock96": False,
    "c1_hard_tau": 0.96,
    "c1_ent_cos_tau": 0.88,
    "c1_ent_tau": 0.75,
    "use_dga5_ens3": True,
    "use_dms2_ens3": True,
    "dga5_bag_top_k": 24,
    "dms2_bag_top_k": 24,
    "n_glv3_models": 1,
    "n_gliso_models": 1,
    "n_pd2_models": 1,
    "n_c3_pd2_models": 2,
    "n_isocl_models": 2,
    "n_isocl_5ce": 1,
    "n_iceiso_models": 1,
    "s2m_gen_models": 4,
    "s2m_gen_beam": 5,
    "s2m_pmi_models": 2,
    "s2m_pmi_c3_models": 4,
    "n_frigid_anchors": 2,
    "c3_s2m_mix": "opt3",
    "dag_budget": 80_000,
    "dag_max_spec": 96,
    "gl_budget": 80_000,
    "vram_limit_gb": VRAM_LIMIT_GB,
    "settf_enabled": True,
    "settf_bag_mode": "fast24",
    "settf_w": 0.35,
    "settf_alpha": 0.30,
    "settf_gate_lc0": 0.80,
    "settf_bag_k": 24,
    "diso3_enabled": True,
    "diso3_on_c3": False,
    "diso3_bag_top_k": 24,
    "joint_tier_v21_enabled": True,
    "ss8_jq_col": "ss8_j_p_not_u2",
}


def _resolve_dir(root: Path, *names: str) -> Path:
    for nm in names:
        p = root / nm
        if p.is_dir():
            return p
    return root / names[0]


def _resolve_file(root: Path, *rels: str) -> Path:
    for r in rels:
        p = root / r
        if p.is_file():
            return p
    return root / rels[0]


def rescore_hook(m2: pd.DataFrame, root, c: dict, L: dict, out, clock, T):
    t0 = time.time()
    ids = [str(x) for x in L["ids"]]
    n_q = len(ids)
    dev = L["dev"]
    workers = max(1, min(int(L.get("W", 4)), 4))

    broot = Path(os.environ["CASMI_BOOST_ROOT"]).resolve()
    froot = Path(os.environ["CASMI_FRONTIER_ROOT"]).resolve()
    v10root = Path(os.environ["CASMI_V10_ROOT"]).resolve()
    p11aroot = Path(os.environ["CASMI_PROBE_ROOT"]).resolve()
    v101root = Path(os.environ["CASMI_V101_ROOT"]).resolve()
    p11broot = Path(os.environ["CASMI_PROBE_V11B_ROOT"]).resolve()
    p12root = Path(os.environ["CASMI_PROBE_V12_ROOT"]).resolve()
    c13root = Path(os.environ["CASMI_C3_V13_ROOT"]).resolve()
    c14root = Path(os.environ["CASMI_C3_V14_ROOT"]).resolve()
    w11root = Path(os.environ["CASMI_W11_ROOT"]).resolve()
    v21root = Path(os.environ["CASMI_V21_ROOT"]).resolve()

    if n_q <= 10:
        rep = {"status": "probe_passthrough", "n_q": n_q, "s": 0.0}
        (Path(out) / "v21_report.json").write_text(json.dumps(rep, indent=2) + "\n")
        return m2

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0_dir = _resolve_dir(v21root, "tier0_v21", "tier0_v19", "tier0_v18", "tier0_v17")
    t1a_dir = _resolve_dir(v21root, "tier1a_fast24_v21", "tier1a_fast24_v19", "tier1a_fast24_v18", "tier1a_fast24_v17")
    meta_dir = _resolve_dir(v21root, "meta_v21", "meta_v19", "meta_v18")
    c3_rr_dir = _resolve_dir(v21root, "c3_rerank_v21", "c3_rerank_v20", "c3_rerank_v19")
    settf_dir = _resolve_dir(v21root, "settf_v21", "settf_v19", "settf_v18")

    t0_bundle = json.loads(_resolve_file(t0_dir, "tier0_v21_bundle.json", "tier0_v19_bundle.json", "tier0_v18_bundle.json", "tier0_v17_bundle.json").read_text())
    legacy_pre24_info = json.loads((t0_dir / "legacy_tier0_pre24.json").read_text())
    t1a_bundle = json.loads(_resolve_file(t1a_dir, "tier1a_fast24_bundle.json").read_text())
    bundle_meta = json.loads((meta_dir / "meta_v11_bundle.json").read_text())
    jt_bundle = json.loads(_resolve_file(
        v21root, "joint_tier_v21/joint_tier_v21_bundle.json", "joint_tier_v19/joint_tier_v19_bundle.json",
    ).read_text())

    cfg = dict(DEFAULT_DEPLOY_CFG)
    cfg_p = _resolve_file(v21root, "v21_deploy_cfg.json", "v19_deploy_cfg.json")
    if cfg_p.is_file():
        cfg.update(json.loads(cfg_p.read_text()))
    if os.environ.get("CASMI_V21_LOCK_R1_U2") == "1":
        cfg["c3_lock_rank1_u2"] = True

    vram_lim = float(cfg["vram_limit_gb"])
    s1_floor = set(bundle_meta.get("stage1_floor_cols", ["s1", "chk", "fp_tani", "joint1_fp_tani", "phase2_own_cos", "phase2_own_ent", "gl_cos", "gl_ent", "an_mix_all"]))
    z_nan = set(bundle_meta.get("zero_if_nan_cols", ["lc_raw", "lc_hi", "bio_any"]))

    rec: dict = {
        "version": cfg["version"],
        "n_q": n_q,
        "rows_in": int(len(m2)),
        "deploy_cfg": cfg,
        "stage_skips": 0,
        "vram_by_stage": {},
    }

    _here_r19 = str(Path(__file__).resolve().parent)
    sys.path[:] = [_here_r19] + [
        p for p in sys.path
        if p != _here_r19 and not p.rstrip("/").endswith(("/experiments/v10", "/experiments/boost", "/experiments/frontier"))
    ]
    for _shim_m in (
        "iceberg_isocl_v10", "glacier_isocl_v10", "cemix_ot", "specset_arbitrator",
        "specset_v2_triphys", "dualfp_net", "formulams_v7_np",
        "biodeconv", "biodeconv_v2", "biodeconv_v3",
    ):
        __import__(_shim_m)

    import boost_round as BR
    import dualfp_rt as DFPRT
    import frontier_c3_rt as F3
    import isofrnet_v2_rt as I2RT
    import speccand_v2_rt as SCRT
    import specgine_dag_rt as SG_RT
    import specset_v5 as SS5
    import v10_edge_rt as E10
    import v10_priors_rt as P10
    import v10_rescue_rt as R10
    import v11_c3_rt as V11A
    import v11b_c3_rt as V11BC3

    barrier = None
    try:
        m2 = m2.copy().reset_index(drop=True)
        m2["orig_pred"] = m2["pred"].to_numpy(np.float64)

        test_pq = Path(L["K"].find_one(L["a"].input, "test.parquet")).resolve()
        rows16 = L["rows"]
        if rows16.shape[1] > QMAX_RAW:
            rows16 = rows16[:, :QMAX_RAW]

        # 1. Read clean raw 16-scan spectra + build `V66AG-v16` deconvolved specs
        t_rs = time.time()
        v11_raw = V11A.load_raw_scans_v11(test_pq, L["voc"], max_scans=QMAX_RAW)
        v11_raw["v66_specs_by_q"], n_v66_z2 = V21C3.build_v66_specs_v16(
            v11_raw["scans_by_q"], top_k=30, max_scans=QMAX_RAW,
        )
        v11_ids = [str(x) for x in v11_raw["ids"]]
        mid_to_qiL = {mid: i for i, mid in enumerate(ids)}
        raw_scans_by_q: dict[int, list[dict]] = {i: [] for i in range(n_q)}
        q_mass_L: dict[int, float] = {}
        for q_v, mid in enumerate(v11_ids):
            qi_L = mid_to_qiL.get(mid)
            if qi_L is not None:
                raw_scans_by_q[qi_L] = v11_raw["scans_by_q"].get(q_v, [])
                qm_v = v11_raw["q_masses"].get(q_v)
                if qm_v is not None and math.isfinite(float(qm_v)):
                    q_mass_L[qi_L] = float(qm_v)

        upg_voc = json.loads((Path(L["a"].upgrade) / "vocab.json").read_text())
        adds_pd = set(upg_voc.get("adducts", ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+H-H2O]+", "[M+CHO2]-"]))
        q_scans_v5, q_comp_v5 = {}, {}
        for qi in range(n_q):
            rs_q = raw_scans_by_q.get(qi, [])
            if rs_q:
                sc8, cev = SS5._prepare_query_scans_v5(rs_q, adds_pd, max_scans=int(SS5.MAX_SCANS))
                if sc8:
                    q_scans_v5[qi] = sc8
                    q_comp_v5[qi] = cev
        rec["raw_scans"] = {"q_with_v5": len(q_scans_v5), "v66_z2_queries": int(n_v66_z2), "s": round(time.time() - t_rs, 1)}

        # 2. Class-1 Verification & `lib_locked_map`
        import c1_verify_rt as C1
        c1_map, rec["c1_verify"] = C1.verify_top1_lib(m2, L["S"], rows16, broot)
        r_ord0 = m2.sort_values(["q", "orig_pred"], ascending=[True, False], kind="stable")
        r_ord0 = r_ord0[~r_ord0.duplicated(["q", "t14"]) | r_ord0.t14.isna() | r_ord0.t14.astype(str).str.startswith("~")]
        top_row0 = r_ord0.groupby("q").head(1).set_index("q")
        top_lc0 = top_row0["joint1_lib_cos"].to_dict()

        lib_locked_map: dict[int, bool] = {}
        lc0_by_q: dict[int, float] = {}
        pc0_by_q: dict[int, int] = {}
        force_unlock_p12 = (
            os.environ.get("CASMI_V21_FORCE_UNLOCK_PROBE12") == "1"
            and (not os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
            and n_q <= 16
        )
        for qi in range(n_q):
            lc0 = float(BR._lc_val(top_lc0, qi))
            lc0_by_q[qi] = lc0
            ent0, npk0, pc0, is_e1 = c1_map.get(qi, (0.0, 0, 0, 0))
            pc0_by_q[qi] = int(pc0)
            hard_lock = (lc0 >= float(cfg["c1_hard_tau"]) and pc0 == 0)
            ent_lock = (lc0 >= float(cfg["c1_ent_cos_tau"]) and ent0 >= float(cfg["c1_ent_tau"]) and npk0 >= 6 and pc0 == 0 and is_e1 == 0)
            lib_locked_map[qi] = False if force_unlock_p12 else bool(hard_lock or ent_lock)
            if force_unlock_p12:
                lc0_by_q[qi] = min(lc0, 0.50)
        nonlib_qs = [qi for qi in range(n_q) if not lib_locked_map[qi]]
        rec["lib_locked_queries"] = int(sum(lib_locked_map.values()))
        rec["nonlib_queries"] = int(len(nonlib_qs))
        if not nonlib_qs:
            m2_out = m2.drop(columns=["orig_pred"], errors="ignore")
            pk = VPD.release_cuda("all_lib_locked", vram_lim)
            rec["c3_alloc"] = {"r1": 0, "r2": 0, "r3_10": 0, "r11_25": 0}
            rec["rows_added"] = 0; rec["rows_out"] = int(len(m2_out))
            rec["gpu_peak_alloc_gb"] = pk["alloc_gb"]; rec["gpu_peak_reserved_gb"] = pk["reserved_gb"]
            rec["total_s"] = round(time.time() - t0, 1); rec["status"] = "applied"
            (Path(out) / "v21_report.json").write_text(json.dumps(rec, indent=2) + "\n")
            return m2_out

        anx_scores, lc_hits, an_by_q, _, rec["anx_libcos"] = BR._stage_anx_libcos(m2, L, rows16, broot)

        # 3. Single-Pass Query Front-End (`SC4` + `formula_v12` + W13-A calibrated `SpecCand_v2`) + 91M U2 Barrier + `u2_deep_v14`
        cat_paths = R10._find_u2_catalog_paths(L, broot, v10root)
        u2_kh_p = cat_paths.get("u2_keyhash.npy")
        assert u2_kh_p is not None and u2_kh_p.is_file(), "Missing 91M u2_keyhash.npy!"
        lib_t14_p = (broot / "anlib/lib_t14.npy") if (broot / "anlib/lib_t14.npy").is_file() else None
        par_t14_p = (p11aroot / "parents_v10_taut14_u64.npy") if (p11aroot / "parents_v10_taut14_u64.npy").is_file() else None
        barrier = V11A.U2Barrier(u2_kh_path=u2_kh_p, par_t14_path=par_t14_p, lib_t14_path=lib_t14_p)
        rec["barrier"] = dict(getattr(barrier, "meta", {}))

        sc4_ckpts = sorted((p12root / "speccand_v4_np_fp16").glob("f*/best_swa.pt"))
        use_dga5_ens3 = bool(cfg.get("use_dga5_ens3", True))
        use_dms2_ens3 = bool(cfg.get("use_dms2_ens3", True))
        if use_dga5_ens3:
            dga5_ckpts = sorted((w11root / "dreams_graphalign_v5_ens3_fp16").glob("dga5_f*_s*.pt"))
            assert len(dga5_ckpts) == 12, f"Expected 12 DGA-v5_ens3 ckpts, got {len(dga5_ckpts)}"
        else:
            dga5_ckpts = sorted((w11root / "dreams_graphalign_v5_fp16").glob("dga5_f*.pt"))
            assert len(dga5_ckpts) == 4, f"Expected 4 DGA-v5 ckpts, got {len(dga5_ckpts)}"

        if use_dms2_ens3:
            dms2_ckpts = sorted((w11root / "dreams_msalign_v2_ens3_fp16").glob("dms2_f*_s*.pt"))
            assert len(dms2_ckpts) == 12, f"Expected 12 DMS-v2_ens3 ckpts, got {len(dms2_ckpts)}"
        else:
            dms2_ckpts = sorted((c14root / "dreams_msalign_v2_fp16").glob("f*/best_swa.pt"))
            assert len(dms2_ckpts) == 4, f"Expected 4 DMS-v2 ckpts, got {len(dms2_ckpts)}"

        diso3_ckpts = sorted((v21root / "dreams_isofrnet_v3_fp16").glob("diso3_f*.pt"))
        sf35_ckpts = sorted((v21root / "subformduel_v35_fp16").glob("f*_s*.pt"))
        pre_s1_json = _resolve_file(c3_rr_dir, "pre_ranker_v20_zero_cost.json", "pre_ranker_v19_zero_cost.json", "pre_ranker_v18_zero_cost.json", "pre_ranker_v17_zero_cost.json")
        pre_s1_v20_json = _resolve_file(c3_rr_dir, "pre_ranker_v20_dms_dga.json", "pre_ranker_v19_dms.json")
        pre_s2_json = _resolve_file(c3_rr_dir, "pre_ranker_v20_t0_s2m.json", "pre_ranker_v19_t0_s2m.json", "pre_ranker_v18_t0_s2m.json", "pre_ranker_v17_t0_s2m.json")
        assert len(diso3_ckpts) == 4, f"Expected 4 diso3 ckpts in {v21root}, got {len(diso3_ckpts)}"
        assert len(sf35_ckpts) == 12, f"Expected 12 sf35 ckpts in {v21root}, got {len(sf35_ckpts)}"
        assert pre_s1_json.is_file() and pre_s1_v20_json.is_file() and pre_s2_json.is_file(), f"Missing pre_ranker JSONs in {c3_rr_dir}"

        (
            q_forms_v12, q_form_probs_v12, q_fms8_v12, q_sc4_v11, p_fms_r3_v11,
            sc2_qprobs_v11, sc4_qprobs_v11, sc2_precomp_L, rec["formula_v12"],
        ) = VFM18.run_formula_v12_and_fps_v18_rt(
            test_pq=test_pq, bundle_v11=v11_raw, voc=L["voc"],
            v18_root=v21root, c3_v14_root=c14root, probe_v12_root=p12root,
            v10_root=v10root, boost_root=broot, dev=dev, workers=workers, vram_limit_gb=vram_lim,
            L_S=L["S"], L_rows16=rows16, L_ids=ids,
        )
        rec["vram_by_stage"]["formula_v12"] = VPD.release_cuda("formula_v12", vram_lim)

        q_fm1_str_L: dict[int, str] = {}
        q_fm1_prob_L: dict[int, float] = {}
        q_fms8_L: dict[int, np.ndarray] = {}
        q_sc4_L: dict[int, np.ndarray] = {}
        q_forms_L: dict[int, list[str]] = {}
        p_fms_r3_L = np.zeros((n_q, p_fms_r3_v11.shape[1]), dtype=np.float32)

        for q_v, mid in enumerate(v11_ids):
            qi_L = mid_to_qiL.get(mid)
            if qi_L is None:
                continue
            fms_q = q_forms_v12.get(q_v, [])
            q_forms_L[qi_L] = [str(t[0]) for t in fms_q[:3]]
            p_fms_r3_L[qi_L] = p_fms_r3_v11[q_v]
            if fms_q:
                fm1 = str(fms_q[0][0])
                q_fm1_str_L[qi_L] = fm1
                q_fm1_prob_L[qi_L] = float((q_form_probs_v12.get(q_v) or {}).get(fm1, 0.0))
            if q_v in q_fms8_v12:
                q_fms8_L[qi_L] = q_fms8_v12[q_v]
            if q_v in q_sc4_v11:
                q_sc4_L[qi_L] = q_sc4_v11[q_v]

        existing_u2_t14 = set(zip(m2["q"].astype(int), m2["t14"].astype(str)))
        u2_admit_df, rec["u2_deep_v14"] = VDU15.admit_u2_deep_v14_rt(
            L=L, broot=broot, v10root=v10root, v14root=v21root,
            q_forms_by_q=q_forms_L, q_fms8_by_q=q_fms8_L, q_sc4_by_q=q_sc4_L, q_mass_by_q=q_mass_L,
            existing_qt14=existing_u2_t14, nonlib_qs=set(nonlib_qs), workers=workers,
            ppm_tol=10.0,
            max_bio_ppm=int(cfg.get("u2_deep_max_bio_ppm", 20)),
            max_fm_admit=int(cfg.get("u2_deep_max_fm_admit", 32)),
            max_admit_per_q=int(cfg.get("u2_deep_max_admit", U2_ADMIT_TOPK)),
        )

        # 4. Class-3 Super-Union (W13-A + Bet 3a `BD3-v5.1-ExactForm` + `LipidComb-v4`!)
        ov_a, ov_b, ov_meta = V21C3.build_v14_overlays(
            p11aroot, p11broot, p12root, c13root, c3_v14_root=c14root,
            c3_s2m_mix=str(cfg.get("c3_s2m_mix", "opt3")),
        )
        ov_p = V11BC3._build_probe_overlay(ov_a, ov_b, v101_root=v101root)
        rec["c3_overlays"] = ov_meta

        c3_target_qv = [
            q_v for q_v, mid in enumerate(v11_ids)
            if mid in mid_to_qiL and (not lib_locked_map[mid_to_qiL[mid]]) and lc0_by_q[mid_to_qiL[mid]] < float(cfg["c3_max_lc0"])
        ]
        extra_frigid_anc: dict[int, tuple[str, float, int, str]] = {}
        n_fr_anc = int(cfg.get("n_frigid_anchors", 2))
        if n_fr_anc > 2:
            top_can_L = top_row0["can"].astype(str).to_dict()
            for q_v in c3_target_qv:
                qi_L = mid_to_qiL.get(v11_ids[q_v])
                if qi_L is not None and qi_L in top_can_L:
                    cs_a = str(top_can_L[qi_L])
                    qm_a = float(q_mass_L.get(qi_L, float("nan")))
                    if cs_a and "." not in cs_a and math.isfinite(qm_a):
                        extra_frigid_anc[q_v] = (cs_a, qm_a, -1, "u2_top1_anc")

        c3_pool_v11 = pd.DataFrame()
        u2_res_v11 = pd.DataFrame()
        c3_sc4_maps_L: dict[str, dict[tuple[int, str], float]] = {"sc4_cos": {}, "sc4_fp_tani": {}, "sc4_fp_ll": {}}
        c3_dl = float(clock.deadline) - float(c["finalize_s"]) - 600.0
        c3_fast_k = int(cfg.get("c3_fast_topk", C3_FAST_TOPK))
        try:
            if c3_target_qv and float(cfg["pi_c3"]) >= 0.0:
                p_fms_buf = p_fms_r3_v11.copy()
                sc_qprobs_buf = sc2_qprobs_v11.copy()
                with V21C3.patch_v20_c3_generators(
                    p_fms_buf=p_fms_buf, q_fms8_2048=q_fms8_v12,
                    sc_qprobs_buf=sc_qprobs_buf, sc4_qprobs_mat=sc4_qprobs_v11,
                    extra_frigid_anchors=extra_frigid_anc, max_frigid_anchors=n_fr_anc,
                ) as _p21:
                    base_c3, base_u2, rec["v21_c3_gen"] = V11A.generate_c3_super_union_rt(
                        bundle=v11_raw, q_forms=q_forms_v12, p_fms_r3=p_fms_buf, sc_qprobs=sc_qprobs_buf,
                        barrier=barrier, probe_root=ov_p, frontier_root=froot, boost_root=broot,
                        voc=L["voc"], dev=dev, target_qs=c3_target_qv, confident_siblings=None,
                        auto_discover_siblings=True, workers=workers, k_pool=112, k_sim=c3_fast_k,
                        exclude_eval=False, deadline_ts=c3_dl,
                    )
                rec["v66_v21_patch"] = {
                    "fms8_swapped": bool(_p21.v66_fms8_swapped),
                    "fms6_restored": bool(_p21.v66_fms6_restored),
                    "sc4_swapped": bool(_p21.v66_sc4_swapped),
                    "sc2_restored": bool(_p21.v66_sc2_restored),
                    "extra_frigid_added": int(_p21.extra_frigid_added),
                    "frigid_anchors_trimmed": int(getattr(_p21, "frigid_anchors_trimmed", 0)),
                    "z2_queries": int(n_v66_z2),
                    "max_heavy": int(V21C3.MAX_HEAVY_V16),
                    "max_mass": float(V21C3.MAX_MASS_V16),
                }
                VPD.release_cuda("c3_base_gen", vram_lim)
                s2_denovo_raw, rec["s2m_denovo_v16"] = V21C3.run_s2mv6_or_v13_denovo_v16_rt(
                    c3_target_qv, v11_raw["scans_by_q"], q_forms_v12, v11_raw["q_masses"], L["voc"],
                    ov_a, ov_b, dev,
                    n_models=int(cfg["s2m_gen_models"]), beam_size=int(cfg["s2m_gen_beam"]), deadline_ts=c3_dl,
                )
                bd3_nov, bd3_u2, rec["bd3_v51_exact_form"] = VBD19.run_bd3_v51_exact_form_rt(
                    c3_target_qv, v11_raw["scans_by_q"], v11_raw["q_masses"], q_forms_v12, q_form_probs_v12,
                    q_sc4_v11, q_fms8_v12, barrier, ov_b, broot,
                    workers=workers, max_cands=100, max_u2=24, top_fm=3, sc4_prior_ratio=1.0, max_mass=2400.0,
                )
                assert rec["bd3_v51_exact_form"].get("status") == "applied", f"BD3-v5.1 failed: {rec['bd3_v51_exact_form']}"
                lip_nov, lip_u2, rec["lipid_comb_v4"] = VLIP18.run_lipid_comb_v4_rt(
                    c3_target_qv, v11_raw["scans_by_q"], q_forms_v12, q_form_probs_v12, q_sc4_v11, q_fms8_v12,
                    barrier, workers=workers, max_out=48, max_out_u2=20,
                )
                assert rec["lipid_comb_v4"].get("status") == "applied", f"LipidComb-v4 failed: {rec['lipid_comb_v4']}"
                c3_pool_v11, u2_res_v11, c3_sc4_maps_v11, rec["v21_c3_merge"] = V21C3.merge_extra_c3_channels_v15(
                    base_c3, base_u2, s2_denovo_raw, bd3_nov, bd3_u2, lip_nov, lip_u2,
                    v11_raw, q_forms_v12, q_form_probs_v12, p_fms_r3_v11, q_fms8_v12, q_sc4_v11,
                    sc4_ckpts=sc4_ckpts, pre_ranker_json=pre_s1_json, barrier=barrier,
                    dev=str(dev), workers=workers, k_pool=112, k_sim=c3_fast_k,
                    vram_limit_gb=vram_lim,
                )
                if isinstance(c3_sc4_maps_v11, dict):
                    for sk in ("sc4_cos", "sc4_fp_tani", "sc4_fp_ll"):
                        src_m = c3_sc4_maps_v11.get(sk, {})
                        for (qv_k, can_k), val_k in src_m.items():
                            if 0 <= int(qv_k) < len(v11_ids):
                                qi_m = mid_to_qiL.get(v11_ids[int(qv_k)])
                                if qi_m is not None:
                                    c3_sc4_maps_L[sk][(int(qi_m), str(can_k))] = float(val_k)
                rec["vram_by_stage"]["c3_gen"] = VPD.release_cuda("c3_gen", vram_lim)
            else:
                rec["v21_c3_gen"] = {"status": "empty_targets", "s": 0.0}
        finally:
            shutil.rmtree(ov_p, ignore_errors=True)
            shutil.rmtree(ov_a, ignore_errors=True)
            shutil.rmtree(ov_b, ignore_errors=True)

        # Build unified `u2_pool`
        base_cols = list(m2.columns)
        u2_base_k = int(cfg.get("u2_base_topk", U2_BASE_TOPK))
        nonlib_m2 = r_ord0[r_ord0["q"].isin(nonlib_qs)].groupby("q", sort=False).head(u2_base_k).copy()
        nonlib_m2["_is_rescue"] = np.int8(0)
        extra_parts = [nonlib_m2]
        admit_lim = int(cfg.get("u2_deep_max_admit", U2_ADMIT_TOPK))
        for _, rdf, lim_r, q_is_qiL in (
            ("u2_deep", u2_admit_df, admit_lim, True),
            ("c3_u2_rescue", u2_res_v11, U2_RESCUE_TOPK, False),
        ):
            if rdf is None or not len(rdf):
                continue
            r_loc = rdf.copy()
            if "molecule_id" in r_loc.columns:
                r_loc["q"] = r_loc["molecule_id"].astype(str).map(mid_to_qiL)
            elif "q" in r_loc.columns and not q_is_qiL:
                r_loc["q"] = r_loc["q"].astype(int).map(lambda qv: mid_to_qiL.get(v11_ids[qv]) if 0 <= qv < len(v11_ids) else None)
            r_loc = r_loc[r_loc["q"].notna()].copy()
            r_loc["q"] = r_loc["q"].astype(np.int64)
            r_loc = r_loc[r_loc["q"].isin(nonlib_qs)].groupby("q", sort=False).head(lim_r).copy()
            if not len(r_loc):
                continue
            add_df = pd.DataFrame({
                "q": r_loc["q"].to_numpy(np.int64),
                "can": r_loc["can"].astype(str).to_numpy(),
                "t14": (r_loc["taut14"] if "taut14" in r_loc.columns else r_loc["t14"]).astype(str).to_numpy(),
            })
            add_df["orig_pred"] = np.nan; add_df["pred"] = np.nan
            add_df["in_u2"] = 1.0; add_df["is_cat"] = 1.0; add_df["is_gen"] = 0.0
            add_df["joint1_lib_cos"] = 0.0; add_df["stepb_new"] = False; add_df["is_fret"] = False
            add_df["_is_rescue"] = np.int8(1)
            for bcol in ("b_pc", "b_coco", "b_chebi", "b_lipid"):
                if bcol in r_loc.columns:
                    add_df[bcol] = r_loc[bcol].to_numpy(np.float32)
            if "is_bio_deep" in r_loc.columns:
                _ibd = r_loc["is_bio_deep"].to_numpy(np.int8) > 0
                if "b_coco" not in add_df.columns:
                    add_df["b_coco"] = np.where(_ibd, 1.0, 0.0).astype(np.float32)
                else:
                    _cur_bio = (
                        (add_df["b_coco"].fillna(0) > 0)
                        | (add_df["b_chebi"].fillna(0) > 0 if "b_chebi" in add_df.columns else False)
                        | (add_df["b_lipid"].fillna(0) > 0 if "b_lipid" in add_df.columns else False)
                    )
                    add_df["b_coco"] = np.where(_ibd & (~_cur_bio), 1.0, add_df["b_coco"].fillna(0.0)).astype(np.float32)
            for col in base_cols:
                if col not in add_df.columns:
                    add_df[col] = np.nan
            extra_parts.append(add_df[base_cols + ["_is_rescue"]])

        u2_pool = pd.concat(extra_parts, ignore_index=True)
        u2_pool = u2_pool.sort_values(["q", "_is_rescue", "orig_pred"], ascending=[True, True, False], na_position="last", kind="stable")
        u2_pool = u2_pool[~u2_pool.duplicated(["q", "t14"])].reset_index(drop=True)
        u2_pool["is_rescue"] = (u2_pool["_is_rescue"].to_numpy(np.int8) == 1)
        rec["u2_pool_rows"] = int(len(u2_pool))
        rec["u2_pool_rescued_rows"] = int(u2_pool["is_rescue"].sum())

        c3_full_by_q: dict[int, list[str]] = {}
        if len(c3_pool_v11):
            c3_pool_v11 = c3_pool_v11.copy().reset_index(drop=True)
            if "molecule_id" in c3_pool_v11.columns:
                c3_pool_v11["q_L"] = c3_pool_v11["molecule_id"].astype(str).map(mid_to_qiL)
            else:
                c3_pool_v11["q_L"] = c3_pool_v11["q"].astype(int).map(lambda qv: mid_to_qiL.get(v11_ids[qv]) if 0 <= qv < len(v11_ids) else None)
            c3_pool_v11 = c3_pool_v11[c3_pool_v11["q_L"].notna()].copy().reset_index(drop=True)
            c3_pool_v11["q_L"] = c3_pool_v11["q_L"].astype(np.int64)
            c3_pool_v11["q"] = c3_pool_v11["q_L"].to_numpy(np.int64)
            c3_pool_v11["c3_fast48_sel"] = c3_pool_v11["sim_sel"].to_numpy(np.int8)
            c3_full_by_q = {int(q): list(dict.fromkeys(g["can"].astype(str).tolist())) for q, g in c3_pool_v11.groupby("q", sort=False)}
        rec["c3_pool_rows"] = int(len(c3_pool_v11))

        # 5. TIER-0 FULL-POOL SCORING + **Wave-15 Bet C3-Final Full-Pool `DMS-v2_ens3 + DGA-v5_ens3` Stage-1 Rescue (`pre_ranker_v20_dms_dga`)!**
        u2_qc = u2_pool[["q", "can"]].copy()
        u2_keys = list(zip(u2_pool["q"].to_numpy(np.int64), u2_pool["can"].astype(str)))
        u2_cands_by_q = {int(q): list(dict.fromkeys(g["can"].astype(str).tolist())) for q, g in u2_pool.groupby("q", sort=False)}

        sc_ckpts = sorted((broot / "speccand_v2").glob("f*.pt"))
        sc_cos_m, sc_ll_m, sc_tani_m, _, u_fp_map, rec["speccand_v2"] = SCRT.score_speccand(
            sc_ckpts, u2_qc, L["S"], rows16, L["voc"], dev, workers=workers, bs=128, precomputed=sc2_precomp_L,
        )
        rec["speccand_v2"]["used_precomputed_w13a"] = bool(sc2_precomp_L is not None)
        VPD.release_cuda("speccand_v2", vram_lim)

        dfp_ckpts = sorted((broot / "dualfp").glob("f*.pt"))
        dfp_ll_m, dfp_tani_m, _, rec["dualfp"] = DFPRT.score_dualfp_cands(dfp_ckpts, u2_qc, L["S"], rows16, dev, u_fp_map=u_fp_map, workers=workers, bs=128)
        del u_fp_map
        VPD.release_cuda("dualfp", vram_lim)

        fms_probs = dict(BR._get_fms_probs(L, broot) or {})
        miss_fms = {k_fn: v10root / "formulams" / fn_ck for k_fn, fn_ck in (("a2s45", "fms_a2s45.pt"), ("cs35", "fms_cs35.pt")) if k_fn not in fms_probs and (v10root / "formulams" / fn_ck).is_file()}
        if miss_fms:
            import a2_rt as A2RT
            _n_add_f = int(torch.load(next(iter(miss_fms.values())), map_location="cpu", weights_only=False)["model"]["cond.adduct.weight"].shape[0])
            fms_probs.update(A2RT.a2_fp_multi(L["S"], rows16, A2RT._STASH.get("top3"), miss_fms, _n_add_f, dev, unk_ins=int(L["unk"]), bs=128))
            VPD.release_cuda("fms_v6_extra", vram_lim)
        fms_maps, rec["fms_v6"] = BR._score_fms_cands(nonlib_m2, fms_probs, workers, extra_df=u2_qc)
        r3_packed = VSS5.compute_r3_packed_batch(sorted(set(u2_pool["can"].astype(str))), workers=workers)

        fms_r3_ll_m, fms_r3_tani_m = {}, {}
        for qi_f, g in u2_pool.groupby("q", sort=False):
            qi_i = int(qi_f)
            cans_q = list(dict.fromkeys(g["can"].astype(str).tolist()))
            cf = np.unpackbits(np.vstack([r3_packed[s] for s in cans_q]), axis=1, bitorder="little").astype(np.float32)
            p_c = np.clip(p_fms_r3_L[qi_i], 1e-5, 1.0 - 1e-5)
            inter = cf @ p_c
            tv = inter / np.maximum(cf.sum(1) + float(p_c.sum()) - inter, 1e-6)
            lv = cf @ (np.log(p_c) - np.log(1.0 - p_c)) + float(np.log(1.0 - p_c).sum())
            for s, t_v, l_v in zip(cans_q, tv.tolist(), lv.tolist()):
                fms_r3_tani_m[(qi_i, s)] = float(t_v); fms_r3_ll_m[(qi_i, s)] = float(l_v)

        t_f8u = time.time()
        fms7_maps = {"fms7_tani": {}, "fms7_ll": {}, "fms7_comb": {}}
        for qi_f, g in u2_pool.groupby("q", sort=False):
            qi_i = int(qi_f)
            p8 = q_fms8_L.get(qi_i)
            if p8 is None:
                continue
            cans_q = list(dict.fromkeys(g["can"].astype(str).tolist()))
            cf = np.unpackbits(np.vstack([r3_packed[s] for s in cans_q]), axis=1, bitorder="little").astype(np.float32)
            p_c = np.clip(p8.astype(np.float64), 1e-4, 1.0 - 1e-4)
            inter = cf.astype(np.float64) @ p_c
            tv = (inter / (cf.sum(1) + float(p_c.sum()) - inter + 1e-6)).astype(np.float64)
            lv = ((cf.astype(np.float64) @ np.log(p_c) + (1.0 - cf.astype(np.float64)) @ np.log(1.0 - p_c)) / 2048.0).astype(np.float64)
            zt = (tv - float(np.mean(tv))) / max(float(np.std(tv, ddof=1)) if len(tv) > 1 else 0.0, 0.01)
            zl = (lv - float(np.mean(lv))) / max(float(np.std(lv, ddof=1)) if len(lv) > 1 else 0.0, 0.01)
            cv = 0.55 * zt + 0.45 * zl
            for s, t_v, l_v, c_v in zip(cans_q, tv.tolist(), lv.tolist(), cv.tolist()):
                fms7_maps["fms7_tani"][(qi_i, s)] = float(t_v)
                fms7_maps["fms7_ll"][(qi_i, s)] = float(l_v)
                fms7_maps["fms7_comb"][(qi_i, s)] = float(c_v)
        rec["formulams_v8_np_u2"] = {"status": "applied_reused_q_fp", "rows": len(fms7_maps["fms7_tani"]), "s": round(time.time() - t_f8u, 2)}
        del r3_packed

        sc4_maps, _, _, rec["speccand_v4_np"] = V12M.score_speccand_v4_np(
            sc4_ckpts, raw_scans_by_q, cands_by_q=u2_cands_by_q, workers=workers, dev=str(dev), vram_limit_gb=vram_lim,
        )

        # Bet C3-Final (`#R355`): Run BOTH `DMS-v2_ens3` AND `DGA-v5_ens3` on FULL `u2_cands_by_q` AND FULL `c3_full_by_q`
        # BEFORE Stage-1 rescue into `c3_fast48` (`pre_ranker_v20_dms_dga.json` with `z_clip_lo_by_col={"dga2_xattn": 0.0}`)!
        dms2_u2_maps, dms2_c3_maps, dms2_open_lo, rec["dreams_msalign_v2"] = V18M.score_dreams_msalign_v2_v18(
            dms2_ckpts, raw_scans_by_q, u2_cans_by_q=u2_cands_by_q, c3_cans_by_q=c3_full_by_q,
            bag_top_k=int(cfg.get("dms2_bag_top_k", 24)),
            workers=workers, dev=str(dev), vram_limit_gb=vram_lim,
        )
        dga5_u2_maps, dga5_c3_maps, dga5_open_lo, rec["dreams_graphalign_v5"] = V18M.score_dreams_graphalign_v5_v18(
            dga5_ckpts, raw_scans_by_q, u2_cans_by_q=u2_cands_by_q, c3_cans_by_q=c3_full_by_q,
            bag_top_k=int(cfg.get("dga5_bag_top_k", 24)),
            workers=workers, dev=str(dev), vram_limit_gb=vram_lim,
        )
        c3_fast48_by_q: dict[int, list[str]] = {}
        c3_fast48 = pd.DataFrame(columns=["q", "can", "taut14"])
        if len(c3_pool_v11):
            c3_keys_all = list(zip(c3_pool_v11["q"].to_numpy(np.int64), c3_pool_v11["can"].astype(str)))
            c3_pool_v11["dms_cos"] = [dms2_c3_maps["dms_cos"].get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["dms_xattn"] = [dms2_c3_maps["dms_xattn"].get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["dms_fp_tani"] = [dms2_c3_maps["dms_fp_tani"].get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["dms_fp_ll"] = [dms2_c3_maps["dms_fp_ll"].get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["dms2_bag"] = [dms2_c3_maps["dms2_bag"].get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["dga2_cos"] = [dga5_c3_maps["dga4_cos"].get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["dga2_xattn"] = [dga5_c3_maps["dga4_xattn"].get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["dga2_fp_tani"] = [dga5_c3_maps["dga4_fp_tani"].get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["dga4_bag"] = [dga5_c3_maps["dga4_bag"].get(k, np.nan) for k in c3_keys_all]

            c3_pool_v11, c3_fast48_by_q, rec["pre_ranker_v20_dms_dga"] = V21C3.eval_pre_ranker_v20_stage1(
                c3_pool_v11, pre_s1_v20_json, k_fast=c3_fast_k, fast_col="c3_fast48_sel",
            )
            c3_fast48 = c3_pool_v11.loc[c3_pool_v11["c3_fast48_sel"].to_numpy(np.int8) == 1, ["q", "can", "taut14"]].drop_duplicates(["q", "can"]).reset_index(drop=True)
        else:
            rec["pre_ranker_v20_dms_dga"] = {"status": "empty", "s": 0.0}
        rec["c3_fast48_rows"] = int(len(c3_fast48))

        rows16_div, _raw_adds_set = E10.ensure_raw_adducts_and_rows16(L, max_scans=QMAX_RAW)
        if an_by_q and len(u2_pool) and (broot / "anlib/lib_fp.npy").is_file():
            need_an = np.array([(int(q_), str(c_)) not in anx_scores and int(q_) in an_by_q for q_, c_ in u2_keys], dtype=bool)
            if need_an.any():
                from fm import rerank2 as RK
                sub_an = u2_pool.loc[need_an, ["q", "can"]]
                ch_an, cfp_an = RK.chem_table(sub_an["can"].astype(str).to_numpy(), workers)
                can2i_an = {s_: i_ for i_, s_ in enumerate(ch_an["smiles"].astype(str))}
                lib_fp_an = np.load(broot / "anlib/lib_fp.npy", mmap_mode="r")
                for qi_a, ga in sub_an.groupby("q", sort=False):
                    ls_q, sim_q = an_by_q[int(qi_a)]
                    afp = np.asarray(lib_fp_an[ls_q]); afp_pop = np.bitwise_count(afp).sum(1).astype(np.float64); sim3 = sim_q ** 3
                    cans_a = ga["can"].astype(str).tolist()
                    cfp_q = cfp_an[[can2i_an[s_] for s_ in cans_a]]; cfp_pop = np.bitwise_count(cfp_q).sum(1).astype(np.float64)
                    for ci_l, can_a in enumerate(cans_a):
                        inter = np.bitwise_count(afp & cfp_q[ci_l][None, :]).sum(1).astype(np.float64)
                        tani = inter / np.maximum(afp_pop + cfp_pop[ci_l] - inter, 1.0)
                        kp = tani < 0.9999
                        if kp.any():
                            tk_a, s3_a = tani[kp], sim3[kp]
                            anx_scores[(int(qi_a), can_a)] = 0.5 * float(np.max(s3_a * tk_a)) + 0.5 * float(np.sum(s3_a * tk_a) / max(float(np.sum(s3_a)), 1e-12))

        frag_maps, rec["frag_rescore"] = P10.score_frag_rescore_rt(u2_qc, L["S"], rows16_div, workers=workers, max_bonds=160, max_scans=QMAX_RAW)
        ap_maps, rec["aprior_v10"] = P10.score_aprior_v10_rt(u2_qc, _raw_adds_set, v10root, workers=workers)
        npx_maps, rec["npx_v10"] = P10.score_npx_v10_rt(u2_qc, v10root, workers=workers)
        cc_maps, rec["compcleav_v10"] = P10.score_compcleav_rt(u2_qc, L["S"], rows16_div, workers=workers, max_bonds=160, max_scans=QMAX_RAW)
        cr_map, rec["chemrules"] = F3.score_chemrules_rt(u2_qc, L["S"], rows16, workers=workers)

        t0_new = {}
        t0_new["an_mix_all"] = [anx_scores.get(k, np.nan) for k in u2_keys]
        lc_arr = np.clip(np.nan_to_num(u2_pool["joint1_lib_cos"].to_numpy(np.float64), nan=0.0), 0.0, 1.0).astype(np.float32)
        t0_new["lc_raw"] = lc_arr
        t0_new["lc_hi"] = np.clip((lc_arr - 0.70) / 0.30, 0.0, 1.0).astype(np.float32)
        t0_new["sc_cos"] = [sc_cos_m.get(k, np.nan) for k in u2_keys]
        t0_new["sc_ll"] = [sc_ll_m.get(k, np.nan) for k in u2_keys]
        t0_new["sc_tani"] = [sc_tani_m.get(k, np.nan) for k in u2_keys]
        t0_new["dfp_ll"] = [dfp_ll_m.get(k, np.nan) for k in u2_keys]
        t0_new["dfp_tani"] = [dfp_tani_m.get(k, np.nan) for k in u2_keys]
        t0_new["fms_r3_ll"] = [fms_r3_ll_m.get(k, np.nan) for k in u2_keys]
        t0_new["fms_r3_tani"] = [fms_r3_tani_m.get(k, np.nan) for k in u2_keys]
        for fk_c in ("a2s45_ll", "a2s45_tani", "cs35_ll", "cs35_tani"):
            t0_new[fk_c] = [fms_maps.get(fk_c, {}).get(k, np.nan) for k in u2_keys]
        for fk_7, fm_7 in fms7_maps.items():
            t0_new[fk_7] = [fm_7.get(k, np.nan) for k in u2_keys]
        for fk_d, fm_d in dms2_u2_maps.items():
            t0_new[fk_d] = [fm_d.get(k, np.nan) for k in u2_keys]
        for fk_s4, fm_s4 in sc4_maps.items():
            t0_new[fk_s4] = [fm_s4.get(k, np.nan) for k in u2_keys]
        for fk_g5, fm_g5 in dga5_u2_maps.items():
            t0_new[fk_g5] = [fm_g5.get(k, np.nan) for k in u2_keys]
        for fk_fr in ("frag_lin", "frag_pow30", "frag_idf", "frag_lin_ppm", "frag_idf_ppm"):
            t0_new[fk_fr] = [frag_maps.get(fk_fr, {}).get(k, np.nan) for k in u2_keys]
        for ak, am in ap_maps.items():
            t0_new[ak] = [am.get(k, np.nan) for k in u2_keys]
        for nk, nm in npx_maps.items():
            t0_new[nk] = [nm.get(k, np.nan) for k in u2_keys]
        for ck, cm in cc_maps.items():
            t0_new[ck] = [cm.get(k, np.nan) for k in u2_keys]
        t0_new["cr_rule_ll"] = [cr_map.get(k, np.nan) for k in u2_keys]
        abs_ppm_v = u2_pool["abs_ppm"].to_numpy(np.float64).copy() if "abs_ppm" in u2_pool.columns else np.full(len(u2_pool), np.nan, dtype=np.float64)
        nan_ppm = ~np.isfinite(abs_ppm_v)
        if nan_ppm.any():
            from rdkit import Chem as _ChemP
            from rdkit.Chem import Descriptors as _DescP
            _mw_cache: dict[str, float] = {}
            _qs_p = u2_pool["q"].to_numpy(np.int64)
            _cs_p = u2_pool["can"].astype(str).tolist()
            for _ri in np.flatnonzero(nan_ppm).tolist():
                _qm = q_mass_L.get(int(_qs_p[_ri]))
                if _qm is None or not math.isfinite(_qm) or _qm <= 20.0:
                    continue
                _cs = _cs_p[_ri]
                _mw = _mw_cache.get(_cs)
                if _mw is None:
                    _mm = _ChemP.MolFromSmiles(_cs)
                    _mw = float(_DescP.ExactMolWt(_mm)) if _mm is not None else float("nan")
                    _mw_cache[_cs] = _mw
                if math.isfinite(_mw):
                    abs_ppm_v[_ri] = min(abs(_mw - _qm) / max(_qm, 100.0) * 1e6, 50.0)
        t0_new["abs_ppm"] = abs_ppm_v.astype(np.float32)
        t0_new["neg_abs_ppm"] = (-abs_ppm_v).astype(np.float32)
        t0_new["bio_any"] = ((u2_pool["b_coco"].fillna(0) > 0) | (u2_pool["b_chebi"].fillna(0) > 0) | (u2_pool["b_lipid"].fillna(0) > 0)).astype(np.float32)
        ha_m = V101R._heavy_atom_map(u2_pool["can"].astype(str).tolist())
        t0_new["heavy"] = [float(ha_m.get(s, 25)) for s in u2_pool["can"].astype(str)]
        u2_pool = pd.concat([u2_pool.drop(columns=[c for c in t0_new if c in u2_pool.columns]), pd.DataFrame(t0_new, index=u2_pool.index)], axis=1)

        # ---- STAGE A: Universal `tier0_sym` -> `lc0`-adaptive `fast24`! ----
        tie_noise = V17R._deterministic_tie_noise_rt(u2_pool, scale=1e-7)
        orig_pred_arr = u2_pool["orig_pred"].to_numpy(np.float64)
        lc_raw_arr = u2_pool["lc_raw"].to_numpy(np.float64)
        t0_extra_fl = set(t0_bundle.get("extra_floor_cols", ["dga4_bag"]))
        t0_z_nan = set(t0_bundle.get("zero_nan_cols", list(z_nan)))
        t0_zero_cov = bool(t0_bundle.get("zero_coverage_flags", True))

        t0_lin_key = next((k for k in ("tier0_v21_lin", "tier0_v19_lin", "tier0_v18_lin", "tier0_v17_lin") if k in t0_bundle), "tier0_v19_lin")
        t0_lgb_key = next((k for k in ("tier0_v21_lgb", "tier0_v19_lgb", "tier0_v18_lgb", "tier0_v17_lgb") if k in t0_bundle), "tier0_v19_lgb")
        legacy_pre24_oof, leg_t0_miss = V17R._eval_linear_v17(
            u2_pool, legacy_pre24_info, s1_floor, z_nan, row_mask=None, zero_coverage_flags=False, extra_floor_cols=None,
        )
        t0_lin, t0_miss = V17R._eval_linear_v17(
            u2_pool, t0_bundle[t0_lin_key], s1_floor, t0_z_nan, row_mask=None,
            zero_coverage_flags=t0_zero_cov, extra_floor_cols=t0_extra_fl,
        )
        t0_lgb = V17R._eval_lgb_v17(
            u2_pool, t0_bundle[t0_lgb_key], t0_dir, s1_floor, t0_z_nan, row_mask=None,
            workers=workers, zero_coverage_flags=t0_zero_cov, extra_floor_cols=t0_extra_fl,
        )
        assert t0_lgb is not None, f"Missing tier0 LGB models in {t0_dir}!"

        w_t0_lin = float(t0_bundle.get("lin_weight", 0.55))
        w_t0_lgb = float(t0_bundle.get("lgb_weight", 0.45))
        t0_sym = np.zeros(len(u2_pool), dtype=np.float64)
        for _, g in u2_pool.groupby("q", sort=False):
            ix = g.index.to_numpy(np.int64)
            t0_sym[ix] = w_t0_lin * V101R._z_rob(t0_lin[ix], 0.25) + w_t0_lgb * V101R._z_rob(t0_lgb[ix], 0.25)

        w_al_v17 = float(t0_bundle.get("e64_align_v17_w", 0.65))
        w_al_e64 = float(t0_bundle.get("e64_align_e64_w", 0.35))
        is_base_row = ~u2_pool["is_rescue"].to_numpy(bool)
        pre24_sel = np.empty(len(u2_pool), dtype=np.float64)
        for _, g in u2_pool.groupby("q", sort=False):
            ix = g.index.to_numpy(np.int64)
            zi = t0_sym[ix]
            ok = is_base_row[ix] & np.isfinite(legacy_pre24_oof[ix])
            if int(ok.sum()) >= 2:
                mu1, sd1 = float(np.mean(zi[ok])), max(float(np.std(zi[ok])), 0.25)
                po = legacy_pre24_oof[ix[ok]]
                zp = np.clip((po - float(np.mean(po))) / max(float(np.std(po)), 0.25), -4.0, 4.0)
                z_e64 = np.zeros(len(ix), dtype=np.float64)
                z_e64[ok] = mu1 + sd1 * zp
                pre24_sel[ix] = np.where(ok, w_al_v17 * zi + w_al_e64 * z_e64, zi)
            else:
                pre24_sel[ix] = zi
        u2_pool["pre24_phys"] = pre24_sel

        k_fast = int(t0_bundle.get("k_fast", cfg.get("u2_fast_topk", U2_FAST_TOPK)))
        fast24_mask = V17R._select_topk_lc_adaptive_rt(
            u2_pool, pre24_sel, orig_pred_arr, lc_raw_arr,
            k_total=k_fast,
            k_prim_lo=int(t0_bundle.get("k_fast_prim_lo", 20)),
            k_prim_hi=int(t0_bundle.get("k_fast_prim_hi", 12)),
            tie_noise=tie_noise,
            lc_thresh=float(t0_bundle.get("lc_thresh", 0.70)),
        )
        u2_fast24 = u2_pool.loc[fast24_mask, ["q", "can"]].reset_index(drop=True)
        u2_fast24_by_q = {int(q): g["can"].astype(str).tolist() for q, g in u2_fast24.groupby("q", sort=False)}
        rec["tier0_v21"] = {
            "status": "applied",
            "n_cols": len(t0_bundle.get("cols", [])),
            "missing_cols": t0_miss,
            "legacy_missing_cols": leg_t0_miss,
            "zero_coverage_flags": t0_zero_cov,
            "extra_floor_cols": sorted(t0_extra_fl),
            "k_fast": k_fast,
            "fast24_u2_rows": int(len(u2_fast24)),
        }

        # ---- STAGE 5B: Fast-24 (`diso3 [K=24]` + `SF3.5` + `S2M-v6 [2m U2 / 4m C3]`) & Early `S2M` on `c3_fast48`! ----
        diso3_maps, rec["dreams_isofrnet_v3"] = V18M.score_dreams_isofrnet_v3_v17(
            diso3_ckpts, u2_fast24_by_q, raw_scans_by_q, L["voc"],
            bag_top_k=int(cfg.get("diso3_bag_top_k", 24)),
            workers=workers, dev=str(dev), vram_limit_gb=vram_lim,
        )

        u2_f24_smis = sorted({s for cs in u2_fast24_by_q.values() for s in cs})
        sf_mol_map = VSS5.extract_subform_mols_v3(u2_f24_smis, workers=workers)
        sf3_maps, _, rec["subformduel_v35"] = V18M.score_subformduel_v35(
            sf35_ckpts, u2_fast24_by_q, raw_scans_by_q, sf_mol_map=sf_mol_map,
            workers=workers, dev=str(dev), max_scans=QMAX_RAW, vram_limit_gb=vram_lim,
        )

        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        u2_s2m_df = u2_fast24[["q", "can"]].drop_duplicates(["q", "can"]).reset_index(drop=True)
        c3_s2m_df = c3_fast48[["q", "can"]].drop_duplicates(["q", "can"]).reset_index(drop=True)
        _fm_cache: dict[str, str] = {}
        for _s in set(u2_s2m_df["can"].astype(str).tolist()) | set(c3_s2m_df["can"].astype(str).tolist()):
            _m = Chem.MolFromSmiles(_s)
            _fm_cache[_s] = re.sub(r"[+-]\d*$", "", rdMolDescriptors.CalcMolFormula(_m)) if _m is not None else ""
        u2_s2m_df["formula"] = u2_s2m_df["can"].astype(str).map(_fm_cache).fillna("")
        c3_s2m_df["formula"] = c3_s2m_df["can"].astype(str).map(_fm_cache).fillna("")

        s2m_ll_m, s2m_pmi_m, s2m_ll_len_m, s2m_pmi_len_m = {}, {}, {}, {}
        if len(c3_s2m_df):
            s2m_arrs, rec["s2m_pmi_v3_c3"] = V11A._score_s2m_pmi_rt(c3_s2m_df, raw_scans_by_q, p11aroot, froot, L["voc"], dev)
            VPD.release_cuda("s2m_pmi_v3_c3", vram_lim)
            for i in range(len(c3_s2m_df)):
                kq = (int(c3_s2m_df["q"].iloc[i]), str(c3_s2m_df["can"].iloc[i]))
                if "s2m_ll" in s2m_arrs and np.isfinite(s2m_arrs["s2m_ll"][i]): s2m_ll_m[kq] = float(s2m_arrs["s2m_ll"][i])
                if "s2m_pmi" in s2m_arrs and np.isfinite(s2m_arrs["s2m_pmi"][i]): s2m_pmi_m[kq] = float(s2m_arrs["s2m_pmi"][i])
                if "s2m_ll_len" in s2m_arrs and np.isfinite(s2m_arrs["s2m_ll_len"][i]): s2m_ll_len_m[kq] = float(s2m_arrs["s2m_ll_len"][i])
                if "s2m_pmi_len" in s2m_arrs and np.isfinite(s2m_arrs["s2m_pmi_len"][i]): s2m_pmi_len_m[kq] = float(s2m_arrs["s2m_pmi_len"][i])
        else:
            rec["s2m_pmi_v3_c3"] = {"status": "empty", "s": 0.0}

        # Decoupled S2M-v6 Contrastive PMI: exact `2m` on U2 (`v19` parity!) and exact `4m` on C3 (`v20 = 0.045` parity!)
        s2c_v6_dir = c14root / "spec2mol_v6_contrast_fp16"
        s2v5_u2_ll_m, s2v5_u2_lll_m, s2v5_u2_pmi_m, s2v5_u2_pmil_m = {}, {}, {}, {}
        if len(u2_s2m_df):
            s2v5_u2_arrs, rec["s2m_contrast_pmi_u2"] = V18M.score_s2mv6_or_v5_contrast_pmi_rt(
                u2_s2m_df, raw_scans_by_q, p11aroot, p12root, L["voc"], dev,
                v6_dir=s2c_v6_dir, n_models=int(cfg["s2m_pmi_models"]), vram_limit_gb=vram_lim,
            )
            for i in range(len(u2_s2m_df)):
                kq = (int(u2_s2m_df["q"].iloc[i]), str(u2_s2m_df["can"].iloc[i]))
                if np.isfinite(s2v5_u2_arrs["s2mv5_ll"][i]): s2v5_u2_ll_m[kq] = float(s2v5_u2_arrs["s2mv5_ll"][i])
                if np.isfinite(s2v5_u2_arrs["s2mv5_ll_len"][i]): s2v5_u2_lll_m[kq] = float(s2v5_u2_arrs["s2mv5_ll_len"][i])
                if np.isfinite(s2v5_u2_arrs["s2mv5_pmi"][i]): s2v5_u2_pmi_m[kq] = float(s2v5_u2_arrs["s2mv5_pmi"][i])
                if np.isfinite(s2v5_u2_arrs["s2mv5_pmi_len"][i]): s2v5_u2_pmil_m[kq] = float(s2v5_u2_arrs["s2mv5_pmi_len"][i])
        else:
            rec["s2m_contrast_pmi_u2"] = {"status": "empty", "s": 0.0}

        s2v5_c3_ll_m, s2v5_c3_lll_m, s2v5_c3_pmi_m, s2v5_c3_pmil_m = {}, {}, {}, {}
        if len(c3_s2m_df):
            s2v5_c3_arrs, rec["s2m_contrast_pmi_c3"] = V18M.score_s2mv6_or_v5_contrast_pmi_rt(
                c3_s2m_df, raw_scans_by_q, p11aroot, p12root, L["voc"], dev,
                v6_dir=s2c_v6_dir, n_models=int(cfg.get("s2m_pmi_c3_models", 4)), vram_limit_gb=vram_lim,
            )
            for i in range(len(c3_s2m_df)):
                kq = (int(c3_s2m_df["q"].iloc[i]), str(c3_s2m_df["can"].iloc[i]))
                if np.isfinite(s2v5_c3_arrs["s2mv5_ll"][i]): s2v5_c3_ll_m[kq] = float(s2v5_c3_arrs["s2mv5_ll"][i])
                if np.isfinite(s2v5_c3_arrs["s2mv5_ll_len"][i]): s2v5_c3_lll_m[kq] = float(s2v5_c3_arrs["s2mv5_ll_len"][i])
                if np.isfinite(s2v5_c3_arrs["s2mv5_pmi"][i]): s2v5_c3_pmi_m[kq] = float(s2v5_c3_arrs["s2mv5_pmi"][i])
                if np.isfinite(s2v5_c3_arrs["s2mv5_pmi_len"][i]): s2v5_c3_pmil_m[kq] = float(s2v5_c3_arrs["s2mv5_pmi_len"][i])
        else:
            rec["s2m_contrast_pmi_c3"] = {"status": "empty", "s": 0.0}
        rec["s2m_contrast_pmi"] = {"u2": rec["s2m_contrast_pmi_u2"], "c3": rec["s2m_contrast_pmi_c3"]}

        t1a_new = {
            "diso3_sc": [diso3_maps["diso3_sc"].get(k, np.nan) for k in u2_keys],
            "diso3_expl": [diso3_maps["diso3_expl"].get(k, np.nan) for k in u2_keys],
            "neg_diso3_unexpl": [-diso3_maps["diso3_unexpl"][k] if k in diso3_maps["diso3_unexpl"] else np.nan for k in u2_keys],
            "diso3_bag": [diso3_maps["diso3_bag"].get(k, np.nan) for k in u2_keys],
            "sf3_logit": [sf3_maps["sf3_logit"].get(k, np.nan) for k in u2_keys],
            "neg_sf3_unexpl": [-sf3_maps["sf3_unexpl"][k] if k in sf3_maps["sf3_unexpl"] else np.nan for k in u2_keys],
            "sf3_expl5": [sf3_maps["sf3_expl5"].get(k, np.nan) for k in u2_keys],
            "sf3_tree_cov": [sf3_maps["sf3_tree_cov"].get(k, np.nan) for k in u2_keys],
            "sf3_comp_xpol": [sf3_maps["sf3_comp_xpol"].get(k, np.nan) for k in u2_keys],
            "sf3_comp_same": [sf3_maps["sf3_comp_same"].get(k, np.nan) for k in u2_keys],
            "s2m3_ll_v0": [s2m_ll_m.get(k, np.nan) for k in u2_keys],
            "s2m3_pmi_v0": [s2m_pmi_m.get(k, np.nan) for k in u2_keys],
            "s2mv5_ll": [s2v5_u2_ll_m.get(k, np.nan) for k in u2_keys],
            "s2mv5_ll_len": [s2v5_u2_lll_m.get(k, np.nan) for k in u2_keys],
            "s2mv5_pmi": [s2v5_u2_pmi_m.get(k, np.nan) for k in u2_keys],
            "s2mv5_pmi_len": [s2v5_u2_pmil_m.get(k, np.nan) for k in u2_keys],
        }
        u2_pool = pd.concat([u2_pool.drop(columns=[c for c in t1a_new if c in u2_pool.columns]), pd.DataFrame(t1a_new, index=u2_pool.index)], axis=1)

        # ---- STAGE B (`#1577/#1579` P0 PARITY GUARD): Bit-Exact `v19` `dual_anchor_blend_v15(alpha=0.35, rescue_use_b=False)` `11+3` `dag14`! ----
        assert t1a_bundle.get("v19_rescue_qmap") is False, f"P0 Stage-B violation: v19_rescue_qmap={t1a_bundle.get('v19_rescue_qmap')} != False!"
        assert t1a_bundle.get("dag14_rescue_use_b") is False, f"P0 Stage-B violation: dag14_rescue_use_b={t1a_bundle.get('dag14_rescue_use_b')} != False!"
        t1a_da_alpha = float(t1a_bundle.get("dag14_da_alpha", 0.35))
        assert abs(t1a_da_alpha - 0.35) < 1e-6, f"P0 Stage-B violation: dag14_da_alpha={t1a_da_alpha} != 0.35!"

        q_slices_u2 = [(int(qv), g.index.to_numpy(np.int64)) for qv, g in u2_pool.groupby("q", sort=False)]
        t1a_extra_fl = set(t1a_bundle.get("extra_floor_cols", ["dga4_bag"]))
        t1a_z_nan = set(t1a_bundle.get("zero_nan_cols", list(z_nan)))
        t1a_zero_cov = bool(t1a_bundle.get("zero_coverage_flags", True))
        t1a_lin, t1a_miss = V17R._eval_linear_v17(
            u2_pool, t1a_bundle["tier1a_fast24_lin"], s1_floor, t1a_z_nan, row_mask=fast24_mask,
            zero_coverage_flags=t1a_zero_cov, extra_floor_cols=t1a_extra_fl,
        )
        t1a_lgb = V17R._eval_lgb_v17(
            u2_pool, t1a_bundle["tier1a_fast24_lgb"], t1a_dir, s1_floor, t1a_z_nan, row_mask=fast24_mask,
            workers=workers, zero_coverage_flags=t1a_zero_cov, extra_floor_cols=t1a_extra_fl,
        )
        assert t1a_lgb is not None, f"Missing tier1a_fast24 LGB models in {t1a_dir}!"
        w_1a_lin = float(t1a_bundle.get("lin_weight", 0.55))
        w_1a_lgb = float(t1a_bundle.get("lgb_weight", 0.45))
        t1a_blend = np.full(len(u2_pool), np.nan, dtype=np.float64)
        for _, ix in q_slices_u2:
            f_ix = ix[fast24_mask[ix]]
            if len(f_ix):
                t1a_blend[f_ix] = w_1a_lin * V101R._z_rob(t1a_lin[f_ix], 0.25) + w_1a_lgb * V101R._z_rob(t1a_lgb[f_ix], 0.25)
        t1a_stitched = V17R._stitch_tier_scores_rt(u2_pool, t1a_blend, pre24_sel, fast24_mask)
        t1a_da = V15R._dual_anchor_blend_v15(
            u2_pool, orig_pred_arr, t1a_stitched, alpha=t1a_da_alpha, sim_mask=fast24_mask,
            rescue_use_b=False,
        )
        k_dag = int(t1a_bundle.get("k_dag", cfg.get("u2_dag_topk", U2_DAG_TOPK)))
        k_dag_prim = int(t1a_bundle.get("k_dag_primary", cfg.get("u2_dag_primary", U2_DAG_PRIMARY)))
        assert k_dag == 14 and k_dag_prim == 11, f"P0 Stage-B violation: expected dag14 11+3, got {k_dag}/{k_dag_prim}!"
        dag14_mask = V17R._select_topk_quota_rt(
            u2_pool, t1a_da, orig_pred_arr, k_primary=k_dag_prim, k_total=k_dag,
            tie_noise=tie_noise, eligible=fast24_mask,
        )
        assert (dag14_mask <= fast24_mask).all(), "v21_dag14 must be a strict subset of v21_fast24!"
        u2_dag14 = u2_pool.loc[dag14_mask, ["q", "can"]].copy()
        u2_dag14["_sort_sc"] = np.where(np.isfinite(t1a_da[dag14_mask]), t1a_da[dag14_mask], -1e9)
        u2_dag14 = (
            u2_dag14.sort_values(["q", "_sort_sc"], ascending=[True, False], kind="mergesort")
            .drop(columns=["_sort_sc"])
            .reset_index(drop=True)
        )
        u2_dag14_by_q = {int(q): g["can"].astype(str).tolist() for q, g in u2_dag14.groupby("q", sort=False)}
        rec["tier1a_fast24_v21"] = {
            "status": "applied",
            "n_cols": len(t1a_bundle.get("cols", [])),
            "missing_cols": t1a_miss,
            "selector": str(t1a_bundle.get("dag14_selector", "quota_da35_11p3_m2")),
            "stage_b_qmap": False,
            "stage_b_rescue_use_b": False,
            "stage_b_alpha": t1a_da_alpha,
            "k_dag": k_dag,
            "k_dag_primary": k_dag_prim,
            "dag_u2_rows": int(len(u2_dag14)),
        }

        # ---- C3 STAGE-2 PRE-RANKER (`pre_ranker_v20_t0_s2m` -> `c3_dag20`, `K_c3=20`)! ----
        c3_dag16_by_q: dict[int, list[str]] = {}
        c3_dag16 = pd.DataFrame(columns=["q", "can"])
        if len(c3_pool_v11):
            c3_keys_all = list(zip(c3_pool_v11["q"].to_numpy(np.int64), c3_pool_v11["can"].astype(str)))
            c3_pool_v11["s2m_pmi_len"] = [s2m_pmi_len_m.get(k, s2m_pmi_m.get(k, np.nan)) for k in c3_keys_all]
            c3_pool_v11["s2m_ll_len"] = [s2m_ll_len_m.get(k, s2m_ll_m.get(k, np.nan)) for k in c3_keys_all]
            c3_pool_v11["s2mv4_pmi_len"] = [s2v5_c3_pmil_m.get(k, np.nan) for k in c3_keys_all]
            c3_pool_v11["s2mv4_ll_len"] = [s2v5_c3_lll_m.get(k, np.nan) for k in c3_keys_all]

            c3_pool_v11, c3_dag16_by_q, rec["pre_ranker_v20_t0_s2m"] = V21C3.eval_pre_ranker_v17_stage2(
                c3_pool_v11, pre_s2_json, k_dag=int(cfg.get("c3_sim_topk", C3_SIM_TOPK)), fast_col="c3_fast48_sel",
            )
            c3_dag16 = c3_pool_v11.loc[c3_pool_v11["sim_sel"].to_numpy(np.int8) == 1, ["q", "can"]].drop_duplicates(["q", "can"]).reset_index(drop=True)
        else:
            rec["pre_ranker_v20_t0_s2m"] = {"status": "empty", "s": 0.0}
        rec["c3_dag20_rows"] = int(len(c3_dag16))

        # 6. TIER-1B FORWARD SIMULATORS (`dag14` bit-exact `v19` U2 + `dag20` 2m-PathDAG `v20` C3!)
        gliso_union = pd.concat([u2_dag14[["q", "can"]], c3_dag16[["q", "can"]]], ignore_index=True).drop_duplicates(["q", "can"]).reset_index(drop=True)

        gl_ckpts = [p for p in ([broot / "glacier_v3/full1.ckpt"] + sorted((broot / "glacier_v3").glob("glv3_f*.ckpt"))) if p.is_file()][:int(cfg["n_glv3_models"])]
        gl3_avg_m, gl3_ent_m, rec["glacier_v3"] = VPD.score_glacier_v3_seq(
            gl_ckpts, u2_dag14, L["S"], rows16, L["voc"], workers=workers, dev=str(dev), budget=int(cfg["gl_budget"]), max_spec=SIM_MAX_SPEC, vram_limit_gb=vram_lim,
        )
        gliso_ckpts = (sorted((v10root / "glacier_isocl").glob("f*.ckpt")) or sorted((v10root / "glacier_isocl").glob("f*.pt")))[:int(cfg["n_gliso_models"])]
        gliso_maps, gl_5_map, glex_5_map, rec["glacier_isocl_v10"] = VPD.score_glacier_isocl_5ce_seq(
            gliso_ckpts, gliso_union, q_scans_v5, u2_cans_by_q=u2_dag14_by_q, workers=workers, dev=str(dev), budget=int(cfg["gl_budget"]), vram_limit_gb=vram_lim,
        )

        n_u2_pd2 = int(cfg["n_pd2_models"])
        n_c3_pd2 = int(cfg.get("n_c3_pd2_models", 2))
        pd_ckpts = (sorted((broot / "pathdag").glob("pd2_f*.pt")) or sorted((broot / "pathdag").glob("pd2_f*.ckpt")) or sorted((broot / "pathdag").glob("pdvx_f*.pt")))[:max(n_u2_pd2, n_c3_pd2)]
        rec["pathdag_version"] = "pathdag_v2"
        ic_ckpts = (sorted((froot / "isomerspec_cl").glob("f*.pt")) or sorted((froot / "isomerspec_cl").glob("f*.ckpt")))[:int(cfg["n_isocl_models"])]
        c3_pd_lim = int(cfg.get("c3_pd_5ce_max", C3_PD_5CE_MAX))
        dag_maps, cache_5ce_dag, rec["own_pd_isocl_cemix_seq"] = V21C3.score_own_pd_isocl_cemix_seq_v21(
            u2_dag14, c3_dag16, pd_ckpts, ic_ckpts, L, Path(out), clock, float(c["finalize_s"]),
            max_spec=SIM_MAX_SPEC, u2_cans_by_q=u2_dag14_by_q, c3_cans_by_q=c3_dag16_by_q,
            c3_pd_max=c3_pd_lim, n_u2_pd2_models=n_u2_pd2, n_c3_pd2_models=n_c3_pd2,
            n_isocl_5ce=int(cfg.get("n_isocl_5ce", 1)),
            q_scans_v5=q_scans_v5, raw_scans_by_q=raw_scans_by_q,
            dag_budget=int(cfg["dag_budget"]), dag_max_spec=int(cfg["dag_max_spec"]), vram_limit_gb=vram_lim,
        )

        n_ii = int(cfg["n_iceiso_models"])
        ice_gen_ckpts = [broot / f"iceberg/ice5_gen_f{fk}.ckpt" for fk in range(n_ii) if (broot / f"iceberg/ice5_gen_f{fk}.ckpt").is_file()]
        ice_int_ckpts = [v21root / f"iceberg_isocl/f{fk}.ckpt" for fk in range(n_ii) if (v21root / f"iceberg_isocl/f{fk}.ckpt").is_file()]
        iceiso_maps, rec["iceberg_isocl_v10"] = V11BM.score_iceberg_isocl_v10(
            ice_gen_ckpts, ice_int_ckpts, u2_dag14_by_q, raw_scans_by_q, workers=workers, dev=str(dev), vram_limit_gb=vram_lim,
        )

        iso2_ckpts = sorted((broot / "isofrnet_v2").glob("f*.pt"))
        diso_ckpts = sorted((v10root / "dreams_isofrnet_v2").glob("f*.pt")) or sorted((broot / "dreams_isofrnet").glob("f*.pt"))
        (i2_sc, i2_ex, i2_un, rec["isofrnet_v2"]), (di_sc, di_ex, di_un, rec["dreams_isofrnet"]) = I2RT.score_iso2_and_diso(
            iso2_ckpts, diso_ckpts, u2_dag14, L["S"], rows16, L["voc"], dev, workers=workers, pair_bs=160,
        )
        VPD.release_cuda("iso2_diso2", vram_lim)

        dag_gnn_ckpts = sorted((broot / "specgine_dag").glob("f*.pt"))
        sg_m, px_m, sge_m, sga_m = {}, {}, {}, {}
        if dag_gnn_ckpts and len(u2_dag14):
            t_sg = time.time()
            sv, pv, ev, av, _ = SG_RT.score_multi_and_parallax(
                dag_gnn_ckpts, [], u2_dag14["q"].to_numpy(np.int64), u2_dag14["can"].astype(str).to_numpy(),
                L["S"], rows16, L["voc"], dev, cpus=workers, bs=64, xl_w=0.0, return_extra=True,
            )
            for q_s, c_s, s_, p_, e_, a_ in zip(u2_dag14["q"].to_numpy(np.int64), u2_dag14["can"].astype(str), sv, pv, ev, av):
                kq = (int(q_s), c_s)
                if np.isfinite(s_): sg_m[kq] = float(s_)
                if np.isfinite(p_): px_m[kq] = float(p_)
                if np.isfinite(e_): sge_m[kq] = float(e_)
                if np.isfinite(a_): sga_m[kq] = float(a_)
            rec["specgine_dag"] = {"status": "applied", "models": len(dag_gnn_ckpts), "rows": len(sg_m), "s": round(time.time() - t_sg, 1)}
            VPD.release_cuda("specgine_dag", vram_lim)

        t1b_new = {
            "gl3_avg": [gl3_avg_m.get(k, np.nan) for k in u2_keys],
            "gl3_ent_np": [gl3_ent_m.get(k, np.nan) for k in u2_keys],
            **{gk: [gm.get(k, np.nan) for k in u2_keys] for gk, gm in gliso_maps.items()},
            **{
                dk: [dag_maps[dk].get(k, np.nan) for k in u2_keys]
                for dk in ("ownx_cal_avg", "ownx_nc_avg", "r1rep_cal_avg", "pd2_cal_avg", "pd2_nc_avg", "pd2_cal_ent_np", "pd2_nc_ent_np", "ownpd_cal_avg", "ownpd_nc_avg", "isocl_ex4_avg", "isocl_diag_idf", "isocl_nl_cos", "cemix_ent30", "cemix_diag_idf", "cemix_ot_diag_idf", "cemix_ot_hshift")
            },
            **{ik_c: [im_c.get(k, np.nan) for k in u2_keys] for ik_c, im_c in iceiso_maps.items()},
            "iso2_sc": [i2_sc.get(k, np.nan) for k in u2_keys],
            "iso2_expl": [i2_ex.get(k, np.nan) for k in u2_keys],
            "neg_iso2_unexpl": [-i2_un[k] if k in i2_un else np.nan for k in u2_keys],
            "diso2_sc": [di_sc.get(k, np.nan) for k in u2_keys],
            "diso2_expl": [di_ex.get(k, np.nan) for k in u2_keys],
            "neg_diso2_unexpl": [-di_un[k] if k in di_un else np.nan for k in u2_keys],
            "sgdag2_avg": [sg_m.get(k, np.nan) for k in u2_keys],
            "sgdag2_ent_np": [sge_m.get(k, np.nan) for k in u2_keys],
            "sgdag2_avg_np": [sga_m.get(k, np.nan) for k in u2_keys],
            "px_expl": [px_m.get(k, np.nan) for k in u2_keys],
        }
        u2_pool = pd.concat([u2_pool.drop(columns=[c for c in t1b_new if c in u2_pool.columns]), pd.DataFrame(t1b_new, index=u2_pool.index)], axis=1)

        # 7. TIER-2 ARBITRATORS (`SubFormDuel v3.5` on `c3_dag16` + **`SpecSet v7.5 (sparc=0) + SpecSet v8.0`** + `JointDuel v1`)
        c3_sf_need = sorted({s for cs in c3_dag16_by_q.values() for s in cs if s not in sf_mol_map})
        if c3_sf_need:
            sf_mol_map.update(VSS5.extract_subform_mols_v3(c3_sf_need, workers=workers))
        sf3_c3_maps, _, rec["subformduel_v35_c3"] = V18M.score_subformduel_v35(
            sf35_ckpts, c3_dag16_by_q, raw_scans_by_q, sf_mol_map=sf_mol_map,
            workers=workers, dev=str(dev), max_scans=QMAX_RAW, vram_limit_gb=vram_lim,
        ) if c3_dag16_by_q else ({"sf3_logit": {}, "sf3_unexpl": {}}, sf_mol_map, {"status": "empty", "s": 0.0})

        # Bet 1 + Polish P2: `SpecSet v7.5 (sparc=0)` + `SpecSet v8.0` (U2 `dag14` + symmetric Joint `8v12`; zero C3 pass per `#1430`!)
        ext72_map, _ = VSS15.build_ext72_and_ext62_maps(u2_pool, dms2_u2_maps, enable_sparc=False)
        ss8_u2_maps = VSS19.build_ss8_scaled_maps_u2(u2_pool, dms2_u2_maps=dms2_u2_maps)
        joint_by_q = {
            qi: (u2_dag14_by_q[qi][:8], c3_dag16_by_q[qi][:12])
            for qi in u2_dag14_by_q if qi in c3_dag16_by_q and len(c3_dag16_by_q[qi]) >= 1
        }
        u2_feat_lookup: dict[tuple[int, str], dict[str, float]] = {}
        c3_feat_lookup: dict[tuple[int, str], dict[str, float]] = {}
        if joint_by_q:
            c3_fms7_map: dict[tuple[int, str], tuple[float, float]] = {}
            if len(c3_pool_v11):
                for rr_c in c3_pool_v11.loc[c3_pool_v11["sim_sel"].to_numpy(np.int8) == 1].itertuples(index=False):
                    c3_fms7_map[(int(rr_c.q), str(rr_c.can))] = (
                        float(getattr(rr_c, "fms7_tani", float("nan"))),
                        float(getattr(rr_c, "fms7_ll", float("nan"))),
                    )
            for qi_j, (u_u, c_u) in joint_by_q.items():
                for s in u_u:
                    kq = (int(qi_j), str(s))
                    u2_feat_lookup[kq] = {
                        "dms_cos": dms2_u2_maps["dms_cos"].get(kq, float("nan")),
                        "dms_xattn": dms2_u2_maps["dms_xattn"].get(kq, float("nan")),
                        "dms_fp_tani": dms2_u2_maps["dms_fp_tani"].get(kq, float("nan")),
                        "dms_fp_ll": dms2_u2_maps["dms_fp_ll"].get(kq, float("nan")),
                        "dga5_xattn": dga5_u2_maps["dga4_xattn"].get(kq, float("nan")),
                        "dga5_cos": dga5_u2_maps["dga4_cos"].get(kq, float("nan")),
                        "dga5_fp_tani": dga5_u2_maps["dga4_fp_tani"].get(kq, float("nan")),
                        "sc4_cos": sc4_maps["sc4_cos"].get(kq, float("nan")),
                        "sc4_fp_tani": sc4_maps["sc4_fp_tani"].get(kq, float("nan")),
                        "sc4_fp_ll": sc4_maps["sc4_fp_ll"].get(kq, float("nan")),
                        "fms8_tani": fms7_maps["fms7_tani"].get(kq, float("nan")),
                        "fms8_ll": fms7_maps["fms7_ll"].get(kq, float("nan")),
                        "s2mv6_pmi": s2v5_u2_pmi_m.get(kq, float("nan")),
                        "s2mv6_pmi_len": s2v5_u2_pmil_m.get(kq, float("nan")),
                    }
                for s in c_u:
                    kq = (int(qi_j), str(s))
                    ft8, fl8 = c3_fms7_map.get(kq, (float("nan"), float("nan")))
                    c3_feat_lookup[kq] = {
                        "dms_cos": dms2_c3_maps["dms_cos"].get(kq, float("nan")),
                        "dms_xattn": dms2_c3_maps["dms_xattn"].get(kq, float("nan")),
                        "dms_fp_tani": dms2_c3_maps["dms_fp_tani"].get(kq, float("nan")),
                        "dms_fp_ll": dms2_c3_maps["dms_fp_ll"].get(kq, float("nan")),
                        "dga5_xattn": dga5_c3_maps["dga4_xattn"].get(kq, float("nan")),
                        "dga5_cos": dga5_c3_maps["dga4_cos"].get(kq, float("nan")),
                        "dga5_fp_tani": dga5_c3_maps["dga4_fp_tani"].get(kq, float("nan")),
                        "sc4_cos": c3_sc4_maps_L["sc4_cos"].get(kq, float("nan")),
                        "sc4_fp_tani": c3_sc4_maps_L["sc4_fp_tani"].get(kq, float("nan")),
                        "sc4_fp_ll": c3_sc4_maps_L["sc4_fp_ll"].get(kq, float("nan")),
                        "fms8_tani": ft8,
                        "fms8_ll": fl8,
                        "s2mv6_pmi": s2v5_c3_pmi_m.get(kq, float("nan")),
                        "s2mv6_pmi_len": s2v5_c3_pmil_m.get(kq, float("nan")),
                    }
        ss8_joint_ext = VSS19.build_ss8_scaled_maps_joint(joint_by_q, u2_feat_lookup, c3_feat_lookup) if joint_by_q else {}

        ss7_ckpts = sorted((v21root / "specset_v7_5").glob("*.pt"))
        ss8_ckpts = sorted((v21root / "specset_v8").glob("*.pt"))
        assert len(ss7_ckpts) >= 4 and len(ss8_ckpts) >= 4, f"Missing SpecSet v7.5 ({len(ss7_ckpts)}) / v8.0 ({len(ss8_ckpts)}) ckpts!"
        ss_res = VSS19.score_specset_v75_and_v80(
            ss7_ckpts, ss8_ckpts, u2_dag14_by_q, q_scans_v5, q_comp_v5, cache_5ce_dag, gl_5_map, glex_5_map,
            sf_mol_map, ext72_map=ext72_map, ss8_u2_maps=ss8_u2_maps,
            joint_by_q=joint_by_q, ss8_joint_ext=ss8_joint_ext,
            c3_cans_by_q=None, ss8_c3_maps=None,
            workers=workers, dev=str(dev), vram_limit_gb=vram_lim,
        )
        ss7_maps = ss_res["ss7_maps"]
        ss8_maps = ss_res["ss8_maps"]
        ss8_u2_open_lo = ss_res["ss8_u2_open_lo"]
        ss8_j_logit_map = ss_res["ss8_j_logit_map"]
        ss8_phys_j_logit_map = ss_res["ss8_phys_j_logit_map"]
        jq_col_use = str(jt_bundle.get("jq_col", cfg.get("ss8_jq_col", "ss8_phys_j_p_not_u2")))
        joint_p_not_u2 = ss_res["ss8_joint_p_not_u2"] if jq_col_use == "ss8_j_p_not_u2" else ss_res["ss8_phys_joint_p_not_u2"]
        rec["specset_v75_v80"] = ss_res["report"]

        # Wave-16 Hybrid: Dedicated 2-model `c3_pd_comb_by_sa` scoring on `c3_dag20` BEFORE `del cache_5ce_dag`!
        c3_pd2_maps, rec["c3_pd2_5ce"] = V21C3.extract_c3_pd2_5ce_from_cache_v21(
            c3_dag16_by_q, raw_scans_by_q, cache_5ce_dag, max_scans=4,
        )

        # C3-isolated `gliso_diag_idf, gliso_subf_ll, isocl_diag_idf, isocl_subf_ll` over ALL `c3_dag16`
        c3_gliso_diag_idf: dict[tuple[int, str], float] = {}
        c3_gliso_subf_ll: dict[tuple[int, str], float] = {}
        c3_isocl_diag_idf: dict[tuple[int, str], float] = {}
        c3_isocl_subf_ll: dict[tuple[int, str], float] = {}
        ic_5_map = cache_5ce_dag.get("ic_by_sa", {}) if isinstance(cache_5ce_dag, dict) else {}
        for qi_c, c3_pool_raw in c3_dag16_by_q.items():
            c3_pool_q = list(dict.fromkeys(c3_pool_raw))
            scs_c = q_scans_v5.get(int(qi_c), [])
            if not c3_pool_q or not scs_c:
                continue
            gd_acc = np.zeros(len(c3_pool_q), np.float64); w_gd = 0.0
            id_acc = np.zeros(len(c3_pool_q), np.float64); w_ic = 0.0
            gsf_l: list[list[float]] = [[] for _ in c3_pool_q]
            isf_l: list[list[float]] = [[] for _ in c3_pool_q]
            for sc in scs_c:
                pb = int(sc["pbin"])
                pmz = float(sc.get("prec_use", (pb - 0.5) / 100.0))
                qb, qv1 = sc["qcl"][0], sc["qcl"][1]
                obs = sc.get("raw_spec")
                if obs is None:
                    obs = (qb, np.power(np.maximum(qv1.astype(np.float64), 1e-12), 1.0 / 0.30).astype(np.float32))
                obs_mz = (obs[0].astype(np.float64) - 0.5) / 100.0
                obs_it = obs[1].astype(np.float64)
                ce_q = float(sc.get("ce_med", 35.0))
                k_near = int(np.argmin(np.abs(VPD.CE_GRID - ce_q)))
                ga = sc.get("gl_ad")
                if ga is not None and gl_5_map:
                    ps_near = [gl_5_map[(s, ga)][k_near] if (s, ga) in gl_5_map else None for s in c3_pool_q]
                    if len(c3_pool_q) >= 2:
                        ds, ws = VPD.FPD._diag_idf_for_pool(ps_near, obs, pb, nb=VPD.PREC_STRIP_NB)
                        if ws > 0:
                            gd_acc += ws * ds; w_gd += ws
                    for ci_l, sp_g in enumerate(ps_near):
                        if sp_g is not None and len(sp_g[0]):
                            sv = V11A._subf_raw_ll((sp_g[0].astype(np.float64) - 0.5) / 100.0, sp_g[1].astype(np.float64), obs_mz, obs_it, pmz)
                            if math.isfinite(sv):
                                gsf_l[ci_l].append(sv)
                pa = sc.get("pd_ad")
                if pa is not None and ic_5_map:
                    cl5_ic = [ic_5_map[(s, pa)] if (s, pa) in ic_5_map else None for s in c3_pool_q]
                    if len(c3_pool_q) >= 2:
                        di, _, _, _, wcm = VPD.FPD._cemix_score_scan(cl5_ic, obs, pb, nb=VPD.PREC_STRIP_NB, p_base=None, precleaned=True)
                        if wcm > 0:
                            id_acc += wcm * di; w_ic += wcm
                    for ci_l, sp5_i in enumerate(cl5_ic):
                        if sp5_i is not None and sp5_i[k_near] is not None and len(sp5_i[k_near][0]):
                            pb_i, pv1_i = sp5_i[k_near][0], sp5_i[k_near][1]
                            pw_i = np.power(np.maximum(pv1_i.astype(np.float64), 1e-12), 1.0 / 0.30)
                            sv = V11A._subf_raw_ll((pb_i.astype(np.float64) - 0.5) / 100.0, pw_i, obs_mz, obs_it, pmz)
                            if math.isfinite(sv):
                                isf_l[ci_l].append(sv)
            if w_gd > 0:
                for s, v in zip(c3_pool_q, gd_acc / w_gd):
                    c3_gliso_diag_idf[(int(qi_c), s)] = float(v)
            if w_ic > 0:
                for s, dv in zip(c3_pool_q, id_acc / w_ic):
                    c3_isocl_diag_idf[(int(qi_c), s)] = float(dv)
            for s, gls, ils in zip(c3_pool_q, gsf_l, isf_l):
                if gls:
                    c3_gliso_subf_ll[(int(qi_c), s)] = float(np.mean(gls))
                if ils:
                    c3_isocl_subf_ll[(int(qi_c), s)] = float(np.mean(ils))
        rec["c3_diag_idf_rows"] = {
            "gliso_diag_idf": len(c3_gliso_diag_idf), "gliso_subf_ll": len(c3_gliso_subf_ll),
            "isocl_diag_idf": len(c3_isocl_diag_idf), "isocl_subf_ll": len(c3_isocl_subf_ll),
        }

        del gl_5_map, glex_5_map, cache_5ce_dag, sf_mol_map
        gc.collect()

        jd_ckpts = sorted((froot / "jointduel_v1").glob("f*.pt"))
        jd_c2_m = {}
        if jd_ckpts and u2_dag14_by_q:
            c2_grps = [(qi_j, cs[:12]) for qi_j, cs in u2_dag14_by_q.items() if len(cs) >= 2]
            jd_c2_m, _, _, rec["jointduel_v1"] = F3.score_jointduel_rt(jd_ckpts, c2_grps, [], L["S"], rows16, L["voc"], dev, workers=workers)
            VPD.release_cuda("jointduel_v1", vram_lim)

        # Bet 1 (`#R334` parity): map `SpecSet v8.0` (`ss8_*`) cleanly into `ss61_*` slots!
        t2_new = {
            "ss7_logit": [ss7_maps["ss7_logit"].get(k, np.nan) for k in u2_keys],
            "neg_ss7_falsif": [-ss7_maps["ss7_falsif"][k] if k in ss7_maps["ss7_falsif"] else np.nan for k in u2_keys],
            "ss7_gl_sf_ll": [ss7_maps["ss7_gl_sf_ll"].get(k, np.nan) for k in u2_keys],
            "ss61_logit": [ss8_maps["ss8_logit"].get(k, np.nan) for k in u2_keys],
            "neg_ss61_falsif": [-ss8_maps["ss8_falsif"][k] if k in ss8_maps["ss8_falsif"] else np.nan for k in u2_keys],
            "ss61_gl_sf_ll": [ss8_maps["ss8_gl_sf_ll"].get(k, np.nan) for k in u2_keys],
            "jd_deb": [float(jd_c2_m[k]) if k in jd_c2_m else np.nan for k in u2_keys],
        }
        u2_pool = pd.concat([u2_pool.drop(columns=[c for c in t2_new if c in u2_pool.columns]), pd.DataFrame(t2_new, index=u2_pool.index)], axis=1)

        # ---- STAGE C & STAGE D (`meta_v19_dag14` + Bet 4a/4b `repair_t1_rescue_qmap` + `SetTF-v19` `use_qmap_orig`!) ----
        t1_lin_sc, t1_miss = V17R._eval_linear_v17(u2_pool, bundle_meta["tier1_nosp_lin"], s1_floor, z_nan, row_mask=dag14_mask)
        t1_lgb_sc = V17R._eval_lgb_v17(u2_pool, bundle_meta.get("tier1_nosp_lgb"), meta_dir, s1_floor, z_nan, dag14_mask, workers=workers)
        w_lin = float(bundle_meta.get("tier1_blend_w_lin", 0.55))
        t1_blend = np.full(len(u2_pool), np.nan, dtype=np.float64)
        for _, g in u2_pool.groupby("q", sort=False):
            ix = g.index.to_numpy(np.int64)
            t_ix = ix[dag14_mask[ix]]
            if not len(t_ix):
                continue
            zl = V101R._z_rob(t1_lin_sc[t_ix], 0.25)
            t1_blend[t_ix] = (w_lin * zl + (1.0 - w_lin) * V101R._z_rob(t1_lgb_sc[t_ix], 0.25)) if t1_lgb_sc is not None else zl
        rec["tier1"] = {"key": "tier1_nosp_lin", "has_lgb": t1_lgb_sc is not None, "missing_cols": t1_miss, "dag14_rows": int(dag14_mask.sum())}

        # Stitch Tier-1 above `t1a_stitched`, then apply Bet 4a/4b post-stitch `repair_t1_rescue_qmap` BEFORE Tier-2 residual!
        st_t1_nosp = V17R._stitch_tier_scores_rt(u2_pool, t1_blend, t1a_stitched, dag14_mask)
        if bool(cfg.get("use_v19_rescue_qmap", True)):
            s1_ok_mask = np.isfinite(orig_pred_arr)
            st_pre = st_t1_nosp.copy()
            st_t1_nosp = VQM19.repair_t1_rescue_qmap(
                st_t1_nosp, t1a_stitched, dag14_mask, s1_ok_mask, lc0_by_q, q_slices_u2,
                delta_sd=float(cfg.get("v19_rescue_delta_sd", 0.50)),
                gate_lc0=float(cfg.get("v19_rescue_gate_lc0", 0.80)),
            )
            n_lifted = int((dag14_mask & (~s1_ok_mask) & (st_t1_nosp > st_pre + 1e-12)).sum())
            rec["v19_rescue_qmap"] = {
                "status": "applied",
                "delta_sd": float(cfg.get("v19_rescue_delta_sd", 0.50)),
                "gate_lc0": float(cfg.get("v19_rescue_gate_lc0", 0.80)),
                "lifted_rows": n_lifted,
            }
        else:
            rec["v19_rescue_qmap"] = {"status": "disabled"}

        t2_info = bundle_meta[str(cfg["tier2_key"])]
        v21_zp_sc = V101R._stitch_and_apply_tier2(u2_pool, st_t1_nosp, t1a_stitched, dag14_mask, dag14_mask, t2_info)

        if bool(cfg.get("settf_enabled", True)):
            st_ckpts = sorted(settf_dir.glob("settf_v2*_f*_s*.pt")) or sorted(settf_dir.glob("settf_v1*_f*_s*.pt"))
            assert len(st_ckpts) == 12, f"Expected 12 SetTF ckpts in {settf_dir}, got {len(st_ckpts)}"
            st_mode = str(cfg.get("settf_bag_mode", "fast24"))
            use_dag_pure = (st_mode == "dag14") or (int(cfg.get("settf_bag_k", 24)) <= k_dag)
            if use_dag_pure:
                bag_mask_st = dag14_mask
                u2_pool_st = u2_pool
                n_masked_1b = 0
            else:
                bag_mask_st = fast24_mask
                mask_cols_1b = tuple(cfg.get("settf_tier1b_mask_cols") or TIER1B_DAG14_EXPERTS)
                u2_pool_st = u2_pool.copy()
                non_dag_m = ~dag14_mask
                for c_1b in mask_cols_1b:
                    if c_1b in u2_pool_st.columns:
                        arr_1b = u2_pool_st[c_1b].to_numpy(np.float64).copy()
                        arr_1b[non_dag_m] = np.nan
                        u2_pool_st[c_1b] = arr_1b
                n_masked_1b = len(mask_cols_1b)
            final_u2_sc, rec["settf_v21"] = VQM19.apply_settf_v19(
                u2_pool=u2_pool_st, t1_blend=v21_zp_sc, v19_zp_sc=v21_zp_sc, orig_pred_arr=orig_pred_arr,
                bag_mask=bag_mask_st, lc0_by_q=lc0_by_q, ckpts=st_ckpts,
                w_settf=float(cfg["settf_w"]), alpha_orig=float(cfg["settf_alpha"]),
                gate_lc0=float(cfg["settf_gate_lc0"]), bag_k=int(cfg["settf_bag_k"]),
                use_qmap_orig=bool(cfg.get("use_v19_qmap_orig", True)),
                workers=workers, dev=str(dev),
            )
            rec["settf_v21"]["bag_mode"] = f"dag{k_dag}" if use_dag_pure else "fast24"
            rec["settf_v21"]["tier1b_masked_outside_dag"] = int(n_masked_1b)
            assert rec["settf_v21"].get("missing_experts") == [], f"SetTF-v21 missing experts: {rec['settf_v21']}"
            if not use_dag_pure:
                del u2_pool_st
        else:
            if bool(cfg.get("use_v19_qmap_orig", True)):
                final_u2_sc = VQM19.blend_per_query_qmap(
                    orig_pred_arr, v21_zp_sc, float(cfg["dual_anchor_alpha"]), q_slices_u2, top_mask=fast24_mask,
                )
            else:
                final_u2_sc = V15R._dual_anchor_blend_v15(
                    u2_pool, orig_pred_arr, v21_zp_sc, float(cfg["dual_anchor_alpha"]), fast24_mask,
                    rescue_use_b=bool(cfg.get("rescue_use_b", True)),
                )
        u2_pool["v19_sc"] = final_u2_sc

        n_lc_resc = 0
        for qi_u, gu in u2_pool.groupby("q", sort=False):
            qi_i = int(qi_u)
            ix = gu.index.to_numpy(np.int64)
            if pc0_by_q.get(qi_i, 0) == 0 and qi_i in lc_hits:
                h_cos, _, h_tk = lc_hits[qi_i]
                if h_cos >= 0.86 and h_tk:
                    mi = np.flatnonzero(gu["t14"].astype(str).to_numpy() == str(h_tk))
                    if len(mi):
                        m0 = int(ix[mi[0]])
                        cur_s = np.sort(u2_pool.loc[ix, "v19_sc"].to_numpy(np.float64))[::-1]
                        if h_cos >= 0.96:
                            u2_pool.at[m0, "v19_sc"] = float(cur_s[0]) + 1.0; n_lc_resc += 1
                        elif lc0_by_q.get(qi_i, 0.0) < 0.85 and len(cur_s) >= 2 and u2_pool.at[m0, "v19_sc"] < cur_s[1]:
                            u2_pool.at[m0, "v19_sc"] = 0.5 * (float(cur_s[0]) + float(cur_s[1])); n_lc_resc += 1
        rec["lc_hits_rescued"] = int(n_lc_resc)

        # 8. Rank Novel C3 Candidates with `c3_rerank_v20` (`58f` incl. `pd2_5ce` + `BASE_4comp` 2-Regime `K_c3=20`!)
        c3_ranked_by_q: dict[int, list[dict]] = {}
        if len(c3_pool_v11):
            c3_df = c3_pool_v11.copy().reset_index(drop=True)
            c3_keys = list(zip(c3_df["q"].to_numpy(np.int64), c3_df["can"].astype(str)))
            c3_df["gliso_avg"] = [gliso_maps["gliso_avg"].get(k, np.nan) for k in c3_keys]
            c3_df["gliso_diag_idf"] = [c3_gliso_diag_idf.get(k, gliso_maps["gliso_diag_idf"].get(k, np.nan)) for k in c3_keys]
            c3_df["gliso_subf_ll"] = [c3_gliso_subf_ll.get(k, np.nan) for k in c3_keys]
            c3_df["isocl_avg"] = [dag_maps["isocl_ex4_avg"].get(k, np.nan) for k in c3_keys]
            c3_df["isocl_diag_idf"] = [c3_isocl_diag_idf.get(k, dag_maps["isocl_diag_idf"].get(k, np.nan)) for k in c3_keys]
            c3_df["isocl_subf_ll"] = [c3_isocl_subf_ll.get(k, np.nan) for k in c3_keys]
            c3_df["pd2_cos"] = [c3_pd2_maps["pd2_cos"].get(k, np.nan) for k in c3_keys]
            c3_df["pd2_ent"] = [c3_pd2_maps["pd2_ent"].get(k, np.nan) for k in c3_keys]
            c3_df["pd2_avg"] = [c3_pd2_maps["pd2_avg"].get(k, np.nan) for k in c3_keys]
            c3_df["pd2_diag_idf"] = [c3_pd2_maps["pd2_diag_idf"].get(k, np.nan) for k in c3_keys]
            c3_df["pd2_subf_ll"] = [c3_pd2_maps["pd2_subf_ll"].get(k, np.nan) for k in c3_keys]
            c3_df["sf3_full_logit"] = [sf3_c3_maps["sf3_logit"].get(k, np.nan) for k in c3_keys]
            c3_df["sf3_full_unexpl"] = [sf3_c3_maps["sf3_unexpl"].get(k, np.nan) for k in c3_keys]

            q_is_H = V21C3.compute_is_regime_H_by_q(raw_scans_by_q, q_mass_L, mass_cut=650.0)
            c3_present = {"gliso_v10", "isocl_v2", "pd2", "s2m_pmi_v3", "s2mv4_pmi", "dreams_msalign", "dreams_graphalign_v2", "subformduel_v3"}
            c3_regime_key = f"k{int(cfg.get('c3_sim_topk', C3_SIM_TOPK))}"
            c3_df, rec["c3_rerank_v21"] = V21C3.c3_v20_rerank(
                c3_df, c3_rr_dir, q_is_H=q_is_H, present=c3_present,
                regime=c3_regime_key, fast_col="c3_fast48_sel", workers=workers, dev="cpu",
            )
            rec["c3_rerank_mode"] = rec["c3_rerank_v21"]["blend_mode"]

            c3_keep_n = max(16, int(cfg.get("c3_sim_topk", C3_SIM_TOPK)))
            for qi_c, gc_df in c3_df.groupby("q", sort=False):
                gc_s = gc_df.sort_values("c3_score", ascending=False, kind="mergesort")
                rows_c = []
                for rr in gc_s.head(c3_keep_n).itertuples(index=False):
                    cs_c = str(rr.can)
                    kqc_c = (int(qi_c), cs_c)
                    rows_c.append({
                        "can": cs_c,
                        "taut14": str(rr.taut14),
                        "score": float(rr.c3_score),
                        "gliso_avg": float(getattr(rr, "gliso_avg", float("nan"))),
                        "isocl_avg": float(getattr(rr, "isocl_avg", float("nan"))),
                        "dga4_xattn": float(getattr(rr, "dga2_xattn", float("nan"))),
                        "dga4_cos": float(getattr(rr, "dga2_cos", float("nan"))),
                        "dms_xattn": float(getattr(rr, "dms_xattn", float("nan"))),
                        "dms_cos": float(getattr(rr, "dms_cos", float("nan"))),
                        "s2mv6_ll_len": float(getattr(rr, "s2mv4_ll_len", float("nan"))),
                        "sc4_cos": float(getattr(rr, "sc4_cos", float("nan"))),
                        "fms8_tani": float(getattr(rr, "fms7_tani", float("nan"))),
                        "sf3_logit": float(getattr(rr, "sf3_full_logit", float("nan"))),
                        "pd2_avg": float(getattr(rr, "pd2_avg", float("nan"))),
                        "ss8_phys_j_logit": ss8_phys_j_logit_map.get(kqc_c, ss8_j_logit_map.get(kqc_c, float("nan"))),
                        "fm_v10_top1": float(getattr(rr, "fm_v10_top1", 0.0)),
                        "n_ch_clean": float(getattr(rr, "n_ch_clean", 0.0)),
                        "in_lip": float(getattr(rr, "in_lip", 0.0)),
                        "is_c3": True,
                    })
                c3_ranked_by_q[int(qi_c)] = rows_c

        # 9. Exact RDKit `2026.03.3` `taut14` dedup + **`JointTier-v20` (`SYM_12_CHANNELS` + Surgical A!)**
        t_ex = time.time()
        u2_by_q = {int(q): g.sort_values("v19_sc", ascending=False, na_position="last", kind="stable") for q, g in u2_pool.groupby("q", sort=False)}
        top_smis = []
        for qi in nonlib_qs:
            if qi in u2_by_q:
                top_smis.extend(u2_by_q[qi].head(FINAL_EXACT_TOPK)["can"].astype(str).tolist())
            if qi in c3_ranked_by_q:
                top_smis.extend(x["can"] for x in c3_ranked_by_q[qi][:12])
        uniq_top = sorted(set(top_smis))
        K_mod_r = L.get("K")
        v20_tcache = getattr(K_mod_r, "_V13_TAUT14_CACHE", None) if K_mod_r is not None else None
        if v20_tcache is None:
            v20_tcache = {}
            if K_mod_r is not None:
                K_mod_r._V13_TAUT14_CACHE = v20_tcache
        ex_map: dict[str, tuple[str, str, str]] = {}
        miss_smis: list[str] = []
        for s_t in uniq_top:
            hit = v20_tcache.get(s_t) or E10._TAUT_EXACT_CACHE.get(s_t)
            if hit is not None and hit[1]:
                ex_map[s_t] = (s_t, str(hit[0]), str(hit[1]))
                v20_tcache[s_t] = (str(hit[0]), str(hit[1]))
            else:
                miss_smis.append(s_t)
        n_cache_hits = len(ex_map)
        if miss_smis:
            new_ex = V11A.canon_exact_default_batch(miss_smis, workers=workers, chunk_size=24)
            ex_map.update(new_ex)
            for s_in, (can_s, ik14_s, tk_s) in new_ex.items():
                if tk_s:
                    tup = (str(ik14_s), str(tk_s))
                    v20_tcache[s_in] = tup
                    E10._TAUT_EXACT_CACHE[s_in] = tup
                    if can_s:
                        v20_tcache[str(can_s)] = tup
                        E10._TAUT_EXACT_CACHE[str(can_s)] = tup
        disk_taut_cache = {}
        for s_in, (can_s, ik14_s, tk_s) in ex_map.items():
            if tk_s:
                disk_taut_cache[s_in] = [str(ik14_s), str(tk_s)]
                if can_s:
                    disk_taut_cache[str(can_s)] = [str(ik14_s), str(tk_s)]
        (Path(out) / "v21_exact_taut14_cache.json").write_text(json.dumps(disk_taut_cache))
        rec["exact_final_taut14"] = {
            "uniq_smis": len(ex_map), "cache_hits": int(n_cache_hits),
            "cache_misses": int(len(miss_smis)), "s": round(time.time() - t_ex, 1),
        }

        c3_tot = {"r1": 0, "r1_guard_a": 0, "r1_guard_b": 0, "r2": 0, "r3_10": 0, "r11_25": 0}
        jt_n_sym_ch: list[int] = []
        forbid_r2_on_r1 = bool(cfg.get("forbid_r2_on_r1", True))
        new_score_rows = []
        m2_out = m2.copy()
        m2_out["pred"] = m2_out["orig_pred"].to_numpy(np.float64)
        nl_mask_m2 = m2_out["q"].isin(nonlib_qs).to_numpy(bool)
        if nl_mask_m2.any():
            m2_out.loc[nl_mask_m2, "pred"] = -1000.0 + np.clip(np.nan_to_num(m2_out.loc[nl_mask_m2, "orig_pred"].to_numpy(np.float64), nan=-50.0), -100.0, 100.0) * 1e-3

        q_can_to_idx = {}
        for idx_m, (qm, cm) in enumerate(zip(m2_out["q"].to_numpy(np.int64), m2_out["can"].astype(str))):
            if qm not in lib_locked_map or not lib_locked_map[qm]:
                q_can_to_idx.setdefault((int(qm), cm), idx_m)

        for qi in nonlib_qs:
            gu = u2_by_q.get(qi)
            if gu is None or not len(gu):
                continue
            u2_items = []
            for rr in gu.head(FINAL_EXACT_TOPK).itertuples(index=False):
                cs = str(rr.can)
                tk = ex_map.get(cs, ("", "", ""))[2] or str(rr.t14)
                kqc = (qi, cs)
                u2_items.append({
                    "can": cs,
                    "taut14": tk,
                    "score": float(rr.v19_sc),
                    "gliso_avg": gliso_maps["gliso_avg"].get(kqc, gl3_avg_m.get(kqc, float("nan"))),
                    "isocl_avg": dag_maps["isocl_ex4_avg"].get(kqc, float("nan")),
                    "dga4_xattn": dga5_u2_maps["dga4_xattn"].get(kqc, float("nan")),
                    "dga4_cos": dga5_u2_maps["dga4_cos"].get(kqc, float("nan")),
                    "dms_xattn": dms2_u2_maps["dms_xattn"].get(kqc, float("nan")),
                    "dms_cos": dms2_u2_maps["dms_cos"].get(kqc, float("nan")),
                    "s2mv6_ll_len": s2v5_u2_lll_m.get(kqc, float("nan")),
                    "sc4_cos": sc4_maps["sc4_cos"].get(kqc, float("nan")),
                    "fms8_tani": fms7_maps["fms7_tani"].get(kqc, float("nan")),
                    "sf3_logit": sf3_maps["sf3_logit"].get(kqc, float("nan")),
                    # Polish P3 (`#R334`): STRICTLY NO-CAL `pd2_nc_avg` on U2 + `ss8_phys_j_logit`!
                    "pd2_nc_avg": dag_maps["pd2_nc_avg"].get(kqc, float("nan")),
                    "ss8_phys_j_logit": ss8_phys_j_logit_map.get(kqc, ss8_j_logit_map.get(kqc, float("nan"))),
                    "is_c3": False,
                })
            c3_items = [{**it, "taut14": ex_map.get(it["can"], ("", "", ""))[2] or it["taut14"]} for it in c3_ranked_by_q.get(qi, [])]

            p_nu2 = float(joint_p_not_u2.get(qi, 0.25))
            dga_lo = float(dga5_open_lo.get(qi, float("nan"))) if isinstance(dga5_open_lo, dict) else float("nan")
            dms_lo = float(dms2_open_lo.get(qi, float("nan"))) if isinstance(dms2_open_lo, dict) else float("nan")
            s8_olo = float(ss8_u2_open_lo.get(qi, float("nan"))) if isinstance(ss8_u2_open_lo, dict) else float("nan")
            fm1_s = q_fm1_str_L.get(qi, "")
            p_fm1 = float(q_fm1_prob_L.get(qi, 0.0))
            u2_top16_cans = [it["can"] for it in u2_items[:16]]
            for cs_u in u2_top16_cans:
                if cs_u not in _fm_cache:
                    _mu = Chem.MolFromSmiles(cs_u)
                    _fm_cache[cs_u] = re.sub(r"[+-]\d*$", "", rdMolDescriptors.CalcMolFormula(_mu)) if _mu is not None else ""
            u2_has_fm1 = bool(fm1_s and any(_fm_cache.get(cs_u, "") == fm1_s for cs_u in u2_top16_cans))

            top25, st_q = V19JT.interleave_u2_and_c3_v19(
                u2_items=u2_items, c3_items=c3_items, lc0=float(lc0_by_q.get(qi, 0.0)),
                joint_p_not_u2=p_nu2, dga4_open_lo=dga_lo, dms2_open_lo=dms_lo,
                p_fm1=p_fm1, u2_duel16_has_fm1=u2_has_fm1,
                bundle=jt_bundle, pi_c3=float(cfg.get("pi_c3", 0.26)),
                k_out=25, lock_r1_u2=bool(cfg.get("c3_lock_rank1_u2", False)),
                forbid_r2_on_r1=forbid_r2_on_r1, ss8_u2_open_lo=s8_olo,
            )
            for kk in c3_tot:
                c3_tot[kk] += st_q[kk]
            if st_q.get("n_sym_ch", 0) > 0:
                jt_n_sym_ch.append(int(st_q["n_sym_ch"]))
            for r_i, it in enumerate(top25):
                sc_val = 100.0 - float(r_i)
                kqc = (qi, it["can"])
                if kqc in q_can_to_idx:
                    m2_out.at[q_can_to_idx[kqc], "pred"] = sc_val
                    m2_out.at[q_can_to_idx[kqc], "t14"] = it["taut14"]
                else:
                    row_d = {col: np.nan for col in base_cols}
                    row_d["q"] = qi; row_d["can"] = it["can"]; row_d["t14"] = it["taut14"]; row_d["pred"] = sc_val; row_d["orig_pred"] = np.nan
                    row_d["in_u2"] = 0.0 if it["is_c3"] else 1.0; row_d["is_cat"] = 0.0 if it["is_c3"] else 1.0; row_d["is_gen"] = 1.0 if it["is_c3"] else 0.0
                    row_d["stepb_new"] = False; row_d["is_fret"] = False
                    new_score_rows.append(row_d)

        if new_score_rows:
            m2_out = pd.concat([m2_out, pd.DataFrame(new_score_rows)[m2_out.columns]], ignore_index=True)
        m2_out["q"] = m2_out["q"].astype(np.int64)
        m2_out["stepb_new"] = m2_out["stepb_new"].fillna(False).astype(bool)
        m2_out["is_fret"] = m2_out["is_fret"].fillna(False).astype(bool)
        m2_out["can"] = m2_out["can"].fillna("").astype(str)
        m2_out["t14"] = m2_out["t14"].fillna("").astype(str)
        m2_out = m2_out.drop(columns=["orig_pred"], errors="ignore")
        m2_out = m2_out.sort_values(["q", "pred"], ascending=[True, False], kind="mergesort").reset_index(drop=True)

        pk = VPD.release_cuda("final", vram_lim)
        rec["joint_tier_v21"] = {
            "status": "applied",
            "forbid_r2_on_r1": forbid_r2_on_r1,
            "lock_r1_u2": bool(cfg.get("c3_lock_rank1_u2", False)),
            "n_sym_channels": len(jt_bundle.get("sym_channels", V19JT.SYM_12_CHANNELS)),
            "jq_col": jq_col_use,
            "queries_compared": len(jt_n_sym_ch),
            "mean_sym_ch_finite": round(float(np.mean(jt_n_sym_ch)), 2) if jt_n_sym_ch else 0.0,
        }
        rec["c3_alloc"] = c3_tot
        rec["rows_added"] = int(len(new_score_rows))
        rec["rows_out"] = int(len(m2_out))
        rec["gpu_peak_alloc_gb"] = pk["alloc_gb"]
        rec["gpu_peak_reserved_gb"] = pk["reserved_gb"]
        rec["total_s"] = round(time.time() - t0, 1)
        rec["status"] = "applied"
        (Path(out) / "v21_report.json").write_text(json.dumps(rec, indent=2) + "\n")
        return m2_out
    except BaseException as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-4000:]
        rec["total_s"] = round(time.time() - t0, 1)
        pk = VPD.vram_stats()
        rec["gpu_peak_alloc_gb"] = pk["alloc_gb"]; rec["gpu_peak_reserved_gb"] = pk["reserved_gb"]
        (Path(out) / "v21_report.json").write_text(json.dumps(rec, indent=2) + "\n")
        raise
    finally:
        if barrier is not None:
            barrier.cleanup()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def v21_t4_selftest() -> dict:
    """Fast isolated-PYTHONPATH import & Wave-16 pure-runtime self-test."""
    import importlib
    mods = (
        "frontier_c3_rt", "isofrnet_v2_rt", "speccand_v2_rt", "specgine_dag_rt",
        "cemix_ot", "specset_arbitrator", "specset_v2_triphys", "glacier_isocl_v10",
        "iceberg_isocl_v10", "specset_v5", "specset_v6", "specset_v7", "subformduel_v3",
        "dualfp_net", "formulams_v7_np", "biodeconv", "biodeconv_v2", "biodeconv_v3",
        "speccand_v3_np", "speccand_v4_np",
        "dreams_graphalign_v2", "dreams_graphalign_v3", "dreams_graphalign_v4",
        "dreams_msalign", "dreams_msalign_v2", "dreams_crossenc_v1",
        "aglycone_atlas_v11", "lipid_comb_v1", "formula_v10", "formula_v11",
        "v66ag_isohop", "v11b_models_rt", "v11b_c3_rt", "v12_models_rt",
        "v14_models_rt", "v14_c3_rt",
        "v15_formula_rt", "v15_lipid_rt", "v15_models_rt", "v15_c3_rt",
        "v15_specset_rt", "v15_settf_rt", "v15_deep_u2_rt", "v15_joint_tier_rt", "v15_round",
        "v16_formula_rt", "v16_models_rt", "v16_c3_rt", "v16_joint_tier_rt",
        "v17_models_rt", "v17_c3_rt", "v17_round",
        "v18_formula_rt", "v18_lipid_rt", "v18_models_rt", "v18_c3_rt", "v18_joint_tier_rt",
        "v19_specset_rt", "v19_bd3_rt", "v19_qmap_rt", "v19_c3_rt", "v19_joint_tier_rt",
        "v20_c3_rt", "v21_c3_rt", "v21_rt", "v21_round",
        "fm.formulams", "fm.peak_ann", "fm.fastfrag",
    )
    for m in mods:
        importlib.import_module(m)
    import v66ag_isohop as V66
    assert int(V66.MAX_HEAVY_ATOMS) == 115 and float(V66.MAX_MASS) == 1600.0
    return {
        "imports_ok": True,
        "n_mods": len(mods),
        "specset_v8": VSS19.self_test(),
        "bd3_v51": VBD19.self_test(),
        "qmap_v19": VQM19.self_test(),
        "c3_v21": V21C3.self_test(),
        "lipid_v4": VLIP18.self_test(),
        "joint_tier_v19": V19JT.self_test(),
    }


def run_save_probe12(src_test_pq: Path, in_dir: Path, out_dir: Path) -> dict:
    """Replicate public sample `test.parquet` to 12 unique `molecule_id`s and run REAL Stage-2 `v21_round` on T4!"""
    import pyarrow.parquet as pq
    t0 = time.time()
    df = pq.read_table(src_test_pq).to_pandas()
    mids = sorted(df["molecule_id"].astype(str).unique().tolist())
    parts, new_mids = [], []
    for k in range(12):
        sub = df[df["molecule_id"].astype(str) == mids[k % len(mids)]].copy()
        nm = f"probe12_{k:02d}"
        sub["molecule_id"] = nm
        parts.append(sub); new_mids.append(nm)
    pd.concat(parts, ignore_index=True).to_parquet(in_dir / "test.parquet", index=False)
    pd.DataFrame({"molecule_id": new_mids, "smiles": ["CCO"] * 12}).to_csv(in_dir / "sample_submission.csv", index=False)

    cmd_p = Path("/kaggle/working/cache_probe_command.json")
    argv = list(json.loads(cmd_p.read_text())["argv"])
    for i, tok in enumerate(argv):
        if tok == "--input" and i + 1 < len(argv):
            argv[i + 1] = str(in_dir)
        elif tok == "--out" and i + 1 < len(argv):
            argv[i + 1] = str(out_dir)
    env_p12 = os.environ.copy()
    env_p12.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    env_p12["CASMI_V21_FORCE_UNLOCK_PROBE12"] = "1"
    subprocess.run(argv, env=env_p12, check=True)
    vr = json.loads((out_dir / "stage2/v21_report.json").read_text())
    sb = json.loads((out_dir / "stage2/stepb_report.json").read_text())
    kr = json.loads((out_dir / "kaggle_report.json").read_text())
    s2r = json.loads((out_dir / "stage2/stage2_report.json").read_text()) if (out_dir / "stage2/stage2_report.json").is_file() else {}
    fin_s = float(s2r.get("stages", {}).get("finalize", {}).get("s", -1.0))
    sub_root_p = out_dir / "submission.csv"
    sub_s2_p = out_dir / "stage2/submission.csv"
    sha_match = (
        sub_root_p.is_file() and sub_s2_p.is_file()
        and hashlib.sha256(sub_root_p.read_bytes()).hexdigest() == hashlib.sha256(sub_s2_p.read_bytes()).hexdigest()
    )
    sub_df = pd.read_csv(sub_root_p)
    pk_res = float(vr.get("gpu_peak_reserved_gb", 0.0))
    st21 = vr.get("settf_v21", {})
    t1a_r = vr.get("tier1a_fast24_v21", {})
    dp14 = vr.get("u2_deep_v14", {})
    dga5 = vr.get("dreams_graphalign_v5", {})
    dms2 = vr.get("dreams_msalign_v2", {})
    ss_rep = vr.get("specset_v75_v80", {})
    ok = (
        kr.get("used") == "stage2"
        and sha_match
        and sb.get("status") == "applied"
        and vr.get("status") == "applied"
        and int(vr.get("stage_skips", 999)) == 0
        and int(vr.get("nonlib_queries", 0)) >= 12
        and dp14.get("status") == "applied"
        and bool(dp14.get("bio_index_loaded", False))
        and vr.get("tier0_v21", {}).get("status") == "applied"
        and t1a_r.get("status") == "applied"
        and (t1a_r.get("stage_b_qmap") is False)
        and (t1a_r.get("stage_b_rescue_use_b") is False)
        and int(t1a_r.get("k_dag", 0)) == 14
        and st21.get("missing_experts") == []
        and dga5.get("status") == "applied"
        and dms2.get("status") == "applied"
        and ss_rep.get("status") == "applied"
        and bool(ss_rep.get("ss7_sparc_zero"))
        and int(ss_rep.get("ss8_models", 0)) >= 4
        and vr.get("bd3_v51_exact_form", {}).get("status") == "applied"
        and vr.get("pre_ranker_v20_dms_dga", {}).get("status") == "applied"
        and vr.get("c3_pd2_5ce", {}).get("status") == "applied"
        and vr.get("lipid_comb_v4", {}).get("status") == "applied"
        and vr.get("dreams_isofrnet_v3", {}).get("status") == "applied"
        and vr.get("subformduel_v35", {}).get("status") == "applied"
        and vr.get("formula_v12", {}).get("status") == "applied"
        and bool(vr.get("formula_v12", {}).get("sc2_precomputed_w13a"))
        and bool(vr.get("speccand_v2", {}).get("used_precomputed_w13a"))
        and vr.get("joint_tier_v21", {}).get("status") == "applied"
        and pk_res < VRAM_LIMIT_GB
        and len(sub_df) == 12
        and all(len(str(x).split(";")) == 25 for x in sub_df["smiles"])
    )
    return {
        "ok": bool(ok), "used": kr.get("used"), "sub_sha_match": bool(sha_match),
        "queries": 12, "nonlib_queries": vr.get("nonlib_queries"),
        "stepb_status": sb.get("status"), "v21_status": vr.get("status"),
        "stage_skips": vr.get("stage_skips"), "finalize_s": fin_s,
        "tier1a_fast24_v21": t1a_r,
        "specset_v75_v80": ss_rep,
        "bd3_v51_status": vr.get("bd3_v51_exact_form", {}).get("status"),
        "pre_ranker_v20_dms_dga_status": vr.get("pre_ranker_v20_dms_dga", {}).get("status"),
        "c3_pd2_5ce_rows": vr.get("c3_pd2_5ce", {}).get("rows_avg"),
        "settf_v21_missing": st21.get("missing_experts"),
        "settf_v21_mode": st21.get("bag_mode"),
        "dga5_models": dga5.get("models"), "dms2_models": dms2.get("models"),
        "own_pd_isocl_cemix_seq": vr.get("own_pd_isocl_cemix_seq"),
        "joint_tier_v21": vr.get("joint_tier_v21"),
        "c3_rerank_mode": vr.get("c3_rerank_mode"),
        "gpu_peak_alloc_gb": vr.get("gpu_peak_alloc_gb"),
        "gpu_peak_reserved_gb": pk_res, "elapsed_s": round(time.time() - t0, 1),
    }
