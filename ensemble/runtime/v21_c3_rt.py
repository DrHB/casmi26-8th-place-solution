"""CASMI 2026 Wave-16 (`v21-hybrid`) Class-3 Pure-Runtime Module (`v21_c3_rt.py`).

100% Kaggle-safe (ZERO `experiments.*` / `fm.paths` imports!).
Evolves `v20_c3_rt` for Surgical `v21-hybrid` (`#1579`):
  1. **100% Live-Proven `v20`-C3 (`0.045`) Stage-1 (`eval_pre_ranker_v20_stage1`):**
     Full-pool `DMS-v2_ens3 + DGA-v5_ens3` Stage-1 rescue (`pre_ranker_v20_dms_dga.json`, monotone `w >= 0`
     over `["pre_score_v15", "dms_cos", "dga2_xattn"]`, `k_fast=48`) with exact `#R355` per-column lower z-clip
     `z_lo = float(cfg.get("z_clip_lo_by_col", {}).get(c, -z_cl))` (`{"dga2_xattn": 0.0}`).
  2. **Decoupled U2 (`1m` bit-exact `v19`) vs C3 (`2m` live-proven `v20`) PathDAG-v2 (`score_own_pd_isocl_cemix_seq_v21`):**
     - Pass-1 U2 `pd2` and Pass-2 U2 `pd_by_sa` / `pd_comb_by_sa` run `pd_paths[:n_u2_pd2_models]` (`1` model =
       100% bit-exact `v19` `0.505` for U2 `cemix_*`, `pd2_*`, and `SpecSet v7.5 / v8.0`!).
     - Dedicated C3 `2nd` `pd2` model (`pd_paths[n_u2_pd2_models:n_c3_pd2_models]`) runs ONLY on C3-only 5-CE jobs
       (0.0s extra `own_graphs` prep!) and merges with model 0's unstripped `pd_comb_by_sa` via `VPD.US.G.combine`
       into `cache_5ce["c3_pd_comb_by_sa"]` for `extract_c3_pd2_5ce_from_cache_v21`!
  3. **Live-Proven `v20`-C3 (`0.045`) Stage-2 (`c3_v20_rerank`):**
     Resolves `c3_rerank_v20_cfg.json` (`k20` primary regime, `58f` `BASE_4comp` `Blend+LR+LGB+SetTF-C3`,
     `pre_score_v20_dms_dga` fallback chain, `use_bag_heads=False`, `diso3_on_c3=False`).
"""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import v11_c3_rt as V11A
import v14_c3_rt as V14C3
import v19_c3_rt as V19C3

# Re-export verified `v19_c3_rt` helpers cleanly
MAX_HEAVY_V16 = V19C3.MAX_HEAVY_V16
MAX_MASS_V16 = V19C3.MAX_MASS_V16
CES_5_PD2 = V19C3.CES_5_PD2
VRAM_LIMIT_GB = V19C3.VRAM_LIMIT_GB
C3_V20_RUNTIME_ALIASES = V19C3.C3_V19_RUNTIME_ALIASES

patch_v20_c3_generators = V19C3.patch_v19_c3_generators
patch_v19_c3_generators = V19C3.patch_v19_c3_generators
patch_v18_c3_generators = V19C3.patch_v19_c3_generators
build_v66_specs_v16 = V19C3.build_v66_specs_v16
build_v14_overlays = V19C3.build_v14_overlays
run_s2mv6_or_v13_denovo_v16_rt = V19C3.run_s2mv6_or_v13_denovo_v16_rt
merge_extra_c3_channels_v15 = V19C3.merge_extra_c3_channels_v15
compute_is_regime_H_by_q = V19C3.compute_is_regime_H_by_q
eval_pre_ranker_v17_stage2 = V19C3.eval_pre_ranker_v17_stage2
extract_c3_pd2_5ce_from_cache = V19C3.extract_c3_pd2_5ce_from_cache
score_c3_pd2_5ce_standalone_rt = V19C3.score_c3_pd2_5ce_standalone_rt
score_c3_isocl_and_pd2_5ce_shared_rt = V19C3.score_c3_isocl_and_pd2_5ce_shared_rt
apply_settf_c3_v19 = V19C3.apply_settf_c3_v19
_resolve_raw_scan_pd_ad = V19C3._resolve_raw_scan_pd_ad
_run_single_dag_model_5ce_with_comb = V19C3._run_single_dag_model_5ce_with_comb
_z_bag_v19 = V19C3._z_bag_v19


# ===========================================================================
# 1. Bet C3-Final: Full-Pool `DMS+DGA` Stage-1 Pre-Ranker (`#R355` Parity!)
# ===========================================================================

def eval_pre_ranker_v20_stage1(
    df: pd.DataFrame,
    stage1_json: Path,
    k_fast: int = 48,
    fast_col: str = "c3_fast48_sel",
) -> tuple[pd.DataFrame, dict[int, list[str]], dict]:
    """Score monotone Stage-1 `pre_ranker_v20_dms_dga.json` (or `v19_dms`) across FULL C3 pool (`#R355` 1:1!)."""
    t0 = time.time()
    assert stage1_json.is_file(), f"Missing Stage-1 pre-ranker JSON: {stage1_json}"
    cfg = json.loads(stage1_json.read_text())
    fcols = [str(c) for c in cfg["fcols"]]
    coef = np.asarray(cfg["coef_mean"], dtype=np.float64)
    inter = float(cfg.get("intercept_mean", 0.0))
    z_fl = float(cfg.get("z_floor", 0.10))
    z_cl = float(cfg.get("z_clip", 5.0))
    z_lo_map = {str(k): float(v) for k, v in (cfg.get("z_clip_lo_by_col") or {}).items()}
    assert len(fcols) == len(coef), f"fcols/coef mismatch: {len(fcols)} vs {len(coef)}"
    assert (coef >= -1e-9).all(), f"Non-monotone negative weight in {stage1_json}!"

    df = df.copy()
    if "pre_score_v15" not in df.columns and "pre_ranker_v15" in df.columns:
        df["pre_score_v15"] = df["pre_ranker_v15"].to_numpy(np.float32)

    n = len(df)
    if n == 0:
        df["pre_score_v20_dms_dga"] = np.zeros(0, dtype=np.float32)
        df["pre_score_v19_dms"] = np.zeros(0, dtype=np.float32)
        df[fast_col] = np.zeros(0, dtype=np.int8)
        return df, {}, {
            "status": "empty",
            "version": str(cfg.get("version", "pre_ranker_v20_dms_dga")),
            "z_clip_lo_by_col": z_lo_map,
            "s": 0.0,
        }

    missing_cols = [c for c in fcols if c not in df.columns]
    q_ixs = {int(qv): g.index.to_numpy(np.int64) for qv, g in df.groupby("q", sort=False)}
    X = np.zeros((n, len(fcols)), dtype=np.float64)
    col_cov: dict[str, float] = {}
    for j, c in enumerate(fcols):
        v = df[c].to_numpy(np.float64) if c in df.columns else np.full(n, np.nan, dtype=np.float64)
        col_cov[c] = round(float(np.isfinite(v).mean()), 4)
        z_lo = float(z_lo_map.get(c, -z_cl))
        for ix in q_ixs.values():
            vv = v[ix]
            ok = np.isfinite(vv)
            if int(ok.sum()) >= 2:
                sd = max(float(np.std(vv[ok])), z_fl)
                X[ix[ok], j] = np.clip((vv[ok] - float(np.mean(vv[ok]))) / sd, z_lo, z_cl)

    s1_sc = (X @ coef) + inter
    df["pre_score_v20_dms_dga"] = s1_sc.astype(np.float32)
    df["pre_score_v19_dms"] = s1_sc.astype(np.float32)

    fast_sel = np.zeros(n, dtype=np.int8)
    fast_by_q: dict[int, list[str]] = {}
    cans_all = df["can"].astype(str).to_numpy()
    old_sel = df[fast_col].to_numpy(np.int8) if fast_col in df.columns else df["sim_sel"].to_numpy(np.int8)
    n_swapped = 0
    for qi, ix in q_ixs.items():
        ord_s = np.argsort(-np.where(np.isfinite(s1_sc[ix]), s1_sc[ix], -1e9), kind="mergesort")[: int(k_fast)]
        sel_ix = ix[ord_s]
        fast_sel[sel_ix] = 1
        n_swapped += int((old_sel[sel_ix] == 0).sum())
        fast_by_q[qi] = list(dict.fromkeys(cans_all[sel_ix].tolist()))
    df[fast_col] = fast_sel
    df["sim_sel"] = fast_sel

    rep = {
        "status": "applied",
        "version": str(cfg.get("version", "pre_ranker_v20_dms_dga")),
        "stage1_mode": str(cfg.get("stage1_mode", "listwise_dga_pos")),
        "n_fcols": len(fcols),
        "fcols": fcols,
        "z_clip_lo_by_col": z_lo_map,
        "missing_cols": missing_cols,
        "k_fast": int(k_fast),
        "pool_rows": int(n),
        "fast_rows": int(fast_sel.sum()),
        "rows_rescued_into_fast": int(n_swapped),
        "queries": len(fast_by_q),
        "min_col_cov": min(col_cov.values()) if col_cov else 0.0,
        "col_cov": col_cov,
        "s": round(time.time() - t0, 2),
    }
    return df, fast_by_q, rep


# ===========================================================================
# 2. Part-1 True Multi-Model 5-CE PathDAG (`n_pd2_models>=2`, `n_isocl_5ce>=2`)
# ===========================================================================

def _merge_n_clean(sp_list: list) -> tuple | None:
    """Equal-weight merge of `1..M` pre-cleaned `_clean_pow30` tuples `(bins, v1, v2, prec_frac)`."""
    valid = [sp for sp in sp_list if sp is not None]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    w = 1.0 / float(len(valid))
    pf = float(sum(float(sp[3]) for sp in valid)) * w
    b_parts, v_parts = [], []
    for sp in valid:
        if len(sp[0]) > 0:
            b_parts.append(sp[0])
            v_parts.append(w * sp[1])
    if not b_parts:
        return (np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32), pf)
    b_all = np.concatenate(b_parts)
    v_all = np.concatenate(v_parts)
    o = np.argsort(b_all, kind="mergesort")
    b_s, v_s = b_all[o], v_all[o]
    uniq, idx = np.unique(b_s, return_index=True)
    v_sum = np.add.reduceat(v_s, idx).astype(np.float64)
    v1 = (v_sum / max(float(v_sum.sum()), 1e-12)).astype(np.float32)
    v2 = (v_sum / max(float(np.linalg.norm(v_sum)), 1e-12)).astype(np.float32)
    return uniq, v1, v2, pf


def score_own_pd_isocl_cemix_seq_v21(
    u2_df: pd.DataFrame,
    c3_df: pd.DataFrame,
    pd_paths: list[Path],
    isocl_paths: list[Path],
    L: dict,
    out_dir: Path,
    clock,
    finalize_s: float,
    max_spec: int = 6,
    u2_cans_by_q: dict[int, list[str]] | None = None,
    c3_cans_by_q: dict[int, list[str]] | None = None,
    c3_pd_max: int = 20,
    n_u2_pd2_models: int = 1,
    n_c3_pd2_models: int = 2,
    n_isocl_5ce: int = 1,
    q_scans_v5: dict[int, list[dict]] | None = None,
    raw_scans_by_q: dict[int, list[dict]] | None = None,
    dag_budget: int = 80_000,
    dag_max_spec: int = 96,
    vram_limit_gb: float = VRAM_LIMIT_GB,
) -> tuple[dict, dict, dict]:
    """Wave-16 Hybrid Design-B Sequential Pass-1 + Pass-2:

    Keeps U2 Pass-1 `pd2` and Pass-2 `pd_by_sa` / `pd_comb_by_sa` strictly at `n_u2_pd2_models` (`1` = 100%
    bit-exact `v19` `0.505`!), while running `pd_paths[n_u2_pd2_models:n_c3_pd2_models]` on C3-only 5-CE jobs
    and merging with model 0 via `VPD.US.G.combine` into `cache_5ce["c3_pd_comb_by_sa"]` for `v20`-C3 (`0.045`)!
    """
    import v101_pathdag_rt as VPD
    from fm import chem

    t0 = time.time()
    maps = {
        k: {} for k in (
            "ownx_cal_avg", "ownx_nc_avg", "r1rep_cal_avg",
            "pd2_cal_avg", "pd2_nc_avg", "pd2_cal_ent_np", "pd2_nc_ent_np",
            "ownpd_cal_avg", "ownpd_nc_avg",
            "isocl_ex4_avg", "isocl_diag_idf", "isocl_nl_cos",
            "cemix_ent30", "cemix_diag_idf", "cemix_ot_diag_idf", "cemix_ot_hshift",
            "c3_cm_diag", "c3_cm_ot",
        )
    }
    cache_5ce = {"pd_by_sa": {}, "pd_comb_by_sa": {}, "c3_pd_comb_by_sa": {}, "ic_by_sa": {}}
    sel_union = pd.concat([u2_df[["q", "can"]], c3_df[["q", "can"]]], ignore_index=True).drop_duplicates(["q", "can"]).reset_index(drop=True)
    if not len(sel_union):
        return maps, cache_5ce, {"status": "empty", "design_b": True, "s": 0.0}

    n_u2_pd_use = min(max(1, int(n_u2_pd2_models)), len(pd_paths)) if pd_paths else 0
    n_c3_pd_use = min(max(n_u2_pd_use, int(n_c3_pd2_models)), len(pd_paths)) if pd_paths else 0
    u2_pd_paths = list(pd_paths[:n_u2_pd_use])
    c3_extra_pd_paths = list(pd_paths[n_u2_pd_use:n_c3_pd_use])

    S_cur, rows_cur, a = L["S"], L["rows"], L["a"]
    upg = Path(a.upgrade)
    vocab = json.loads((upg / "vocab.json").read_text())
    fs = VPD.US.OwnAdapter(upg, vocab, S_cur, "fp32")
    fs.model.cpu().eval()
    adds, inss = list(fs.adds), [str(x) for x in fs.cache.it["inss"]]
    valid_adds = set(adds)
    unk_ins_i = inss.index("unknown") if "unknown" in inss else 0
    conditions, _ = VPD.G4.conditions(S_cur, rows_cur, vocab, VPD.ce_list)

    q_cd = {}
    all_adds_set = set()
    for qi in sorted({int(q) for q in sel_union["q"].unique()}):
        rpos = rows_cur[qi][rows_cur[qi] >= 0]
        scd = VPD.prioritize_sim_conditions(conditions[qi], rpos, valid_adds, max_spec=max_spec)
        q_cd[qi] = scd
        for item, _ in scd:
            all_adds_set.add(str(item[0]))
        if raw_scans_by_q is not None:
            for s_d in raw_scans_by_q.get(qi, [])[:4]:
                ad_r = _resolve_raw_scan_pd_ad(s_d, adds, chem)
                if ad_r is not None:
                    all_adds_set.add(ad_r)
    if q_scans_v5 is not None:
        for scs_q in q_scans_v5.values():
            for sc5 in scs_q:
                pad5 = sc5.get("pd_ad")
                if pad5 and pad5 in valid_adds:
                    all_adds_set.add(str(pad5))

    all_adds = sorted(all_adds_set)
    u_smi = sorted(set(sel_union["can"].astype(str)))

    gdir = Path(out_dir) / "v21_ownpd_global"
    if gdir.exists():
        shutil.rmtree(gdir)
    gdir.mkdir(parents=True)
    t_prep = time.time()
    n_w = max(1, min(int(L.get("W", 4)), 4))
    with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn"), initializer=VPD.US.worker_init) as ex:
        info = VPD.US.own_graphs(u_smi, gdir, fs, ex, all_adds)
    prep_s = round(time.time() - t_prep, 1)
    mol = {s: i for i, s in enumerate(info["good"])}
    if not mol:
        shutil.rmtree(gdir, ignore_errors=True)
        return maps, cache_5ce, {"status": "no_good_mols", "design_b": True, "prep_s": prep_s, "s": round(time.time() - t0, 1)}

    fake = VPD.US.FakeCache(gdir, "fs_", {}, None)
    fake.d = gdir
    fake.formula_dir = Path(info["formula_dir"])
    fake.dag = {k: np.load(gdir / f"fs_kin{fs.a.dag_cap}{fs.a.dag_tag}_edge_{k}.npy", mmap_mode="r") for k in ("ptr", "src", "dst", "hops")}

    def _build_p1_jobs(df_sub: pd.DataFrame):
        jobs_l, keys_m = [], {}
        for q, g in df_sub.groupby("q", sort=False):
            qi = int(q)
            for s in set(g["can"].astype(str)):
                if s not in mol:
                    continue
                for (ad, ins, ces, _, pbin, _), rp in q_cd.get(qi, []):
                    if ad not in adds or ins not in inss:
                        continue
                    k = (s, ad, ins, tuple(ces))
                    if k not in keys_m:
                        keys_m[k] = len(jobs_l)
                        jobs_l.append((mol[s], adds.index(ad), inss.index(ins), ces, pbin, int(rp)))
        return jobs_l, keys_m

    def _make_p1_synth(jobs_l):
        nj = len(jobs_l)
        max_ce = max(len(x[3]) for x in jobs_l)
        ce_arr = np.zeros((nj, max_ce), np.float32)
        for i, x in enumerate(jobs_l):
            ce_arr[i, :len(x[3])] = x[3]
        base = {
            "adds": np.array(adds), "inss": np.array(inss),
            "add": np.array([x[1] for x in jobs_l], np.int64),
            "ins": np.array([x[2] for x in jobs_l], np.int64),
            "pbin": np.array([x[4] for x in jobs_l], np.int64),
            "row": np.array([x[5] for x in jobs_l], np.int64),
            "ce": ce_arr,
            "nce": np.array([len(x[3]) for x in jobs_l], np.int64),
        }
        syn = fs.synth(fake, base, np.arange(nj), np.array([x[0] for x in jobs_l], np.int64))
        eff_b_l = min(int(fs.budget), int(dag_budget))
        eff_ms_l = min(int(fs.max_spec), int(dag_max_spec))
        bl = VPD.GT.bucket_batches(syn.it["natoms"], syn.it["nce"], np.arange(nj), eff_b_l, eff_ms_l, np.random.default_rng(0))
        return syn, bl, eff_b_l, eff_ms_l

    try:
        amp_dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        t_p1 = time.time()

        # ---- PASS 1: U2-only `own` + `pd2` (`len(pd_paths)`); Union U2+C3 `isocl` (`len(isocl_paths)`) ----
        u2_jobs, u2_keys = _build_p1_jobs(u2_df)
        n_u2 = len(u2_jobs)
        own_nc_p = own_cal_p = pd_nc_p = pd_cal_p = None
        eff_b = min(int(fs.budget), int(dag_budget))
        eff_ms = min(int(fs.max_spec), int(dag_max_spec))
        if n_u2 > 0:
            syn_u2, bl_u2, eff_b, eff_ms = _make_p1_synth(u2_jobs)
            r1_mod = fs.model.cuda().eval()
            own_nc_p, own_cal_p = VPD._run_single_dag_model_pass1(r1_mod, syn_u2, bl_u2, fs, amp_dt, is_pathdag=False, apply_calib=True)
            r1_mod.cpu()
            del r1_mod
            fs.model = None
            VPD.release_cuda("pass1_own_v21", vram_limit_gb)

            pd_nc_runs, pd_cal_runs = [], []
            for pi, cp in enumerate(u2_pd_paths):
                pmod = VPD.PDRT.load_pathdag(str(cp), dev="cuda")
                pnc, pcal = VPD._run_single_dag_model_pass1(pmod, syn_u2, bl_u2, fs, amp_dt, is_pathdag=True, apply_calib=True)
                pd_nc_runs.append(pnc)
                pd_cal_runs.append(pcal)
                del pmod
                VPD.release_cuda(f"pass1_pd2_v21_{pi}", vram_limit_gb)
            pd_nc_p = VPD._avg_sparse_list(pd_nc_runs, n_u2) if pd_nc_runs else None
            pd_cal_p = VPD._avg_sparse_list(pd_cal_runs, n_u2) if pd_cal_runs else None
            del pd_nc_runs, pd_cal_runs, syn_u2, bl_u2
        else:
            fs.model = None

        all_jobs, all_keys = _build_p1_jobs(sel_union)
        n_all = len(all_jobs)
        ic_nc_p = None
        if n_all > 0 and isocl_paths:
            syn_all, bl_all, eff_b, eff_ms = _make_p1_synth(all_jobs)
            ic_runs = []
            for ii, cp in enumerate(isocl_paths):
                imod = VPD.PDRT.load_pathdag(str(cp), dev="cuda")
                inc, _ = VPD._run_single_dag_model_pass1(imod, syn_all, bl_all, fs, amp_dt, is_pathdag=True, apply_calib=False, force_ins_i=unk_ins_i)
                ic_runs.append(inc)
                del imod
                VPD.release_cuda(f"pass1_isocl_v21_{ii}", vram_limit_gb)
            ic_nc_p = VPD._avg_sparse_list(ic_runs, n_all) if ic_runs else None
            del ic_runs, syn_all, bl_all

        if own_nc_p is not None:
            for q, g in u2_df.groupby("q", sort=False):
                qi = int(q)
                scd = q_cd.get(qi, [])
                for s in (x for x in dict.fromkeys(g["can"].astype(str).tolist()) if x in mol):
                    sc_oc, sc_on, sc_pc, sc_pn, sc_cc, sc_cn = [], [], [], [], [], []
                    for (ad, ins, ces, obs, pbin, _), _ in scd:
                        ji = u2_keys.get((s, ad, ins, tuple(ces)))
                        if ji is None or own_nc_p[ji] is None:
                            continue
                        sc_oc.append(VPD.US.channels(own_cal_p[ji], obs, pbin))
                        sc_on.append(VPD.US.channels(own_nc_p[ji], obs, pbin))
                        if pd_nc_p is not None and pd_nc_p[ji] is not None:
                            sc_pc.append(VPD.US.channels(pd_cal_p[ji], obs, pbin))
                            sc_pn.append(VPD.US.channels(pd_nc_p[ji], obs, pbin))
                            cb_c = VPD.PDRT.mix_specs([own_cal_p[ji], pd_cal_p[ji]], [0.50, 0.50])
                            cb_n = VPD.PDRT.mix_specs([own_nc_p[ji], pd_nc_p[ji]], [0.35, 0.65])
                            sc_cc.append(VPD.US.channels(cb_c, obs, pbin))
                            sc_cn.append(VPD.US.channels(cb_n, obs, pbin))
                    if sc_oc:
                        moc = VPD.FPD._safe_ch4_mean(VPD.FPD._safe_agg_channels(sc_oc))
                        mon = VPD.FPD._safe_ch4_mean(VPD.FPD._safe_agg_channels(sc_on))
                        if math.isfinite(moc):
                            maps["ownx_cal_avg"][(qi, s)] = float(moc)
                            maps["r1rep_cal_avg"][(qi, s)] = float(moc)
                        if math.isfinite(mon):
                            maps["ownx_nc_avg"][(qi, s)] = float(mon)
                    if sc_pc:
                        apc = VPD.FPD._safe_agg_channels(sc_pc)
                        apn = VPD.FPD._safe_agg_channels(sc_pn)
                        acc = VPD.FPD._safe_agg_channels(sc_cc)
                        acn = VPD.FPD._safe_agg_channels(sc_cn)
                        if math.isfinite(VPD.FPD._safe_ch4_mean(apc)):
                            maps["pd2_cal_avg"][(qi, s)] = float(VPD.FPD._safe_ch4_mean(apc))
                        if math.isfinite(VPD.FPD._safe_ch4_mean(apn)):
                            maps["pd2_nc_avg"][(qi, s)] = float(VPD.FPD._safe_ch4_mean(apn))
                        if len(apc) >= 4 and math.isfinite(float(apc[3])):
                            maps["pd2_cal_ent_np"][(qi, s)] = float(apc[3])
                        if len(apn) >= 4 and math.isfinite(float(apn[3])):
                            maps["pd2_nc_ent_np"][(qi, s)] = float(apn[3])
                        if math.isfinite(VPD.FPD._safe_ch4_mean(acc)):
                            maps["ownpd_cal_avg"][(qi, s)] = float(VPD.FPD._safe_ch4_mean(acc))
                        if math.isfinite(VPD.FPD._safe_ch4_mean(acn)):
                            maps["ownpd_nc_avg"][(qi, s)] = float(VPD.FPD._safe_ch4_mean(acn))

        if ic_nc_p is not None:
            for q, g in sel_union.groupby("q", sort=False):
                qi = int(q)
                scd = q_cd.get(qi, [])
                cans_ok = [s for s in dict.fromkeys(g["can"].astype(str).tolist()) if s in mol]
                for s in cans_ok:
                    sc_ic, sc_nl = [], []
                    for (ad, ins, ces, obs, pbin, _), _ in scd:
                        ji = all_keys.get((s, ad, ins, tuple(ces)))
                        if ji is None or ic_nc_p[ji] is None:
                            continue
                        sc_ic.append(VPD.US.channels(ic_nc_p[ji], obs, pbin))
                        nlv = VPD._nl_cos_pair(ic_nc_p[ji], obs, int(pbin))
                        if math.isfinite(nlv):
                            sc_nl.append(nlv)
                    if sc_ic:
                        mic = VPD.FPD._safe_ch4_mean(VPD.FPD._safe_agg_channels(sc_ic))
                        if math.isfinite(mic):
                            maps["isocl_ex4_avg"][(qi, s)] = float(mic)
                    if sc_nl:
                        maps["isocl_nl_cos"][(qi, s)] = float(np.mean(sc_nl))
                u2_q = [s for s in (u2_cans_by_q.get(qi, cans_ok) if u2_cans_by_q is not None else cans_ok) if s in mol]
                if len(u2_q) >= 2:
                    d_acc = np.zeros(len(u2_q), np.float64)
                    w_d = 0.0
                    for (ad, ins, ces, obs, pbin, _), _ in scd:
                        ps_s = [ic_nc_p[all_keys[(s, ad, ins, tuple(ces))]] if (s, ad, ins, tuple(ces)) in all_keys else None for s in u2_q]
                        ds, ws = VPD.FPD._diag_idf_for_pool(ps_s, obs, pbin, nb=VPD.PREC_STRIP_NB)
                        if ws > 0:
                            d_acc += ws * ds
                            w_d += ws
                    if w_d > 0:
                        for s, dv in zip(u2_q, d_acc / w_d):
                            maps["isocl_diag_idf"][(qi, s)] = float(dv)

        del own_nc_p, own_cal_p, pd_nc_p, pd_cal_p, ic_nc_p
        gc.collect()
        pass1_s = round(time.time() - t_p1, 1)

        # ---- PASS 2: True Multi-Model 5-CE (`len(pd_paths)` + `n_isocl_5ce`) + Averaged `pd_comb_by_sa` ----
        t_cm = time.time()
        cm_u2_by_q = dict(u2_cans_by_q) if u2_cans_by_q is not None else {}
        cm_c3_by_q = dict(c3_cans_by_q) if c3_cans_by_q is not None else {}
        cm_c3_pd_by_q = {qi: list(cs)[: int(c3_pd_max)] for qi, cs in cm_c3_by_q.items()}

        def _build_5ce_jobs(u2_map, c3_map, include_raw_c3_scans: bool = False):
            jobs_l, keys_m = [], {}
            for qi in sorted(set(u2_map.keys()) | set(c3_map.keys())):
                scd = q_cd.get(qi, [])
                rp_fb = int(scd[0][1]) if scd else 0
                ad_pb = [(ad, int(pbin), int(rp)) for (ad, _, _, _, pbin, _), rp in scd if ad in adds]
                if q_scans_v5 is not None:
                    for sc5 in q_scans_v5.get(qi, []):
                        pad5 = sc5.get("pd_ad")
                        if pad5 and pad5 in adds:
                            ad_pb.append((str(pad5), int(sc5["pbin"]), rp_fb))
                if include_raw_c3_scans and raw_scans_by_q is not None and qi in c3_map:
                    for s_d in raw_scans_by_q.get(qi, [])[:4]:
                        ad_r = _resolve_raw_scan_pd_ad(s_d, adds, chem)
                        if ad_r is not None:
                            pb_r = int(round(float(s_d["prec"]) * 100.0))
                            ad_pb.append((ad_r, pb_r, rp_fb))
                cans_q = list(dict.fromkeys(list(u2_map.get(qi, [])) + list(c3_map.get(qi, []))))
                for s in cans_q:
                    if s not in mol:
                        continue
                    for ad, pb_i, rp_i in ad_pb:
                        k = (s, ad, pb_i // 50)
                        if k not in keys_m:
                            keys_m[k] = len(jobs_l)
                            jobs_l.append((mol[s], adds.index(ad), unk_ins_i, pb_i, rp_i))
            return jobs_l, keys_m

        def _run_5ce(ckpt_path: Path, jobs_l, tag: str, want_comb: bool = False):
            nj = len(jobs_l)
            if nj == 0:
                return (None, None) if want_comb else None
            ce5 = np.broadcast_to(VPD.CE_GRID[None, :], (nj, VPD.N_CE)).copy()
            base_cm = {
                "adds": np.array(adds), "inss": np.array(inss),
                "add": np.array([x[1] for x in jobs_l], np.int64),
                "ins": np.array([x[2] for x in jobs_l], np.int64),
                "pbin": np.array([x[3] for x in jobs_l], np.int64),
                "row": np.array([x[4] for x in jobs_l], np.int64),
                "ce": ce5,
                "nce": np.full(nj, VPD.N_CE, np.int64),
            }
            syn_cm = fs.synth(fake, base_cm, np.arange(nj), np.array([x[0] for x in jobs_l], np.int64))
            bl_cm = VPD.GT.bucket_batches(syn_cm.it["natoms"], syn_cm.it["nce"], np.arange(nj), eff_b, eff_ms, np.random.default_rng(0))
            mod = VPD.PDRT.load_pathdag(str(ckpt_path), dev="cuda")
            if want_comb:
                res = _run_single_dag_model_5ce_with_comb(mod, syn_cm, bl_cm, jobs_l, fs, amp_dt)
            else:
                res = VPD._run_single_dag_model_5ce(mod, syn_cm, bl_cm, jobs_l, fs, amp_dt)
            del mod, syn_cm, bl_cm
            VPD.release_cuda(tag, vram_limit_gb)
            return res

        pd_5ce_jobs, pd_5ce_keys = _build_5ce_jobs(cm_u2_by_q, cm_c3_pd_by_q, include_raw_c3_scans=True)
        ic_5ce_jobs, ic_5ce_keys = _build_5ce_jobs(cm_u2_by_q, cm_c3_by_q, include_raw_c3_scans=False)

        preds_pd_5ce = preds_pd_comb = None
        n_pd5 = 0
        if u2_pd_paths and pd_5ce_jobs:
            pd_cl_runs, pd_cb_runs = [], []
            for pi, cp in enumerate(u2_pd_paths):
                r_cl, r_cb = _run_5ce(cp, pd_5ce_jobs, f"pass2_pd2_5ce_v21_{pi}", want_comb=True)
                if r_cl is not None:
                    pd_cl_runs.append(r_cl)
                if r_cb is not None:
                    pd_cb_runs.append(r_cb)
            n_pd5 = len(pd_cl_runs)
            if n_pd5 == 1:
                preds_pd_5ce = pd_cl_runs[0]
            elif n_pd5 >= 2:
                nj_p = len(pd_5ce_jobs)
                preds_pd_5ce = [None] * nj_p
                for iv in range(nj_p):
                    avail = [r[iv] for r in pd_cl_runs if r[iv] is not None]
                    if len(avail) == 1:
                        preds_pd_5ce[iv] = avail[0]
                    elif len(avail) >= 2:
                        preds_pd_5ce[iv] = [_merge_n_clean([a_c[ke] for a_c in avail]) for ke in range(VPD.N_CE)]
            if len(pd_cb_runs) == 1:
                preds_pd_comb = pd_cb_runs[0]
            elif len(pd_cb_runs) >= 2:
                nj_p = len(pd_5ce_jobs)
                preds_pd_comb = [None] * nj_p
                for iv in range(nj_p):
                    avail_c = [r[iv] for r in pd_cb_runs if r[iv] is not None and len(r[iv][0]) > 0]
                    if len(avail_c) == 1:
                        preds_pd_comb[iv] = avail_c[0]
                    elif len(avail_c) >= 2:
                        preds_pd_comb[iv] = VPD.US.G.combine(avail_c)
            del pd_cl_runs, pd_cb_runs

        n_ic5_req = min(max(1, int(n_isocl_5ce)), len(isocl_paths)) if isocl_paths else 0
        preds_ic_5ce = None
        n_ic5 = 0
        if n_ic5_req >= 1 and ic_5ce_jobs:
            ic_cl_runs = []
            for ii, cp in enumerate(isocl_paths[:n_ic5_req]):
                r_ic = _run_5ce(cp, ic_5ce_jobs, f"pass2_isocl_5ce_v21_{ii}", want_comb=False)
                if r_ic is not None:
                    ic_cl_runs.append(r_ic)
            n_ic5 = len(ic_cl_runs)
            if n_ic5 == 1:
                preds_ic_5ce = ic_cl_runs[0]
            elif n_ic5 >= 2:
                nj_i = len(ic_5ce_jobs)
                preds_ic_5ce = [None] * nj_i
                for iv in range(nj_i):
                    avail = [r[iv] for r in ic_cl_runs if r[iv] is not None]
                    if len(avail) == 1:
                        preds_ic_5ce[iv] = avail[0]
                    elif len(avail) >= 2:
                        preds_ic_5ce[iv] = [_merge_n_clean([a_c[ke] for a_c in avail]) for ke in range(VPD.N_CE)]
            del ic_cl_runs

        if preds_pd_5ce is not None:
            for (s, ad, _pb50), iv in pd_5ce_keys.items():
                if preds_pd_5ce[iv] is not None:
                    cache_5ce["pd_by_sa"][(s, ad)] = preds_pd_5ce[iv]
                if preds_pd_comb is not None and preds_pd_comb[iv] is not None:
                    cache_5ce["pd_comb_by_sa"][(s, ad)] = preds_pd_comb[iv]
        if preds_ic_5ce is not None:
            for (s, ad, _pb50), iv in ic_5ce_keys.items():
                if preds_ic_5ce[iv] is not None:
                    cache_5ce["ic_by_sa"][(s, ad)] = preds_ic_5ce[iv]

        # Dedicated C3 extra PathDAG-v2 model(s) (`v20 = 0.045` parity on C3 while keeping U2 100% bit-exact `v19`!)
        c3_pd_only_jobs, c3_pd_only_keys = ([], {})
        n_c3_pd5 = int(n_pd5)
        if c3_extra_pd_paths and cm_c3_pd_by_q:
            c3_pd_only_jobs, c3_pd_only_keys = _build_5ce_jobs({}, cm_c3_pd_by_q, include_raw_c3_scans=True)
            if c3_pd_only_jobs:
                c3_cb_runs = []
                for pi, cp in enumerate(c3_extra_pd_paths, start=n_u2_pd_use):
                    _, r_cb_c3 = _run_5ce(cp, c3_pd_only_jobs, f"pass2_c3_pd2_5ce_v21_{pi}", want_comb=True)
                    if r_cb_c3 is not None:
                        c3_cb_runs.append(r_cb_c3)
                n_c3_pd5 = int(n_pd5) + len(c3_cb_runs)
                if c3_cb_runs:
                    base_comb = cache_5ce["pd_comb_by_sa"]
                    for (s, ad, _pb50), iv in c3_pd_only_keys.items():
                        avail_c = []
                        b0 = base_comb.get((s, ad))
                        if b0 is not None and len(b0[0]) > 0:
                            avail_c.append(b0)
                        for r_cb in c3_cb_runs:
                            v_c = r_cb[iv]
                            if v_c is not None and len(v_c[0]) > 0:
                                avail_c.append(v_c)
                        if len(avail_c) == 1:
                            cache_5ce["c3_pd_comb_by_sa"][(s, ad)] = avail_c[0]
                        elif len(avail_c) >= 2:
                            cache_5ce["c3_pd_comb_by_sa"][(s, ad)] = VPD.US.G.combine(avail_c)
                del c3_cb_runs
        if not cache_5ce["c3_pd_comb_by_sa"] and cache_5ce["pd_comb_by_sa"]:
            cache_5ce["c3_pd_comb_by_sa"] = dict(cache_5ce["pd_comb_by_sa"])

        merged_5ce: dict[tuple[str, str, int], list] = {}
        all_5ce_ks = set(pd_5ce_keys.keys()) | set(ic_5ce_keys.keys())
        for k5 in all_5ce_ks:
            p5 = preds_pd_5ce[pd_5ce_keys[k5]] if (preds_pd_5ce is not None and k5 in pd_5ce_keys) else None
            i5 = preds_ic_5ce[ic_5ce_keys[k5]] if (preds_ic_5ce is not None and k5 in ic_5ce_keys) else None
            if p5 is not None and i5 is not None:
                merged_5ce[k5] = [VPD.FPD._merge_two_clean(p5[ke], i5[ke]) for ke in range(VPD.N_CE)]
            elif p5 is not None:
                merged_5ce[k5] = p5
            elif i5 is not None:
                merged_5ce[k5] = i5

        for qi, cans_raw in cm_u2_by_q.items():
            scd = q_cd.get(qi, [])
            cans_ok = [s for s in dict.fromkeys(cans_raw) if s in mol]
            if len(cans_ok) < 2:
                continue
            d_acc = np.zeros(len(cans_ok), np.float64)
            ot_acc = np.zeros(len(cans_ok), np.float64)
            hs_acc = np.zeros(len(cans_ok), np.float64)
            e_acc = np.zeros(len(cans_ok), np.float64)
            w_tot = w_e = 0.0
            for (ad, _, _, obs, pbin, _), _ in scd:
                pb50 = int(pbin) // 50
                sp_l = [merged_5ce.get((s, ad, pb50)) for s in cans_ok]
                di, oti, hsi, _, ws = VPD.FPD._cemix_score_scan(sp_l, obs, pbin, nb=VPD.PREC_STRIP_NB, p_base=None, precleaned=True)
                if ws > 0:
                    d_acc += ws * di; ot_acc += ws * oti; hs_acc += ws * hsi; w_tot += ws
                ev, we = VPD._cemix_ent30_scan(sp_l, obs, pbin, nb=VPD.PREC_STRIP_NB)
                if we > 0:
                    e_acc += we * ev; w_e += we
            if w_tot > 0:
                for s, dv, ov, hv in zip(cans_ok, d_acc / w_tot, ot_acc / w_tot, hs_acc / w_tot):
                    maps["cemix_diag_idf"][(qi, s)] = float(dv)
                    maps["cemix_ot_diag_idf"][(qi, s)] = float(ov)
                    maps["cemix_ot_hshift"][(qi, s)] = float(hv)
            if w_e > 0:
                for s, ev in zip(cans_ok, e_acc / w_e):
                    maps["cemix_ent30"][(qi, s)] = float(ev)

        del preds_pd_5ce, preds_pd_comb, preds_ic_5ce, merged_5ce
        gc.collect()
        pass2_s = round(time.time() - t_cm, 1)
        pk = VPD.release_cuda("own_pd_isocl_cemix_v21_end", vram_limit_gb)
        return maps, cache_5ce, {
            "status": "applied",
            "design_b": True,
            "own_c3_jobs": 0,
            "pd2_p1_c3_jobs": 0,
            "u2_p1_jobs": int(n_u2),
            "isocl_p1_jobs": int(n_all),
            "pd_5ce_jobs": int(len(pd_5ce_jobs)),
            "c3_pd_only_jobs": int(len(c3_pd_only_jobs)),
            "ic_5ce_jobs": int(len(ic_5ce_jobs)),
            "pd_comb_sa": len(cache_5ce["pd_comb_by_sa"]),
            "c3_pd_comb_sa": len(cache_5ce["c3_pd_comb_by_sa"]),
            "c3_pd_5ce_max": int(c3_pd_max),
            "n_u2_pd2_models": int(n_u2_pd_use),
            "n_c3_pd2_models": int(n_c3_pd_use),
            "n_pd2_models": int(n_u2_pd_use),
            "n_pd2_5ce": int(n_pd5),
            "n_c3_pd2_5ce": int(n_c3_pd5),
            "n_isocl_models": len(isocl_paths),
            "n_isocl_5ce": int(n_ic5),
            "good_mols": len(mol),
            "prep_s": prep_s,
            "pass1_s": pass1_s,
            "pass2_s": pass2_s,
            "vram": pk,
            "s": round(time.time() - t0, 1),
        }
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def extract_c3_pd2_5ce_from_cache_v21(
    c3_cans_by_q: dict[int, list[str]],
    raw_scans_by_q: dict[int, list[dict]],
    cache_5ce: dict,
    max_scans: int = 4,
) -> tuple[dict, dict]:
    """Extract C3 `pd2_5ce` from dedicated 2-model `c3_pd_comb_by_sa` (falls back to `pd_comb_by_sa`)."""
    c3_comb = cache_5ce.get("c3_pd_comb_by_sa") or cache_5ce.get("pd_comb_by_sa", {})
    maps, rep = V19C3.extract_c3_pd2_5ce_from_cache(
        c3_cans_by_q, raw_scans_by_q, {"pd_comb_by_sa": c3_comb}, max_scans=max_scans,
    )
    rep["used_c3_pd_comb_by_sa"] = bool(cache_5ce.get("c3_pd_comb_by_sa"))
    return maps, rep


# ===========================================================================
# 3. Bet C3-Final: `c3_v20_rerank` (`K=20`, `58f` `BASE_4comp`, `v20/v19` cfg)
# ===========================================================================

def _resolve_c3_cfg(rr_dir: Path) -> Path:
    for nm in ("c3_rerank_v20_cfg.json", "c3_rerank_v19_cfg.json", "c3_rerank_v18_cfg.json"):
        p = rr_dir / nm
        if p.is_file():
            return p
    return rr_dir / "c3_rerank_v20_cfg.json"


def c3_v20_rerank(
    df: pd.DataFrame,
    rr_dir: Path,
    q_is_H: dict[int, bool],
    present: set[str] | None = None,
    regime: str = "k20",
    fast_col: str = "c3_fast48_sel",
    workers: int = 4,
    dev: str = "cpu",
) -> tuple[pd.DataFrame, dict]:
    """Wave-15 `c3_rerank_v20` (`K=20`, `58f` `BASE_4comp` `Blend+LR+LGB+SetTF-C3`, `pre_score_v20_dms_dga`!)."""
    import lightgbm as lgb

    t0 = time.time()
    cfg_p = _resolve_c3_cfg(rr_dir)
    assert cfg_p.is_file(), f"Missing c3_rerank cfg in {rr_dir}"
    cfg = json.loads(cfg_p.read_text())
    assert cfg.get("use_bag_heads") is False, f"use_bag_heads must be False, got {cfg.get('use_bag_heads')}"
    assert cfg.get("diso3_on_c3") is False, f"diso3_on_c3 must be False, got {cfg.get('diso3_on_c3')}"
    if not len(df):
        out = df.copy()
        out["c3_score"] = np.zeros(0, dtype=np.float32)
        return out, {"blend_mode": "empty", "use_bag_heads": False, "diso3_on_c3": False, "s": 0.0}

    df = df.copy().reset_index(drop=True)
    for col, default_v in (
        ("fm_v10_top1", 0.0), ("fm_v10_adapt_ok", 0.0), ("ch_rrf", 0.0),
        ("n_ch_clean", 0.0), ("mbr_sim", 0.0), ("in_bd3", 0.0), ("in_lip", 0.0),
    ):
        if col not in df.columns:
            df[col] = default_v
    if "ch_rrf_bd3" not in df.columns:
        df["ch_rrf_bd3"] = df["ch_rrf"].to_numpy(np.float32)
    if "s2mv4_ll_len" not in df.columns and "s2mv5_ll_len" in df.columns:
        df["s2mv4_ll_len"] = df["s2mv5_ll_len"].to_numpy(np.float32)
    if "s2mv4_pmi_len" not in df.columns and "s2mv5_pmi_len" in df.columns:
        df["s2mv4_pmi_len"] = df["s2mv5_pmi_len"].to_numpy(np.float32)

    w_pmi, w_ll = float(cfg.get("s2mv4_w_pmi", 0.55)), float(cfg.get("s2mv4_w_ll", 0.45))
    z_fms = 0.55 * V11A._z_by_q(df, "fms_ll", 0.05) + 0.45 * V11A._z_by_q(df, "fms_tani", 0.02)
    has_fms7 = ("fms7_ll" in df.columns) and np.isfinite(df["fms7_ll"].to_numpy(np.float64)).any()
    z_fms7 = (0.55 * V11A._z_by_q(df, "fms7_ll", 0.05) + 0.45 * V11A._z_by_q(df, "fms7_tani", 0.02)) if has_fms7 else np.zeros(len(df), np.float32)
    has_sc3 = ("sc3_ll" in df.columns) and np.isfinite(df["sc3_ll"].to_numpy(np.float64)).any()
    z_sc3 = (0.50 * V11A._z_by_q(df, "sc3_ll", 0.05) + 0.30 * V11A._z_by_q(df, "sc3_tani", 0.02) + 0.20 * V11A._z_by_q(df, "sc3_cos", 0.02)) if has_sc3 else np.zeros(len(df), np.float32)
    has_sc4 = ("sc4_comb" in df.columns) and np.isfinite(df["sc4_comb"].to_numpy(np.float64)).any()
    z_sc4_comb = V11A._z_by_q(df, "sc4_comb", 0.02) if has_sc4 else np.zeros(len(df), np.float32)

    fp_n = np.zeros(len(df), np.float32); fp_d = np.zeros(len(df), np.float32)
    if has_sc4 and has_sc3:
        ok3 = np.isfinite(df["sc3_ll"].to_numpy(np.float64))
        ok4 = np.isfinite(df["sc4_comb"].to_numpy(np.float64))
        fp_n += np.where(ok3, 0.25 * z_sc3, 0.0).astype(np.float32); fp_d += np.where(ok3, 0.25, 0.0).astype(np.float32)
        fp_n += np.where(ok4, 0.25 * z_sc4_comb, 0.0).astype(np.float32); fp_d += np.where(ok4, 0.25, 0.0).astype(np.float32)
    elif has_sc3:
        ok3 = np.isfinite(df["sc3_ll"].to_numpy(np.float64))
        fp_n += np.where(ok3, 0.50 * z_sc3, 0.0).astype(np.float32); fp_d += np.where(ok3, 0.50, 0.0).astype(np.float32)
    if has_fms7:
        ok7 = np.isfinite(df["fms7_ll"].to_numpy(np.float64))
        fp_n += np.where(ok7, 0.30 * z_fms7, 0.0).astype(np.float32); fp_d += np.where(ok7, 0.30, 0.0).astype(np.float32)
    ok6 = np.isfinite(df["fms_ll"].to_numpy(np.float64)) if "fms_ll" in df.columns else np.zeros(len(df), bool)
    w6 = 0.20 if (has_sc3 or has_fms7) else 1.0
    fp_n += np.where(ok6, w6 * z_fms, 0.0).astype(np.float32); fp_d += np.where(ok6, w6, 0.0).astype(np.float32)
    z_fp_all = np.where(fp_d > 0.0, fp_n / np.maximum(fp_d, 1e-6), 0.0).astype(np.float32)

    z_frag = V11A._z_by_q(df, "frag_lin", 0.02)
    z_gliso = (
        0.65 * V11A._z_by_q(df, "gliso_avg", 0.02)
        + 0.20 * V11A._z_by_q(df, "gliso_diag_idf", 0.02)
        + 0.15 * V11A._z_by_q(df, "gliso_subf_ll", 0.02)
    )
    z_isocl = (
        0.60 * V11A._z_by_q(df, "isocl_avg", 0.02)
        + 0.25 * V11A._z_by_q(df, "isocl_diag_idf", 0.02)
        + 0.15 * V11A._z_by_q(df, "isocl_subf_ll", 0.02)
    )
    if present is None:
        present = {"gliso_v10", "isocl_v2", "pd2", "subformduel_v3", "s2m_pmi_v3", "s2mv4_pmi", "dreams_msalign", "dreams_graphalign_v2"}
    has_pd2 = bool(
        ("pd2" in present or "pd2_5ce" in present)
        and ("pd2_avg" in df.columns)
        and np.isfinite(df["pd2_avg"].to_numpy(np.float64)).any()
    )
    pd2_dg_c = "pd2_diag_idf_full" if ("pd2_diag_idf_full" in df.columns and np.isfinite(df["pd2_diag_idf_full"]).any()) else "pd2_diag_idf"
    z_pd2 = (
        0.65 * V11A._z_by_q(df, "pd2_avg", 0.02)
        + 0.20 * (V11A._z_by_q(df, pd2_dg_c, 0.02) if pd2_dg_c in df.columns else 0.0)
        + 0.15 * (V11A._z_by_q(df, "pd2_subf_ll", 0.02) if "pd2_subf_ll" in df.columns else 0.0)
    ).astype(np.float32) if has_pd2 else np.zeros(len(df), dtype=np.float32)

    sf3_lcol = "sf3_full_logit" if ("sf3_full_logit" in df.columns and np.isfinite(df["sf3_full_logit"]).any()) else "sf3_logit"
    sf3_ucol = "sf3_full_unexpl" if ("sf3_full_unexpl" in df.columns and np.isfinite(df["sf3_full_unexpl"]).any()) else "sf3_unexpl"
    z_sf3 = V11A._z_by_q(df, sf3_lcol, 0.1)
    z_s2m = 0.55 * V11A._z_by_q(df, "s2m_pmi_len", 0.02) + 0.45 * V11A._z_by_q(df, "s2m_ll_len", 0.02)
    z_s2mv4 = w_pmi * V11A._z_by_q(df, "s2mv4_pmi_len", 0.02) + w_ll * V11A._z_by_q(df, "s2mv4_ll_len", 0.02)
    z_dms = 0.45 * V11A._z_by_q(df, "dms_cos", 0.02) + 0.35 * V11A._z_by_q(df, "dms_xattn", 0.05) + 0.20 * V11A._z_by_q(df, "dms_fp_tani", 0.02)
    z_dga2 = 0.40 * V11A._z_by_q(df, "dga2_cos", 0.02) + 0.45 * V11A._z_by_q(df, "dga2_xattn", 0.05) + 0.15 * V11A._z_by_q(df, "dga2_fp_tani", 0.02)

    df["z_fms"] = z_fms; df["z_fms7"] = z_fms7; df["z_sc3"] = z_sc3; df["z_sc4_comb"] = z_sc4_comb; df["z_fp_all"] = z_fp_all
    df["z_frag"] = z_frag; df["z_gliso"] = z_gliso; df["z_isocl"] = z_isocl
    df["z_pd2"] = z_pd2
    df["_pd2_dg_raw"] = df[pd2_dg_c] if pd2_dg_c in df.columns else np.nan
    df["z_sf3"] = z_sf3; df["z_s2m"] = z_s2m; df["z_s2mv4"] = z_s2mv4
    df["z_dms"] = z_dms; df["z_dga2"] = z_dga2
    df["_gl_dg_raw"] = df["gliso_diag_idf"] if "gliso_diag_idf" in df.columns else np.nan
    df["_ic_dg_raw"] = df["isocl_diag_idf"] if "isocl_diag_idf" in df.columns else np.nan
    df["_sf3_raw_z"] = df[sf3_lcol] if sf3_lcol in df.columns else np.nan
    df["_sf3_raw_u"] = df[sf3_ucol] if sf3_ucol in df.columns else np.nan
    df["_tier_rrf"] = (df["ch_rrf_bd3"] if "ch_rrf_bd3" in df.columns else df["ch_rrf"]).to_numpy(np.float32)
    df["_tier_mbr"] = df["mbr_sim"].to_numpy(np.float32)

    has_s2v4 = ("s2mv4_pmi" in present) and np.isfinite(df["s2mv4_ll_len"].to_numpy(np.float64)).any()
    has_dga2 = ("dreams_graphalign_v2" in present) and np.isfinite(df["dga2_xattn"].to_numpy(np.float64)).any()
    has_sf3 = ("subformduel_v3" in present) and sf3_lcol in df.columns and np.isfinite(df[sf3_lcol].to_numpy(np.float64)).any()

    sim_bonus = np.where(df["sim_sel"].to_numpy(np.int8) == 1, 0.35, -0.35).astype(np.float32)
    lad_1 = (
        z_fp_all
        + 0.45 * df["fm_v10_top1"].to_numpy(np.float32)
        + 0.30 * df["fm_v10_adapt_ok"].to_numpy(np.float32)
        + 4.0 * df["_tier_rrf"].to_numpy(np.float32)
        + 0.40 * np.maximum(df["n_ch_clean"].to_numpy(np.float32) - 1.0, 0.0)
        + 0.45 * z_frag
        + 0.35 * df["_tier_mbr"].to_numpy(np.float32)
    ).astype(np.float32)
    s2m_mix = (0.45 * z_s2m + 0.65 * z_s2mv4) if has_s2v4 else (1.0 * z_s2m)
    dm_mix = (0.40 * z_dms + 0.75 * z_dga2) if has_dga2 else (0.9 * z_dms)
    sf3_term = (0.45 * z_sf3) if has_sf3 else 0.0
    pd2_term = (0.95 * z_pd2) if has_pd2 else 0.0
    df["v11b_blend"] = (lad_1 + 1.1 * z_gliso + 1.0 * z_isocl + pd2_term + s2m_mix + dm_mix + sf3_term + sim_bonus).astype(np.float32)

    lgb_files = sorted(rr_dir.glob("meta_lgb_full_f*.txt"))
    lr_file = rr_dir / "meta_lr_full.json"
    assert lr_file.is_file(), f"Missing {lr_file}"
    lr_obj = json.loads(lr_file.read_text())
    fcols = list(lr_obj.get("fcols") or cfg.get("fcols", []))
    assert len(lgb_files) == 4 and len(fcols) >= 54, f"Expected 4 LGB + >=54f in {rr_dir}, got {len(lgb_files)} / {len(fcols)}"
    missing_fcols = [c for c in fcols if c not in df.columns]
    for c in missing_fcols:
        df[c] = np.nan
    X = df[fcols].to_numpy(np.float32)
    p_lgb = np.zeros(len(df), dtype=np.float64)
    for lf in lgb_files:
        bst = lgb.Booster(model_file=str(lf))
        assert bst.num_feature() == len(fcols), f"{lf}: num_feature={bst.num_feature()} != {len(fcols)}"
        p_lgb += bst.predict(X)
    df["meta_lgb"] = (p_lgb / float(len(lgb_files))).astype(np.float32)

    p_lr, lr_fcols = V14C3._score_meta_lr_json(df, lr_file)
    df["meta_lr"] = p_lr

    df["c3_score"] = (
        float(cfg.get("w_lin", 0.45)) * V11A._z_by_q(df, "v11b_blend", 0.1)
        + float(cfg.get("w_lr", 0.30)) * V11A._z_by_q(df, "meta_lr", 0.1)
        + float(cfg.get("w_lgb", 0.25)) * V11A._z_by_q(df, "meta_lgb", 0.1)
    ).astype(np.float32)
    df, st_rep = apply_settf_c3_v19(df, rr_dir, w_settf=0.40, workers=workers, dev=dev)
    assert st_rep.get("status") == "applied" and st_rep.get("missing_experts") == [], st_rep

    rb = cfg["regime_blend"]
    by_k = rb["by_k"]
    reg_key = str(regime) if str(regime) in by_k else ("k20" if "k20" in by_k else "k16")
    rk_cfg = by_k[reg_key]
    w_S = tuple(float(x) for x in rk_cfg["w_S"])
    w_H = tuple(float(x) for x in rk_cfg["w_H"])
    z_fl = float(rb.get("z_floor", 0.25))
    z_cl = float(rb.get("z_clip", 6.0))
    assert len(w_S) == 4 and len(w_H) == 4

    v_lin = df["v11b_blend"].to_numpy(np.float64)
    v_lr = df["meta_lr"].to_numpy(np.float64)
    v_lgb = df["meta_lgb"].to_numpy(np.float64)
    v_stf = df["settf_c3_raw"].to_numpy(np.float64)
    s1_col_use = next(
        (c for c in ("pre_score_v20_dms_dga", "pre_score_v19_dms", "pre_ranker_v15") if c in df.columns),
        "c3_score",
    )
    s1_sc = df[s1_col_use].to_numpy(np.float64)
    s2_sc = (df["pre_score_v17_t0_s2m"] if "pre_score_v17_t0_s2m" in df.columns else df[s1_col_use]).to_numpy(np.float64)
    sim_m = df["sim_sel"].to_numpy(np.int8) == 1
    fast_m = (df[fast_col].to_numpy(np.int8) == 1) if fast_col in df.columns else sim_m

    out = np.full(len(df), -10.0, dtype=np.float64)
    n_H = n_S = 0
    for qv, g in df.groupby("q", sort=False):
        qi = int(qv)
        ix = g.index.to_numpy(np.int64)
        b = ix[sim_m[ix]]
        b1 = ix[fast_m[ix]]
        is_h = bool(q_is_H.get(qi, False))
        if is_h:
            n_H += 1
        else:
            n_S += 1
        if len(b) == 0:
            out[ix] = _z_bag_v19(s1_sc[ix], z_fl, z_cl)
            continue
        w = w_H if is_h else w_S
        z_lin_b = _z_bag_v19(v_lin[b], z_fl, z_cl)
        z_lr_b = _z_bag_v19(v_lr[b], z_fl, z_cl)
        z_lgb_b = _z_bag_v19(v_lgb[b], z_fl, z_cl)
        z_stf_b = _z_bag_v19(v_stf[b], z_fl, z_cl)
        bv = w[0] * z_lin_b + w[1] * z_lr_b + w[2] * z_lgb_b + w[3] * z_stf_b

        b1_rest = b1[~np.isin(b1, b)]
        far_rest = ix[~np.isin(ix, b1)]
        cur_min = float(np.min(bv))
        if len(b1_rest):
            zr1 = _z_bag_v19(s2_sc[b1_rest], z_fl, z_cl)
            out[b1_rest] = zr1 + (cur_min - 0.50 - float(np.max(zr1)))
            cur_min = float(np.min(out[b1_rest]))
        if len(far_rest):
            zr2 = _z_bag_v19(s1_sc[far_rest], z_fl, z_cl)
            out[far_rest] = zr2 + (cur_min - 0.50 - float(np.max(zr2)))
        out[b] = bv

    df["c3_score"] = out.astype(np.float32)
    return df, {
        "blend_mode": "c3_rerank_v20_2regime_blend_lr_lgb_settf_c3",
        "cfg_file": cfg_p.name,
        "s1_col": s1_col_use,
        "use_bag_heads": False,
        "diso3_on_c3": False,
        "has_pd2": bool(has_pd2),
        "n_fcols": len(fcols),
        "missing_fcols": missing_fcols,
        "n_lr_fcols": len(lr_fcols),
        "n_lgb_folds": len(lgb_files),
        "regime": reg_key,
        "w_S": list(w_S),
        "w_H": list(w_H),
        "n_regime_S": int(n_S),
        "n_regime_H": int(n_H),
        "settf_c3": st_rep,
        "s": round(time.time() - t0, 2),
    }


def self_test() -> dict:
    """Verify `#R355` asymmetric `z_clip_lo_by_col={"dga2_xattn": 0.0}` AND `_merge_n_clean` 2-model 5-CE merge."""
    tmp_d = Path(tempfile.mkdtemp(prefix="v21_c3_st_"))
    try:
        pr_p = tmp_d / "pre_ranker_v20_dms_dga.json"
        pr_p.write_text(json.dumps({
            "version": "pre_ranker_v20_dms_dga",
            "stage1_mode": "listwise_dga_pos",
            "fcols": ["pre_score_v15", "dms_cos", "dga2_xattn"],
            "coef_mean": [0.4, 0.5, 0.8],
            "intercept_mean": 0.0,
            "z_floor": 0.10,
            "z_clip": 5.0,
            "z_clip_lo_by_col": {"dga2_xattn": 0.0},
        }))
        # C0 has strong pre_score & dms_cos but a sharp negative dga2_xattn outlier (-20.0);
        # with z_clip_lo=0.0, C0 MUST NOT be crushed below weaker C3/C4!
        # Meanwhile C5 has strong positive dga2_xattn (+10.0) and MUST be rescued into top-3!
        df_t = pd.DataFrame({
            "q": [0] * 6,
            "can": [f"C{i}" for i in range(6)],
            "pre_score_v15": [5.0, 4.0, 3.0, 2.0, 1.0, 0.5],
            "dms_cos": [0.95, 0.60, 0.50, 0.40, 0.30, 0.85],
            "dga2_xattn": [-20.0, 0.0, 0.0, 0.0, 0.0, 10.0],
            "sim_sel": [1, 1, 1, 0, 0, 0],
        })
        df_o, f_by_q, rep = eval_pre_ranker_v20_stage1(df_t, pr_p, k_fast=3, fast_col="c3_fast48_sel")
        assert rep["status"] == "applied" and rep["rows_rescued_into_fast"] == 1, rep
        assert "C0" in f_by_q[0], f"Asymmetric z_clip_lo failed: C0 crushed by negative dga2_xattn! {f_by_q}"
        assert "C5" in f_by_q[0], f"Positive dga2_xattn rescue failed: {f_by_q}"
        assert df_o["pre_score_v20_dms_dga"].iloc[0] > df_o["pre_score_v20_dms_dga"].iloc[3]

        # Verify `_merge_n_clean` 2-model merge matches expected L1/L2 normalization
        sp1 = (np.array([100, 200], np.int64), np.array([0.6, 0.4], np.float32), np.array([0.832, 0.555], np.float32), 0.2)
        sp2 = (np.array([200, 300], np.int64), np.array([0.5, 0.5], np.float32), np.array([0.707, 0.707], np.float32), 0.4)
        mg = _merge_n_clean([sp1, sp2])
        assert mg is not None and list(mg[0]) == [100, 200, 300], mg
        assert abs(float(mg[1].sum()) - 1.0) < 1e-5 and abs(float(mg[3]) - 0.3) < 1e-6, mg
        return {
            "ok": True,
            "z_clip_lo_by_col": rep["z_clip_lo_by_col"],
            "top3": f_by_q[0],
            "merge_bins": mg[0].tolist(),
        }
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)
