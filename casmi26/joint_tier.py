"""JointTier: symmetric known-vs-novel candidate arbitration and top-25 interleaving."""

from __future__ import annotations

import math

import numpy as np

SYM_CHANNELS: tuple[str, ...] = (
    "sim_cos",
    "sim_ent",
    "enc_cos",
    "dec_pmi",
    "formula_tani",
    "specset_logit",
)


def _sigmoid(x: float | np.ndarray):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _logit(p: float, eps: float = 1e-3) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def extract_sym_vec(item: dict, channels: tuple[str, ...] = SYM_CHANNELS) -> np.ndarray:
    out = np.full(len(channels), np.nan, dtype=np.float64)
    for i, ch in enumerate(channels):
        v = item.get(ch)
        if v is not None:
            fv = float(v)
            if math.isfinite(fv):
                out[i] = fv
    return out


def compute_union_zscores(
    known_items: list[dict],
    novel_items: list[dict],
    u_top: int = 8,
    c_top: int = 8,
    sd_floor: float = 0.05,
    z_clip: float = 5.0,
    channels: tuple[str, ...] = SYM_CHANNELS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Z-score symmetric channels over the union of top known and novel candidates."""
    u_sub, c_sub = known_items[:u_top], novel_items[:c_top]
    if not u_sub and not c_sub:
        return {}, {}
    n_ch = len(channels)
    u_raw = np.vstack([extract_sym_vec(it, channels) for it in u_sub]) if u_sub else np.zeros((0, n_ch))
    c_raw = np.vstack([extract_sym_vec(it, channels) for it in c_sub]) if c_sub else np.zeros((0, n_ch))
    all_raw = np.vstack([u_raw, c_raw])

    mu = np.zeros(n_ch, dtype=np.float64)
    sd = np.ones(n_ch, dtype=np.float64)
    for k in range(n_ch):
        col = all_raw[:, k]
        ok = np.isfinite(col)
        if int(ok.sum()) >= 2:
            mu[k], sd[k] = float(np.mean(col[ok])), max(float(np.std(col[ok])), float(sd_floor))
        elif int(ok.sum()) == 1:
            mu[k], sd[k] = float(col[ok][0]), max(1.0, float(sd_floor))

    def _project(items: list[dict]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for it in items:
            v = extract_sym_vec(it, channels)
            ok = np.isfinite(v)
            zv = np.full_like(v, np.nan)
            zv[ok] = np.clip((v[ok] - mu[ok]) / sd[ok], -z_clip, z_clip)
            out[str(it["can"])] = zv
        return out

    return _project(known_items), _project(novel_items)


def delta_sym_pair(zc: np.ndarray | None, zu: np.ndarray | None, weights: np.ndarray) -> tuple[float, int]:
    """Compare novel candidate c against known candidate u across jointly finite channels."""
    if zc is None or zu is None:
        return float("nan"), 0
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(zc) & np.isfinite(zu) & (w > 1e-8)
    n_ok = int(ok.sum())
    if n_ok == 0:
        return float("nan"), 0
    ws = float(w[ok].sum())
    if ws <= 1e-12:
        return float("nan"), 0
    return float(np.dot(w[ok], zc[ok] - zu[ok]) / ws), n_ok


def predict_open_set_p_novel(
    specset_p_none: float,
    delta_sym_top: float,
    lib_sim_top: float,
    bundle: dict,
    pi_novel_override: float | None = None,
) -> float:
    """Calibrated posterior that the true molecule is absent from the catalogue."""
    dsym = float(delta_sym_top) if (delta_sym_top is not None and math.isfinite(float(delta_sym_top))) else 0.0
    x = np.array([_logit(specset_p_none), dsym, -max(0.0, float(lib_sim_top) - 0.50)], dtype=np.float64)
    mu = np.asarray(bundle.get("open_mean", np.zeros(3)), dtype=np.float64)
    sd = np.maximum(np.asarray(bundle.get("open_std", np.ones(3)), dtype=np.float64), 1e-6)
    w = np.asarray(bundle.get("open_weights", [1.0, 0.8, 1.0]), dtype=np.float64)
    b = float(bundle.get("open_bias", 0.0))
    lo_raw = float(np.dot(np.clip((x - mu) / sd, -6.0, 6.0), w) + b)
    pi_tr = float(bundle.get("open_train_prev", 0.25))
    pi_tgt = min(max(float(pi_novel_override if pi_novel_override is not None else bundle.get("pi_novel_default", 0.30)), 0.01), 0.90)
    return float(_sigmoid(lo_raw + _logit(pi_tgt) - _logit(pi_tr)))


def interleave_candidates(
    known_items: list[dict],
    novel_items: list[dict],
    lib_sim_top: float,
    specset_p_none: float,
    bundle: dict,
    pi_novel: float | None = None,
    k_out: int = 25,
) -> tuple[list[dict], dict]:
    """Interleave ranked known and newly generated molecules into a top-25 list."""
    stat = {"r1_novel": 0, "r2_novel": 0, "n_novel": 0, "p_novel": 0.0, "delta_sym_0": float("nan")}
    seen: set[str] = set()
    known_u, novel_u = [], []
    for it in known_items:
        tk = str(it.get("taut14") or it.get("can") or "")
        if tk and tk not in seen:
            seen.add(tk)
            known_u.append(it)
    for it in novel_items:
        tk = str(it.get("taut14") or it.get("can") or "")
        if tk and tk not in seen:
            seen.add(tk)
            novel_u.append(it)

    if not novel_u or not known_u:
        return (known_u + novel_u)[:k_out], stat

    chs = tuple(bundle.get("sym_channels", SYM_CHANNELS))
    sym_w = np.asarray(bundle.get("sym_weights", np.ones(len(chs))), dtype=np.float64)
    zu_map, zc_map = compute_union_zscores(known_u, novel_u, channels=chs)
    c0, u0 = novel_u[0], known_u[0]
    ds0, _ = delta_sym_pair(zc_map.get(str(c0["can"])), zu_map.get(str(u0["can"])), sym_w)
    p_nov = predict_open_set_p_novel(specset_p_none, ds0, lib_sim_top, bundle, pi_novel_override=pi_novel)
    stat["delta_sym_0"] = ds0
    stat["p_novel"] = p_nov

    if lib_sim_top >= float(bundle.get("lock_top5_lib", 0.80)):
        out = list(known_u[:5])
        rem_u, rem_c = known_u[5:], novel_u[:2]
        iu = ic = 0
        while len(out) < k_out and (iu < len(rem_u) or ic < len(rem_c)):
            rk = len(out) + 1
            if rk in (8, 12) and ic < len(rem_c):
                out.append(rem_c[ic]); ic += 1; stat["n_novel"] += 1
            elif iu < len(rem_u):
                out.append(rem_u[iu]); iu += 1
            elif ic < len(rem_c):
                out.append(rem_c[ic]); ic += 1; stat["n_novel"] += 1
        return out[:k_out], stat

    out: list[dict] = []
    iu = ic = 0
    allow_r1 = (
        lib_sim_top < float(bundle.get("lock_r1_lib", 0.55))
        and p_nov >= float(bundle.get("r1_min_p_novel", 0.68))
        and math.isfinite(ds0)
        and ds0 >= float(bundle.get("tau_r1", 0.25))
    )
    if allow_r1:
        out.append(novel_u[ic]); ic += 1; stat["r1_novel"] = 1; stat["n_novel"] += 1
    else:
        out.append(known_u[iu]); iu += 1

    if ic < len(novel_u) and iu < len(known_u) and stat["r1_novel"] == 0 and lib_sim_top < float(bundle.get("r2_max_lib", 0.72)):
        ds_r2, _ = delta_sym_pair(zc_map.get(str(novel_u[ic]["can"])), zu_map.get(str(known_u[iu]["can"])), sym_w)
        if p_nov >= float(bundle.get("r2_min_p_novel", 0.45)) and math.isfinite(ds_r2) and ds_r2 >= float(bundle.get("tau_r2", -0.05)):
            out.append(novel_u[ic]); ic += 1; stat["r2_novel"] = 1; stat["n_novel"] += 1

    novel_slots = {3, 5, 7, 9, 12, 15, 19, 23} if p_nov >= 0.45 else ({6, 12} if p_nov >= 0.20 else {12})
    while len(out) < k_out and (iu < len(known_u) or ic < len(novel_u)):
        rk = len(out) + 1
        if ((rk in novel_slots and p_nov >= 0.15) or iu >= len(known_u)) and ic < len(novel_u):
            out.append(novel_u[ic]); ic += 1; stat["n_novel"] += 1
        elif iu < len(known_u):
            out.append(known_u[iu]); iu += 1
        else:
            break
    return out[:k_out], stat
