"""Lean five-step inference pipeline for CASMI 2026."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .encoder import FPHead, ScratchEncoder
from .formula import FormulaMS
from .decoder import Spec2Mol
from .joint_tier import interleave_candidates
from .pathdag import PathDAGModel, cemix_ot_simplex, parse_observed_spectrum
from .specset import SpecSetModel, augment_bag_features, build_peak_cand_matrix


@dataclass
class LeanPipeline:
    """One-model-per-step inference pipeline: retrieve -> write -> simulate -> compare -> interleave."""

    formula_model: FormulaMS
    spec_encoder: ScratchEncoder
    fp_head: FPHead
    decoder: Spec2Mol
    simulator: PathDAGModel
    specset: SpecSetModel
    joint_bundle: dict[str, Any]

    def encode_query(
        self,
        mz: torch.Tensor,
        it: torch.Tensor,
        npk: torch.Tensor,
        prec: torch.Tensor,
        meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step 1: embed query spectrum and predict 2,048-bit fingerprint for library/catalogue search."""
        g, _ = self.spec_encoder(mz, it, npk, prec, meta)
        return self.fp_head(g)

    def score_candidates(
        self,
        obs_mzs: np.ndarray,
        obs_ints: np.ndarray,
        cand_preds_ce: list[list[tuple[np.ndarray, np.ndarray] | None]],
        cand_raw_feats: np.ndarray,
        feat_mu: np.ndarray,
        feat_sd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Steps 3 & 4: combine 5-energy simulator matches and run SpecSet across the shortlist."""
        obs_parsed = parse_observed_spectrum(obs_mzs, obs_ints)
        sim_scores, alpha = cemix_ot_simplex(cand_preds_ce, obs_parsed)
        ce_best = int(np.argmax(alpha))
        rep_preds = [c[ce_best] for c in cand_preds_ce]
        pk_mat = build_peak_cand_matrix((obs_parsed[0], obs_parsed[1].astype(np.float32)), rep_preds)
        c_feat = augment_bag_features(cand_raw_feats[None], feat_mu, feat_sd)
        with torch.no_grad():
            logits = self.specset(torch.from_numpy(c_feat), torch.from_numpy(pk_mat[None])).squeeze(0).numpy()
        return logits, sim_scores

    def finalize_top25(
        self,
        known_items: list[dict],
        novel_items: list[dict],
        lib_sim_top: float,
        specset_p_none: float,
    ) -> tuple[list[dict], dict]:
        """Step 5: decide whether a known catalogue candidate or a newly generated one ranks first."""
        return interleave_candidates(known_items, novel_items, lib_sim_top, specset_p_none, self.joint_bundle, k_out=25)
