"""Lean 8th-place (solo gold) solution for Kaggle CASMI 2026."""

from .chem import canonicalize_tautomer, formula_mass, morgan_fp, neutral_mass, parse_adduct, parse_formula
from .decoder import Spec2Mol, decode_smiles, encode_formula, encode_smiles
from .encoder import FPHead, MassHeadTree, ScratchEncoder
from .formula import FormulaEnum, FormulaMS, annotate_full
from .joint_tier import SYM_CHANNELS, compute_union_zscores, delta_sym_pair, interleave_candidates, predict_open_set_p_novel
from .pathdag import PathDAGModel, build_pathdag_model, cemix_ot_simplex, parse_observed_spectrum, score_spectrum_pair
from .pathdag_graph import compute_bond_physics_8d, enumerate_connected_subgraphs_dag, featurize_molecule
from .pipeline import LeanPipeline
from .specset import SpecSetModel, augment_bag_features, build_ce_aligned_pred_spectrum, build_peak_cand_matrix, saerens_em_adapt

__all__ = [
    "FPHead",
    "FormulaEnum",
    "FormulaMS",
    "LeanPipeline",
    "MassHeadTree",
    "PathDAGModel",
    "SYM_CHANNELS",
    "ScratchEncoder",
    "Spec2Mol",
    "SpecSetModel",
    "annotate_full",
    "augment_bag_features",
    "build_ce_aligned_pred_spectrum",
    "build_pathdag_model",
    "build_peak_cand_matrix",
    "canonicalize_tautomer",
    "cemix_ot_simplex",
    "compute_bond_physics_8d",
    "compute_union_zscores",
    "decode_smiles",
    "delta_sym_pair",
    "encode_formula",
    "encode_smiles",
    "enumerate_connected_subgraphs_dag",
    "featurize_molecule",
    "formula_mass",
    "interleave_candidates",
    "morgan_fp",
    "neutral_mass",
    "parse_adduct",
    "parse_formula",
    "parse_observed_spectrum",
    "predict_open_set_p_novel",
    "saerens_em_adapt",
    "score_spectrum_pair",
]
