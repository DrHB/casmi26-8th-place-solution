<div align="center">

<img src="assets/banner.png" alt="Finding unknown molecules from how they shatter" width="100%">

# CASMI 2026: 8th Place Solution (Solo Gold)

[![Kaggle](https://img.shields.io/badge/Kaggle-8th%20of%207%2C424%20(Solo%20Gold)-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
[![Blog](https://img.shields.io/badge/Blog-Walkthrough-f08a5d?style=for-the-badge)](https://drhb.github.io/blog/posts/casmi-2026/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4fd0a0?style=for-the-badge)](LICENSE)

**One-model-per-step pipeline for identifying molecules from tandem mass spectra**

</div>

---

This repository holds the lean version of my 8th-place solution (out of 7,424 teams, solo gold, **0.453** private MRR@25) to Enveda's [CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) on Kaggle.

My competition submission combined ensembles of multiple folds and seeds. The code here keeps one model per step (~60–75 minutes on a single T4 GPU, no checkpoints included) and matches the walkthrough in the [blog post](https://drhb.github.io/blog/posts/casmi-2026/). Pushing the two main pieces further on MassSpecGym led to two standalone open systems: [PathDAG](https://github.com/DrHB/PathDAG) (forward simulator) and **ARBITER-MS** (retrieval and open-set ranking, preprint soon).

## Pipeline

```
spectrum ─┬─> FormulaMS + ScratchEncoder ─> known shortlist (library + 91M catalogue) ─┐
          │                                                                            ├─> PathDAG ─> SpecSet ─> JointTier ─> top 25
          └─> Spec2Mol (decoder) ─────────> unseen candidates ─────────────────────────┘
```

| Step | Module | Role | Parameters | Est. T4 min | Private MRR@25 |
|---|---|---|---:|---:|---:|
| Retrieve | [`formula.py`](casmi26/formula.py), [`encoder.py`](casmi26/encoder.py) | `FormulaMS` predicts the formula; `ScratchEncoder` searches 2.54M measured spectra and 91M molecules | 38.4M + 43.3M | 15–20 | – |
| Write | [`decoder.py`](casmi26/decoder.py) | `Spec2Mol` writes molecules absent from the catalogue and edits close matches | 142.2M | 12–15 | 0.059 alone |
| Simulate | [`pathdag.py`](casmi26/pathdag.py), [`pathdag_graph.py`](casmi26/pathdag_graph.py) | `PathDAG` predicts spectra across five collision energies from the molecular cleavage graph | 34.05M | 25–30 | 0.365 |
| Compare | [`specset.py`](casmi26/specset.py) | `SpecSet` scores all candidates together over observed peaks and missing predicted peaks | 0.81M | ~3 | 0.442 |
| Finalize | [`joint_tier.py`](casmi26/joint_tier.py) | `JointTier` decides whether a known molecule or a newly generated one goes first | – | ~5 | **0.453** |

## What moved the score

Measured with real offline submissions on Kaggle's hidden private test set (`MRR@25`):

| Submission (all offline, no popularity features) | Public | Private | vs. final |
|---|---:|---:|---:|
| Cross-modal aligners only, no new molecules | 0.375 | 0.323 | −0.130 |
| From-scratch models only (no DreaMS, GLACIER, or ICEBERG weights) | 0.404 | 0.358 | −0.095 |
| Forward simulators only, no new molecules | 0.401 | 0.365 | −0.088 |
| + SpecSet and blending, no new molecules | 0.489 | 0.442 | −0.011 |
| **Full system with JointTier (8th place, solo gold)** | **0.506** | **0.453** | **final** |
| Looser gate for new molecules (not selected) | 0.508 | 0.441 | −0.012 |
| Decoder's new molecules only | 0.045 | 0.059 | – |

## Repository layout

- `casmi26/chem.py` — mass calculation, adduct parsing, tautomer cleanup, Morgan fingerprints
- `casmi26/formula.py` — `FormulaEnum`, sub-formula peak annotator, and `FormulaMS`
- `casmi26/encoder.py` — `ScratchEncoder`, `FPHead`, and `MassHeadTree`
- `casmi26/decoder.py` — `Spec2Mol` Perceiver + RoPE SwiGLU SMILES decoder
- `casmi26/pathdag_graph.py` — 8-dim bond descriptors and cleavage DAG builder
- `casmi26/pathdag.py` — `PathDAGModel` and 5-energy mixture scoring
- `casmi26/specset.py` — `SpecSetModel` (44 observed + 24 missing-peak columns) and prior adaptation
- `casmi26/joint_tier.py` — symmetric comparator and top-25 interleaver
- `casmi26/pipeline.py` — `LeanPipeline` wrapper tying the stages together
- `tests/test_smoke.py` — CPU forward-pass checks for all modules

## Install and check

```bash
git clone https://github.com/DrHB/casmi26-8th-place-solution.git
cd casmi26-8th-place-solution
pip install -e ".[dev]"
pytest -v tests/test_smoke.py
```

Add `.[chem]` (or install `rdkit`) to run graph featurization and tautomer canonicalization tests as well.

## Links

- Blog post: [Finding unknown molecules from how they shatter](https://drhb.github.io/blog/posts/casmi-2026/)
- Competition: [Enveda CASMI 2026 on Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
- Follow-up simulator: [DrHB/PathDAG](https://github.com/DrHB/PathDAG)
- Follow-up retrieval & ranking: ARBITER-MS (preprint soon)

## Data and license

Trained strictly on open MS/MS libraries and public chemical catalogues (no NIST, no PubMed or citation-count popularity features). Released under the [MIT License](LICENSE).
