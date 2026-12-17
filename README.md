<div align="center">

<img src="assets/banner.png" alt="Finding unknown molecules from how they shatter" width="100%">

# CASMI 2026: 8th Place Solution (Solo Gold)

[![Kaggle](https://img.shields.io/badge/Kaggle-8th%20of%207%2C424%20(Solo%20Gold)-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
[![Checkpoints](https://img.shields.io/badge/Kaggle-Lean%20Checkpoints-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/datasets/drhabib/casmi26-lean-checkpoints)
[![Blog](https://img.shields.io/badge/Blog-Walkthrough-f08a5d?style=for-the-badge)](https://drhb.github.io/blog/posts/casmi-2026/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4fd0a0?style=for-the-badge)](LICENSE)

**One-model-per-step pipeline for identifying molecules from tandem mass spectra**

</div>

---

This repository holds the lean version of my 8th-place solution (out of 7,424 teams, solo gold, **0.453** private MRR@25) to Enveda's [CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) on Kaggle.

My competition submission used multi-fold/multi-seed ensembles. Here I keep one model per step (~60–75 minutes on one T4 GPU), matching the [blog post](https://drhb.github.io/blog/posts/casmi-2026/).

## Pipeline

```
spectrum ─┬─> FormulaMS + ScratchEncoder ─> known shortlist (library + 91M catalogue) ─┐
          │                                                                            ├─> PathDAG ─> SpecSet ─> JointTier ─> top 25
          └─> Spec2Mol (decoder) ─────────> unseen candidates ─────────────────────────┘
```

| Step | Module | Checkpoint | Parameters | Est. T4 min | Private MRR@25 |
|---|---|---|---:|---:|---:|
| Retrieve | [`formula.py`](casmi26/formula.py), [`encoder.py`](casmi26/encoder.py) | `formulams.pt`, `spec_encoder.pt` | 38.4M + 43.3M | 15–20 | – |
| Write | [`decoder.py`](casmi26/decoder.py) | `spec2mol.pt` | 142.2M | 12–15 | 0.059 alone |
| Simulate | [`pathdag.py`](casmi26/pathdag.py), [`pathdag_graph.py`](casmi26/pathdag_graph.py) | `pathdag.pt` | 34.05M | 25–30 | 0.365 |
| Compare | [`specset.py`](casmi26/specset.py) | `specset.pt` | 0.81M | ~3 | 0.442 |
| Finalize | [`joint_tier.py`](casmi26/joint_tier.py) | `joint_tier.json` | – | ~5 | **0.453** |

Stage Private MRR@25 values come from Kaggle offline submissions with later stages switched off (`0.059` = decoder's new molecules only, `0.365` = forward simulator without new molecules, `0.442` = + SpecSet without new molecules, `0.453` = + JointTier).

## Checkpoints

The six lean checkpoints (one file per step, 577 MB total) are hosted separately in the Kaggle dataset [`drhabib/casmi26-lean-checkpoints`](https://www.kaggle.com/datasets/drhabib/casmi26-lean-checkpoints) *(currently private)*:

| File | Model | Size | SHA256 (prefix) |
|---|---|---:|---|
| `formulams.pt` | `FormulaMS` (FP16) | 73 MB | `a49f4c30` |
| `spec_encoder.pt` | `ScratchEncoder` | 165 MB | `d27b12f9` |
| `spec2mol.pt` | `Spec2Mol` (FP16) | 271 MB | `3c6802b7` |
| `pathdag.pt` | `PathDAGModel` (FP16) | 65 MB | `6acb2051` |
| `specset.pt` | `SpecSetModel` (FP16) | 1.6 MB | `9b7a8ae8` |
| `joint_tier.json` | `JointTier` bundle | 1.7 KB | `9e22ebc6` |

```bash
kaggle datasets download -d drhabib/casmi26-lean-checkpoints
```

## Install and check

```bash
git clone https://github.com/DrHB/casmi26-8th-place-solution.git
cd casmi26-8th-place-solution
pip install -e ".[dev]"
pytest -v tests/test_smoke.py
```

Add `.[chem]` (or install `rdkit`) to run graph featurization and tautomer canonicalization tests.

## Links

- Blog post: [Finding unknown molecules from how they shatter](https://drhb.github.io/blog/posts/casmi-2026/)
- Competition: [Enveda CASMI 2026 on Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
- Checkpoints: [`drhabib/casmi26-lean-checkpoints`](https://www.kaggle.com/datasets/drhabib/casmi26-lean-checkpoints)
- Follow-up work: [PathDAG](https://github.com/DrHB/PathDAG) and ARBITER-MS (preprint soon)

## Data and license

Trained on open MS/MS libraries and public chemical catalogues (no NIST, no PubMed or citation-count popularity features). Released under the [MIT License](LICENSE).
