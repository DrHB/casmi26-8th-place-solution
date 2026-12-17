<div align="center">

<img src="assets/banner.png" alt="Finding unknown molecules from how they shatter" width="100%">

# CASMI 2026: 8th Place Solution (Solo Gold)

[![Kaggle](https://img.shields.io/badge/Kaggle-8th%20of%207%2C424%20(Solo%20Gold)-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
[![Blog](https://img.shields.io/badge/Blog-Walkthrough-f08a5d?style=for-the-badge)](https://drhb.github.io/blog/posts/casmi-2026/)
[![Checkpoints](https://img.shields.io/badge/Kaggle-Lean%20Checkpoints-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/datasets/drhabib/casmi26-lean-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-4fd0a0?style=for-the-badge)](LICENSE)

**Molecule identification from tandem mass spectra: lean pipeline + full 8th-place ensemble**

</div>

---

This repository contains two parts of my 8th-place solution (out of 7,424 teams, solo gold, **0.453** private MRR@25) to Enveda's [CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) on Kaggle:

1. **Lean pipeline ([`casmi26/`](casmi26/))** — one model per step (~60–75 minutes estimated on one T4 GPU), matching the walkthrough in the [blog post](https://drhb.github.io/blog/posts/casmi-2026/), with checkpoints in [`drhabib/casmi26-lean-checkpoints`](https://www.kaggle.com/datasets/drhabib/casmi26-lean-checkpoints) *(private for now)*.
2. **Full 8th-place ensemble ([`ensemble/`](ensemble/))** — the exact multi-fold / multi-seed Kaggle submission (`casmi-v21-apex`, ~7.5h on one T4 GPU) that produced **0.453** private / **0.506** public MRR@25, including the frozen notebooks, runtime modules, and links to all mounted Kaggle kernels and datasets *(private until release)*.

## Lean pipeline (`casmi26/`)

```
spectrum ─┬─> FormulaMS + ScratchEncoder ─> known shortlist (library + 91M catalogue) ─┐
          │                                                                            ├─> PathDAG ─> SpecSet ─> JointTier ─> top 25
          └─> Spec2Mol (decoder) ─────────> unseen candidates ─────────────────────────┘
```

| Step | Module | Checkpoint | Parameters | Est. T4 min |
|---|---|---|---:|---:|
| Retrieve | [`formula.py`](casmi26/formula.py), [`encoder.py`](casmi26/encoder.py) | `formulams.pt`, `spec_encoder.pt` | 38.4M + 43.3M | 15–20 |
| Write | [`decoder.py`](casmi26/decoder.py) | `spec2mol.pt` | 142.2M | 12–15 |
| Simulate | [`pathdag.py`](casmi26/pathdag.py), [`pathdag_graph.py`](casmi26/pathdag_graph.py) | `pathdag.pt` | 34.05M | 25–30 |
| Compare | [`specset.py`](casmi26/specset.py) | `specset.pt` | 0.81M | ~3 |
| Finalize | [`joint_tier.py`](casmi26/joint_tier.py) | `joint_tier.json` | – | ~5 |

The six lean checkpoints (`577 MB` total) live in [`drhabib/casmi26-lean-checkpoints`](https://www.kaggle.com/datasets/drhabib/casmi26-lean-checkpoints) *(private for now)*: `formulams.pt` (`73 MB`), `spec_encoder.pt` (`165 MB`), `spec2mol.pt` (`271 MB`), `pathdag.pt` (`65 MB`), `specset.pt` (`1.6 MB`), and `joint_tier.json` (`1.7 KB`). A standalone 1-model-per-step submission has not been run on Kaggle separately; all measured Private LB scores below come from the full ensemble and its stage ablations.

## Full 8th-place ensemble & scores (`ensemble/`)

Full notebooks, exact 19-dataset manifests, and runtime modules live in [`ensemble/`](ensemble/README.md). Compared with the lean pipeline, the competition submission ensembles multiple folds/seeds per stage and adds `GLACIER-IsoCL`, `ICEBERG-IsoCL`, `DreaMS` cross-modal aligners, `SubFormDuel`, and a 12-model `SpecSet` + `JointTier`.

Measured offline submissions on Kaggle's hidden test set (`MRR@25`, no popularity features):

| Submission / Kaggle kernel *(private until release)* | What ran | Public | Private |
|---|---|---:|---:|
| [`drhabib/casmi-pm-ablate-align-only`](https://www.kaggle.com/code/drhabib/casmi-pm-ablate-align-only) | Cross-modal aligners only, no new molecules | 0.375 | 0.323 |
| [`drhabib/casmi-pm-ablate-scratch-only`](https://www.kaggle.com/code/drhabib/casmi-pm-ablate-scratch-only) | From-scratch models only (no DreaMS, GLACIER, or ICEBERG weights) | 0.404 | 0.358 |
| [`drhabib/casmi-pm-ablate-phys-only`](https://www.kaggle.com/code/drhabib/casmi-pm-ablate-phys-only) | Forward simulators only, no new molecules | 0.401 | 0.365 |
| [`drhabib/casmi-pm-ablate-u2-only`](https://www.kaggle.com/code/drhabib/casmi-pm-ablate-u2-only) | + `SpecSet` and blending, no new molecules | 0.489 | 0.442 |
| [`drhabib/casmi-v21-fortress`](https://www.kaggle.com/code/drhabib/casmi-v21-fortress) | Full ensemble, Rank 1 locked to known catalogue (Pick A) | 0.506 | 0.451 |
| [**`drhabib/casmi-v21-apex`**](https://www.kaggle.com/code/drhabib/casmi-v21-apex) | **Full ensemble with `JointTier` — 8th place, solo gold (Pick B)** | **0.506** | **0.453** |
| [`drhabib/casmi-probe-c3-v20`](https://www.kaggle.com/code/drhabib/casmi-probe-c3-v20) | Novel-molecule decoder only | 0.045 | 0.059 |

## Install and smoke check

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
- Lean checkpoints: [`drhabib/casmi26-lean-checkpoints`](https://www.kaggle.com/datasets/drhabib/casmi26-lean-checkpoints)
- Full 8th-place kernel: [`drhabib/casmi-v21-apex`](https://www.kaggle.com/code/drhabib/casmi-v21-apex)
- Follow-up work: [PathDAG](https://github.com/DrHB/PathDAG) and ARBITER-MS (preprint soon)

## Data and license

Trained on open MS/MS libraries and public chemical catalogues (no NIST, no PubMed or citation-count popularity features). Released under the [MIT License](LICENSE).
