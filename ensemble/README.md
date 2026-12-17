# Full 8th-Place Ensemble (`casmi-v21-apex` / `casmi-v21-fortress`)

This folder holds the frozen Kaggle submission notebooks, kernel metadata, and inference runtime for the full competition ensemble (**0.453** private MRR@25, **0.506** public MRR@25, ~7.5 hours offline on one Kaggle Tesla T4 GPU).

While [`casmi26/`](../casmi26/) keeps one model per step for readability, the competition submissions ensemble multiple folds and seeds across all stages, include `GLACIER-IsoCL` and `ICEBERG-IsoCL` alongside [`PathDAG`](https://github.com/DrHB/PathDAG) ([paper](https://github.com/DrHB/PathDAG/blob/main/paper/PathDAG.pdf)), run `DreaMS` cross-modal aligners and `SubFormDuel`, and arbitrate candidates with a 12-checkpoint `SpecSet` ([`ARBITER-MS`](https://github.com/DrHB/ARBITER-MS), [paper](https://github.com/DrHB/ARBITER-MS/blob/main/paper/ARBITER-MS.pdf)) and `JointTier`.

## Notebooks and runtime

| File | Role |
|---|---|
| [`casmi-v21-apex.ipynb`](casmi-v21-apex.ipynb) | Final pick (`drhabib/casmi-v21-apex`, **0.453** private / **0.506** public) |
| [`casmi-v21-fortress.ipynb`](casmi-v21-fortress.ipynb) | Conservative Rank-1 catalogue-locked pick (`drhabib/casmi-v21-fortress`, **0.451** private / **0.506** public) |
| [`kernel-metadata-apex.json`](kernel-metadata-apex.json) | Kaggle kernel config and pinned 19 dataset mounts (`apex`) |
| [`kernel-metadata-fortress.json`](kernel-metadata-fortress.json) | Kaggle kernel config and pinned 19 dataset mounts (`fortress`) |
| [`runtime/`](runtime/) | Exact Python runtime modules packaged inside `drhabib/casmi-fm-v21-flagship` (`v21_round.py`, `v21_c3_rt.py`, `v21_rt.py`, `sitecustomize.py`) |

## Kaggle kernels *(private until release)*

- Final pick (`0.453` private / `0.506` public): [`drhabib/casmi-v21-apex`](https://www.kaggle.com/code/drhabib/casmi-v21-apex)
- Catalogue-locked pick (`0.451` private / `0.506` public): [`drhabib/casmi-v21-fortress`](https://www.kaggle.com/code/drhabib/casmi-v21-fortress)
- Novel-molecule-only probe (`0.059` private / `0.045` public): [`drhabib/casmi-probe-c3-v20`](https://www.kaggle.com/code/drhabib/casmi-probe-c3-v20)

## Mounted Kaggle datasets (`19` total, *private until release*)

These are the exact datasets mounted in [`kernel-metadata-apex.json`](kernel-metadata-apex.json) for offline execution:

| # | Kaggle Dataset | Role |
|---:|---|---|
| 1 | [`drhabib/casmi-fm-jointfull-v1`](https://www.kaggle.com/datasets/drhabib/casmi-fm-jointfull-v1) | Base encoder, reference bank, offline wheels |
| 2 | [`drhabib/casmi-fm-e1rr-v1`](https://www.kaggle.com/datasets/drhabib/casmi-fm-e1rr-v1) | Base candidate admission assets |
| 3 | [`drhabib/casmi-fm-full1w-v1`](https://www.kaggle.com/datasets/drhabib/casmi-fm-full1w-v1) | Base GLACIER simulator weights |
| 4 | [`drhabib/casmi-fm-genrr-v1`](https://www.kaggle.com/datasets/drhabib/casmi-fm-genrr-v1) | Base formula generator assets |
| 5 | [`drhabib/casmi-fm-pkg-r6union`](https://www.kaggle.com/datasets/drhabib/casmi-fm-pkg-r6union) | 91M known-molecule catalogue and base embeddings |
| 6 | [`drhabib/casmi-fm-pop-v1`](https://www.kaggle.com/datasets/drhabib/casmi-fm-pop-v1) | Base catalogue metadata *(popularity/citation files ignored at runtime)* |
| 7 | [`drhabib/casmi-fm-a0k150`](https://www.kaggle.com/datasets/drhabib/casmi-fm-a0k150) | Catalogue structure hashes |
| 8 | [`drhabib/casmi-fm-rebuild-delta`](https://www.kaggle.com/datasets/drhabib/casmi-fm-rebuild-delta) | Rebuilt base checkpoints |
| 9 | [`drhabib/casmi-fm-boost-v5`](https://www.kaggle.com/datasets/drhabib/casmi-fm-boost-v5) | `PathDAG`, `GLACIER`, `ICEBERG`, `FormulaMS`, `SpecCand`, library index |
| 10 | [`drhabib/casmi-fm-frontier-v1`](https://www.kaggle.com/datasets/drhabib/casmi-fm-frontier-v1) | `IsoCL` simulator and `Spec2Mol` checkpoints |
| 11 | [`drhabib/casmi-fm-v10`](https://www.kaggle.com/datasets/drhabib/casmi-fm-v10) | `GLACIER-IsoCL` and `SubFormDuel` checkpoints |
| 12 | [`drhabib/casmi-fm-probe-c3-v11a`](https://www.kaggle.com/datasets/drhabib/casmi-fm-probe-c3-v11a) | Novel-molecule candidate pools and templates |
| 13 | [`drhabib/casmi-fm-v10-1-surgical`](https://www.kaggle.com/datasets/drhabib/casmi-fm-v10-1-surgical) | `FormulaMS v7-NP` and `SubFormDuel v3` checkpoints |
| 14 | [`drhabib/casmi-fm-probe-c3-v11b`](https://www.kaggle.com/datasets/drhabib/casmi-fm-probe-c3-v11b) | `SpecCand v3-NP` and biosynthetic template library |
| 15 | [`drhabib/casmi-fm-probe-c3-v12`](https://www.kaggle.com/datasets/drhabib/casmi-fm-probe-c3-v12) | `SpecCand v4-NP` and `Spec2Mol v5` checkpoints |
| 16 | [`drhabib/casmi-fm-c3-v13`](https://www.kaggle.com/datasets/drhabib/casmi-fm-c3-v13) | `Spec2Mol v5.1` checkpoints |
| 17 | [`drhabib/casmi-fm-c3-v14`](https://www.kaggle.com/datasets/drhabib/casmi-fm-c3-v14) | `FormulaMS v8-NP` and `Spec2Mol v6` checkpoints |
| 18 | [`drhabib/casmi-fm-w11-models`](https://www.kaggle.com/datasets/drhabib/casmi-fm-w11-models) | `DreaMS` peak-graph cross-modal aligner ensembles |
| 19 | [`drhabib/casmi-fm-v21-flagship`](https://www.kaggle.com/datasets/drhabib/casmi-fm-v21-flagship) | `SpecSet`, `JointTier`, `Formula` meta-scorer, and `runtime/` bundle |

## Running on Kaggle

1. Ensure the 19 datasets above are accessible alongside the [`enveda-CASMI26-molecule-id-mass-spectra`](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) competition data.
2. Push or run [`casmi-v21-apex.ipynb`](casmi-v21-apex.ipynb) using [`kernel-metadata-apex.json`](kernel-metadata-apex.json) on a Kaggle **Nvidia Tesla T4** GPU with **Internet off** (~7.5h wall time).
3. The notebook verifies SHA256 manifests for all mounted datasets before running inference and writing `submission.csv`.
