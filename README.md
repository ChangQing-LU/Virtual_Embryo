# Virtual Embryo 2026 source code

This repository preserves the final **source-code paths** used for the T1, T2, and T3 Virtual Embryo Challenge work on HPC56. It is a source snapshot, not a self-contained data or model-weight release. The original Python files are copied without edits so their hashes can be compared with the frozen HPC records in `SOURCE_SHA256.txt`.

## What is here

| Task | Source path in this repository | Final role |
|---|---|---|
| T1 | `T1/t1_v7_full_forward_breakthrough/src`, `T1/t1_v8_final_performance_sprint/src`, `T1/T1_V10_ALPHA_D3_80_SPRINT/src`, `T1/T1_V13_ALPHA_D3_LCMT/src` | Real-cell selection and state-conditional D3 covariance calibration. `T1_V13_ALPHA_D3_LCMT/src/champion_generator.py` records the exact champion recipe; V7/V8/V10 are inherited numerical and selection dependencies. |
| T2 | `T2/spatial_jepa_20261105_v1`, `T2/submission_build_20261106_v1` | Frozen spatial JEPA source, its `embryo_jepa` snapshot, public panel specs, and the five-file submission build. The embryo branch uses JEPA; the heart branches use the PCA/O037 strong-baseline route. |
| T3 | `T3/ctrltrans`, `T3/t3_p3_final_breakthrough_20261119`, `T3/t3_p3_final_submission_sprint` | V328–V330 WT/Mab source model and the final B1 WT-decoder safe-candidate rebuild. The final B1 is a zero-target-response fallback; it does not encode an identified Ctnnb1 effect. |

The `T1`, `T2`, and `T3` folders preserve their original subproject names. They are not one jointly trained model. See `CODE_PROVENANCE.md` for exact source mappings and interpretation limits.

## What is intentionally absent

No challenge H5AD data, hidden targets, released validation truth, prediction files, model checkpoints, cached cell matrices, submission credentials, API clients, scoring receipts, or experiment logs are included. These files are unnecessary for code review and may be subject to separate data-use terms. The included T2 panel files are public challenge specifications.

Some scripts contain absolute HPC56 paths and frozen hash assertions. This preserves the submitted research history but means the snapshot is **not directly runnable after cloning**. Reproducing the exact outputs requires the admitted source data, original frozen checkpoints and manifests, an environment matching the recorded numerical libraries, and path remapping. Do not bypass provenance or data-access checks merely to make a script run.

## Environment

The recorded HPC environment used Python 3.12 with NumPy, SciPy, pandas, anndata, h5py, scikit-learn, and PyTorch for neural branches. Numerical library threads were fixed for many runs. The original protocols in each task directory remain the authority for exact versions and run settings; no dependency installation or training was performed to prepare this repository.

## Data use and publication

The code authors retain their rights to their code under the [Challenge rules](https://virtualembryo.ai/challenge/rules). This repository does not grant a new license to the project-owned code; the vendored `veckit` copy retains its own license file. The Challenge states that use of its unpublished dataset in a publication or public presentation requires prior written approval from the data-generating team: see its [publication guidance](https://virtualembryo.ai/challenge/publish). This code-only release does not include that dataset or confer permission to redistribute it.

## Snapshot verification

`SOURCE_SHA256.txt` contains a SHA-256 digest for each imported file. Paths in that list refer to this repository. The digest verifies the copied source bytes, not the availability of data, checkpoints, or a complete end-to-end rerun.
