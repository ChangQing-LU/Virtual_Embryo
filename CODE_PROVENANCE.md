# Code provenance and scope

This table maps the imported source paths to their original HPC56 locations under `/home/share/huadjyin/home/c-zhaochenyu/`.

| Repository path | Original path |
|---|---|
| `T1/t1_v7_full_forward_breakthrough` | `yulu/t1_v7_full_forward_breakthrough` |
| `T1/t1_v8_final_performance_sprint` | `yulu/t1_v8_final_performance_sprint` |
| `T1/T1_V10_ALPHA_D3_80_SPRINT` | `yulu/T1_V10_ALPHA_D3_80_SPRINT` |
| `T1/T1_V13_ALPHA_D3_LCMT` | `yulu/T1_V13_ALPHA_D3_LCMT` |
| `T2/spatial_jepa_20261105_v1` | `projects/T2/spatial_jepa_20261105_v1` |
| `T2/submission_build_20261106_v1` | `projects/T2/submission_build_20261106_v1` |
| `T3/ctrltrans` | `arginine/ctrltrans` (selected V328–V330 scripts and configs) |
| `T3/t3_p3_final_breakthrough_20261119` | `projects/t3_p3_final_breakthrough_20261119` (final baseline source only) |
| `T3/t3_p3_final_submission_sprint` | `projects/t3_p3_final_submission_sprint` (source and frozen configuration only) |

**T1.** The officially scored T1:test file was `ALPHA_L1_D3_H4_EXPLORATORY`. The final submission record is outside this source-only repository. Historical H2 ablations are development evidence; the official test receipt does not isolate D3's contribution.

**T2.** The 6 November build selected an embryo JEPA route and heart PCA/O037 routes. Its five-file build contains validation and P3 test targets, but the source snapshot excludes all generated files and weights. Later experimental directories are not silently merged into this frozen build.

**T3.** The final P3 sprint selected B1 V330 WT decoding as a safe fallback, while its research decision was `NO_GO` for target-specific Ctnnb1 transfer. The final sprint recorded local format readiness, not an official score or proof of team submission. The included `rebuild_safe.py` explicitly states that it replays frozen WT caches and is not full training from raw inputs.

The T1 V10 and V13 directories were symlinks to `/var/tmp` on HPC56. This repository stores the source files reached through those links as regular files. Source hashes are recorded in `SOURCE_SHA256.txt`; historical training-commit identity is not inferred from a later Git HEAD.
