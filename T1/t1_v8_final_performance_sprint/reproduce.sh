#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
v8_python=/home/share/huadjyin/home/c-zhaochenyu/miniforge3/envs/nicheflow/bin/python
case "${1:-verify}" in
  verify)
    exec "$v8_python" -B src/verify_delivery.py
    ;;
  resume)
    # Only missing work executes. Existing sealed packets/receipts stay unchanged.
    # Generation commands with exclusive output tables are run only before their completion marker.
    if [[ ! -f predictions/H2/ALPHA_D3.seal.json ]]; then
      "$v8_python" -B -u src/emission_factorial.py generate
    fi
    "$v8_python" -B -u src/emission_factorial.py score
    for v8_window in H3 H1; do
      if [[ ! -f evidence/${v8_window}_HORIZON_GENERATION.csv ]]; then
        "$v8_python" -B -u src/d3_cross_horizon.py generate --window "$v8_window"
      fi
      "$v8_python" -B -u src/d3_cross_horizon.py score --window "$v8_window"
    done
    if [[ ! -f predictions/H2/FULL_D3_MEAN_CONTROL.seal.json ]]; then
      "$v8_python" -B -u src/d3_mechanism.py generate
    fi
    "$v8_python" -B -u src/d3_mechanism.py score
    if [[ ! -f evidence/D3_MECHANISM.csv ]]; then
      "$v8_python" -B -u src/d3_mechanism.py diagnose
    fi
    if [[ ! -f evidence/ALPHA_SELECTION_SEED_AUDIT.csv ]]; then
      "$v8_python" -B -u src/alpha_stability.py generate
    fi
    "$v8_python" -B -u src/alpha_stability.py score
    if [[ ! -f manifests/H4_GENERATION_COMPLETE.json ]]; then
      "$v8_python" -B -u src/h4_exploratory.py
    fi
    "$v8_python" -B -u src/materialize_h2.py
    if [[ ! -f manifests/FINAL_DECISION.json ]]; then
      "$v8_python" -B -u src/summarize_v8.py
    fi
    ;;
  *) echo 'Usage: ./reproduce.sh [verify|resume]' >&2; exit 2;;
esac
