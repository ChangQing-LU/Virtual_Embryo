#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
V7_PYTHON=/home/share/huadjyin/home/c-zhaochenyu/miniforge3/envs/nicheflow/bin/python
case "$*" in
 ""|verify) "$V7_PYTHON" -B src/verify_delivery.py ;;
 resume) "$V7_PYTHON" -B -u src/run_suite.py ;;
 *) echo "usage: ./reproduce.sh [verify|resume]" >&2; exit 2 ;;
esac
