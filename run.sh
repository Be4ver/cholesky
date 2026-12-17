#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
exec python3 -u benchmark.py "$@"
