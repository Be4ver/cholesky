#!/usr/bin/env bash
# Source this file from the LLT runner scripts. The driver setup expects
# several environment variables to be unset on a fresh login.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
LLT_ROOT=${LLT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$LLT_ROOT"
mkdir -p input output
