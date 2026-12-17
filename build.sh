#!/usr/bin/env bash
# Run from a clean tree. Each project contains its own AscendC target.
set -eo pipefail
cd "$(dirname "$0")"
unset LLT_ROOT
for p in baselines/stream3 tuned/mix8192 baselines/final32 tuned/ref8192 peak/mix8192 dense8192/mix8192; do
    echo "Building $p"
    (cd "cholesky/$p" && bash scripts/remote_build.sh -DLLT_PRECISION=FP32)
done
