#!/usr/bin/env bash
# Optional C++ adapters. Run build.sh first.
set -eo pipefail
cd "$(dirname "$0")/cholesky"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S api -B api/build -DCMAKE_BUILD_TYPE=Release
cmake --build api/build -j "${LLT_JOBS:-4}" --target llt_device_check
for p in dense8192 peak; do
    cmake -S api8192 -B "api8192/build-$p" -DCMAKE_BUILD_TYPE=Release -DLLT_VARIANT="$p"
    cmake --build "api8192/build-$p" -j "${LLT_JOBS:-4}" --target llt_direct_check
done
