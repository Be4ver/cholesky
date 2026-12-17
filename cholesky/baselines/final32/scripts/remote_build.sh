#!/usr/bin/env bash
# Incremental build. Pass additional cache settings as arguments.
set -e
source "$(dirname -- "$0")/llt_env.sh"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLT_TRACE_PHASES=OFF "$@"
cmake --build build -j "${LLT_JOBS:-4}" --target llt_main test_llt_schedule
./build/test_llt_schedule
