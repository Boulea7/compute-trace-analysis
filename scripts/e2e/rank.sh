#!/usr/bin/env bash
# torchrun --no-python target: one capture per rank. usage: rank.sh <profiler> <outdir> <script> [args]
prof=$1 out=$2
shift 2
exec python -m cta profile "$prof" -o "$out/rank$RANK" --keep-raw -- python "$@"
