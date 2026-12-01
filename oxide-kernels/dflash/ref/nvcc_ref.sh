#!/bin/bash
# nvcc 13.3 build of mistral.rs v0.9.4 mistralrs-core/src/cuda/{dflash_context,dflash_selector,dynamic_conv,sort}.cu with
# mistralrs-core/build.rs's flags (sm_120a, fast-math, per-thread default stream): the gate's reference.
# Every exported C launcher is renamed ref_<name>. usage: nvcc_ref.sh <mistralrs-core dir>
set -euo pipefail
src=$1; out=$(cd "$(dirname "$0")" && pwd)
F="-std=c++17 -O3 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__ --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math --compiler-options -fPIC -gencode=arch=compute_120a,code=sm_120a --default-stream per-thread -allow-unsupported-compiler"
objs=()
for s in dflash_context dflash_selector dynamic_conv sort; do
  /usr/local/cuda/bin/nvcc $F -c -o $out/$s.o $src/src/cuda/$s.cu
  /usr/local/cuda/bin/nvcc $F --ptx -o $out/$s.ptx $src/src/cuda/$s.cu
  redef=$(nm -g --defined-only $out/$s.o | awk '$2=="T" && $3 !~ /^_Z/ {printf "--redefine-sym=%s=ref_%s ", $3, $3}')
  objcopy $redef $out/$s.o $out/$s.ref.o
  objs+=($out/$s.ref.o)
done
rm -f $out/libref_dflash.a; ar rcs $out/libref_dflash.a "${objs[@]}"
