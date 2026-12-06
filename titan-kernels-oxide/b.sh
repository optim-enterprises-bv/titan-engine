#!/bin/bash
cd $HOME/src/titan-engine/titan-kernels-oxide
export CUDA_OXIDE_BACKEND=$HOME/src/titan-engine/cuda-oxide-fast/librustc_codegen_cuda.so
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 env CARGO_BUILD_JOBS=2 LIBCLANG_PATH=/usr/lib64/rocm/llvm/lib BINDGEN_EXTRA_CLANG_ARGS=-I/usr/lib64/rocm/llvm/lib/clang/20/include cargo oxide build --arch sm_120 > build.log 2>&1
rc=$?
grep -E "^error|^warning: unused|not unrolled" -A12 build.log | head -80
echo "build rc=$rc"
