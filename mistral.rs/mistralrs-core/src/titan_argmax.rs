//! Row argmax over many blocks per row: candle's runs one block a row, which leaves most SMs idle on a few long
//! vocabulary rows.

#[cfg(feature = "cuda")]
const SRC: &str = r#"
// order-preserving key: larger value first, then the lower index
__device__ __forceinline__ unsigned long long key_of(float v, unsigned idx) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (0xffffffffu - idx);
}
template <typename T> __device__ __forceinline__ float load_f(const T* p);
template <> __device__ __forceinline__ float load_f<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float load_f<unsigned short>(const unsigned short* p) {
    return __uint_as_float((unsigned)*p << 16);
}
template <typename T>
__device__ void part(const T* x, unsigned long long* parts, int cols, int chunk) {
    const int row = blockIdx.y, c0 = blockIdx.x * chunk, c1 = min(cols, c0 + chunk);
    const T* xr = x + (size_t)row * cols;
    unsigned long long best = 0;
    for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
        const unsigned long long k = key_of(load_f<T>(xr + c), (unsigned)c);
        best = k > best ? k : best;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long k = __shfl_xor_sync(0xffffffffu, best, o);
        best = k > best ? k : best;
    }
    __shared__ unsigned long long sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x < 32) {
        best = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0;
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned long long k = __shfl_xor_sync(0xffffffffu, best, o);
            best = k > best ? k : best;
        }
        if (threadIdx.x == 0) parts[(size_t)row * gridDim.x + blockIdx.x] = best;
    }
}
extern "C" __global__ void titan_argmax_part_f32(const float* x, unsigned long long* parts, int cols, int chunk) {
    part<float>(x, parts, cols, chunk);
}
extern "C" __global__ void titan_argmax_part_bf16(const unsigned short* x, unsigned long long* parts, int cols, int chunk) {
    part<unsigned short>(x, parts, cols, chunk);
}
// one warp a row over its chunk keys
extern "C" __global__ void titan_argmax_final(const unsigned long long* parts, unsigned* out, int nparts) {
    const int row = blockIdx.x;
    unsigned long long best = 0;
    for (int i = threadIdx.x; i < nparts; i += 32) {
        const unsigned long long k = parts[(size_t)row * nparts + i];
        best = k > best ? k : best;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long k = __shfl_xor_sync(0xffffffffu, best, o);
        best = k > best ? k : best;
    }
    if (threadIdx.x == 0) out[row] = 0xffffffffu - (unsigned)(best & 0xffffffffu);
}
"#;

#[cfg(feature = "cuda")]
fn ptx() -> candle_core::Result<&'static str> {
    use std::sync::OnceLock;
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    PTX.get_or_init(|| {
        candle_core::cuda_backend::cudarc::nvrtc::safe::compile_ptx_with_opts(SRC, Default::default())
            .map(|p| p.to_src())
            .map_err(|e| format!("{e:?}"))
    })
    .as_ref()
    .map(String::as_str)
    .map_err(|e| candle_core::Error::msg(format!("titan_argmax NVRTC compile failed: {e}")))
}

/// Columns one block of the first pass scans.
#[cfg(feature = "cuda")]
const CHUNK: usize = 2048;
/// Threads of a first-pass block.
#[cfg(feature = "cuda")]
const THREADS: u32 = 256;

/// `x.argmax(D::Minus1)` (U32, the last dim dropped), ties to the lowest index; candle's argmax off CUDA or for
/// other dtypes.
pub(crate) fn argmax_last(x: &candle_core::Tensor) -> candle_core::Result<candle_core::Tensor> {
    #[cfg(feature = "cuda")]
    if let candle_core::Device::Cuda(dev) = x.device() {
        use candle_core::cuda::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda::WrapErr;
        use candle_core::DType;
        if matches!(x.dtype(), DType::F32 | DType::BF16) && x.rank() >= 1 {
            let x = x.contiguous()?;
            let dims = x.dims();
            let cols = dims[dims.len() - 1];
            let rows = x.elem_count() / cols.max(1);
            if rows > 0 && cols > 0 {
                let nparts = cols.div_ceil(CHUNK);
                let parts = unsafe { dev.alloc::<u64>(rows * nparts)? };
                let out = unsafe { dev.alloc::<u32>(rows)? };
                let x_p = crate::models::titan_graph::dptr(&x)?;
                use candle_core::cuda::cudarc::driver::DevicePtr;
                let stream = dev.cuda_stream();
                let (parts_p, _pg) = parts.device_ptr(&stream);
                let (out_p, _og) = out.device_ptr(&stream);
                let (parts_p, out_p) = (parts_p as u64, out_p as u64);
                let name = if x.dtype() == DType::F32 { "titan_argmax_part_f32" } else { "titan_argmax_part_bf16" };
                let f = dev.get_or_load_custom_func(name, "titan_argmax", ptx()?)?;
                let (cols_i, chunk_i, np_i) = (cols as i32, CHUNK as i32, nparts as i32);
                let mut b = f.builder();
                b.arg(&x_p).arg(&parts_p).arg(&cols_i).arg(&chunk_i);
                let cfg = LaunchConfig { grid_dim: (nparts as u32, rows as u32, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
                unsafe { b.launch(cfg) }.w()?;
                let f = dev.get_or_load_custom_func("titan_argmax_final", "titan_argmax", ptx()?)?;
                let mut b = f.builder();
                b.arg(&parts_p).arg(&out_p).arg(&np_i);
                let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
                unsafe { b.launch(cfg) }.w()?;
                drop(_pg);
                drop(_og);
                let shape = candle_core::Shape::from(&dims[..dims.len() - 1]);
                let storage = candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone());
                return Ok(candle_core::Tensor::from((candle_core::Storage::Cuda(storage), shape)));
            }
        }
    }
    x.argmax(candle_core::D::Minus1)
}
