//! Row writes at a position read from device memory: a CUDA graph captured once appends KV-cache and
//! indexer-key rows at whatever position the step it replays for is at.

#[cfg(feature = "cuda")]
const SRC: &str = r#"
// rows r of src (heads, rows, row_bytes) to rows base[0] + r of dst (heads, cap, row_bytes); rows past cap are dropped
extern "C" __global__ void titan_put_rows(char* dst, const char* src, const unsigned int* base, int rows, int row_words,
                                          int cap) {
    const int h = blockIdx.z, r = blockIdx.y;
    const long long pos = (long long)base[0] + r;
    if (pos >= cap) return;
    const unsigned int* s = (const unsigned int*)src + ((long long)h * rows + r) * row_words;
    unsigned int* d = (unsigned int*)dst + ((long long)h * cap + pos) * row_words;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < row_words; i += gridDim.x * blockDim.x) {
        d[i] = s[i];
    }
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
    .map_err(|e| candle_core::Error::msg(format!("titan_dynput NVRTC compile failed: {e}")))
}

/// Threads per block of `titan_put_rows`.
#[cfg(feature = "cuda")]
const THREADS: usize = 64;

/// Write `src` into `dst` along `dim` at the position `base` (U32, first element) holds: `dst` and `src` contiguous,
/// equal in every dim but `dim`; dims before `dim` are heads, the rest one row. Rows past `dst`'s length are dropped.
#[cfg(feature = "cuda")]
pub(crate) fn put_rows(dst: &candle_core::Tensor, src: &candle_core::Tensor, base: &candle_core::Tensor, dim: usize) -> candle_core::Result<()> {
    use crate::models::titan_graph::dptr;
    use candle_core::cuda::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda::WrapErr;
    let candle_core::Device::Cuda(dev) = dst.device() else {
        candle_core::bail!("titan_dynput: CUDA only");
    };
    let (dd, sd) = (dst.dims(), src.dims());
    if !dst.is_contiguous() || !src.is_contiguous() || dst.dtype() != src.dtype() || dd.len() != sd.len() || dim >= dd.len() {
        candle_core::bail!("titan_dynput: dst {:?} {:?} vs src {:?} {:?} along {dim}", dd, dst.dtype(), sd, src.dtype());
    }
    if dd.iter().zip(sd).enumerate().any(|(i, (a, b))| i != dim && a != b) {
        candle_core::bail!("titan_dynput: dst {dd:?} and src {sd:?} differ beyond dim {dim}");
    }
    if base.dtype() != candle_core::DType::U32 || !base.is_contiguous() {
        candle_core::bail!("titan_dynput: base must be contiguous U32");
    }
    let heads: usize = dd[..dim].iter().product();
    let row_bytes = dd[dim + 1..].iter().product::<usize>() * dst.dtype().size_in_bytes();
    if row_bytes % 4 != 0 {
        candle_core::bail!("titan_dynput: {row_bytes}-byte rows (4-byte multiples only)");
    }
    let (rows, cap, words) = (sd[dim], dd[dim], row_bytes / 4);
    if rows == 0 {
        return Ok(());
    }
    let (d_p, s_p, b_p) = (dptr(dst)?, dptr(src)?, dptr(base)?);
    let f = dev.get_or_load_custom_func("titan_put_rows", "titan_dynput", ptx()?)?;
    let (rows_i, words_i, cap_i) = (rows as i32, words as i32, cap as i32);
    let mut b = f.builder();
    b.arg(&d_p).arg(&s_p).arg(&b_p).arg(&rows_i).arg(&words_i).arg(&cap_i);
    let cfg = LaunchConfig { grid_dim: (words.div_ceil(THREADS) as u32, rows as u32, heads as u32), block_dim: (THREADS as u32, 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(cfg) }.w()?;
    Ok(())
}
