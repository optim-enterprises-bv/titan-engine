//! Row-exact batched GGUF matvec (titan-engine M6).
//!
//! `plain_rows(w, xs)` computes `w @ xs^T` for 1..=8 activation rows with one launch whose every
//! row is bit-identical to `fast_mmvq::plain` on that row alone (the batch-1 MMVQ reduction:
//! 8 warps x 2 weight rows, same k split, same shared-memory handoff and butterfly per column),
//! while the weight rows are read once for all activation rows. The batch-2..8 MMVQ kernels split
//! the dot products differently and round differently; speculative verification must reproduce
//! the decode step exactly, hence this entry.
//!
//! The kernels are cuda-oxide (`titan-engine/oxide-kernels/mmvq-rows`, gated bit-identical against
//! nvcc's batch-1 `mmvq_gguf_*_plain_cuda1`), embedded as PTX and launched from Rust, so the nvcc
//! and the nvcc-free `oxide` builds share them. The activations are quantized by the same
//! `launch_mmvq_gguf_quantize_q8_1_*` launcher `fast_mmvq::plain` uses in either build.
//! Regenerate mmvq_rows_oxide.ptx with oxide-kernels/mmvq-rows/export_ptx.sh.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::{
    cuda::{
        cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg},
        CudaDevice, DeviceId, WrapErr,
    },
    quantized::{GgmlDType, QTensor},
    CudaStorage, DType, Device, Result, Shape, Storage, Tensor,
};

use super::ffi;
use crate::utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream};

const Q8_1_BLOCK_SIZE: usize = 32;
const Q8_1_TYPE_SIZE: usize = 36;
const MATRIX_ROW_PADDING: usize = 512;
pub const MAX_ROWS: usize = 8;

const PTX: &str = include_str!("mmvq_rows_oxide.ptx");
const MODULE: &str = "titan_mmvq_rows";

/// Kernel name suffix and index of the formats the rows kernels cover.
fn fmt_index(dtype: GgmlDType) -> Option<(usize, &'static str)> {
    Some(match dtype {
        GgmlDType::Q4_0 => (0, "q4_0"),
        GgmlDType::Q4_1 => (1, "q4_1"),
        GgmlDType::Q5_0 => (2, "q5_0"),
        GgmlDType::Q5_1 => (3, "q5_1"),
        GgmlDType::Q8_0 => (4, "q8_0"),
        GgmlDType::Q2K => (5, "q2_k"),
        GgmlDType::Q3K => (6, "q3_k"),
        GgmlDType::Q4K => (7, "q4_k"),
        GgmlDType::Q5K => (8, "q5_k"),
        GgmlDType::Q6K => (9, "q6_k"),
        _ => return None,
    })
}

type FnCache = Mutex<HashMap<(DeviceId, usize), CudaFunction>>;
static FNS: OnceLock<FnCache> = OnceLock::new();



fn rows_func(dev: &CudaDevice, fmt: (usize, &str), dst: (usize, &str), n: usize) -> Result<CudaFunction> {
    let key = (dev.id(), (fmt.0 * 3 + dst.0) * MAX_ROWS + n - 1);
    let mut map = FNS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    if let Some(f) = map.get(&key) {
        return Ok(f.clone());
    }
    let name = format!("mmvq_gguf_{}_{}_rows{n}", fmt.1, dst.1);
    let f = dev.get_or_load_custom_func(&name, MODULE, PTX)?.into_cuda_function();
    map.insert(key, f.clone());
    Ok(f)
}

/// Whether `plain_rows` handles this weight / activation pair.
pub fn supports(w: &QTensor, xs: &Tensor) -> bool {
    w.device().is_cuda() && fmt_index(w.dtype()).is_some() && matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32)
}

/// `w @ xs^T` for `xs` `[b, k]` or `[b, m, k]` with `b * m` rows in `1..=8`, each row exactly as
/// `fast_mmvq::plain` computes it alone. Output dtype = input dtype.
pub fn plain_rows(w: &QTensor, xs: &Tensor) -> Result<Tensor> {
    plain_rows_q8(w, &quantize_rows(xs)?)
}

/// Activation rows quantized to Q8_1 once, for every weight that multiplies them (`plain_rows_q8`).
pub struct Q8Rows {
    scratch: CudaSlice<u8>,
    dims: Vec<usize>,
    rows: usize,
    k: usize,
    dtype: DType,
    dev: CudaDevice,
}

/// The Q8_1 quantization `plain_rows` runs before its matvec.
pub fn quantize_rows(xs: &Tensor) -> Result<Q8Rows> {
    let Device::Cuda(dev) = xs.device() else {
        candle_core::bail!("mmvq_rows: input must live on CUDA");
    };
    let (rows, k) = match xs.dims() {
        [b, k] => (*b, *k),
        [b, m, k] => (*b * *m, *k),
        other => candle_core::bail!("mmvq_rows: unexpected input rank {other:?}"),
    };
    if rows == 0 || rows > MAX_ROWS {
        candle_core::bail!("mmvq_rows: {rows} input rows");
    }
    let quantize: unsafe extern "C" fn(*const std::ffi::c_void, *mut std::ffi::c_void, i32, i32, i32, *mut std::ffi::c_void) =
        match xs.dtype() {
            DType::BF16 => ffi::launch_mmvq_gguf_quantize_q8_1_bf16,
            DType::F16 => ffi::launch_mmvq_gguf_quantize_q8_1_f16,
            DType::F32 => ffi::launch_mmvq_gguf_quantize_q8_1_f32,
            d => candle_core::bail!("mmvq_rows: input dtype {d:?}"),
        };
    let stream = dev.cuda_stream();
    let xs = xs.contiguous()?;
    let (xs_storage, xs_layout) = xs.storage_and_layout();
    let Storage::Cuda(xs_cuda) = &*xs_storage else {
        candle_core::bail!("mmvq_rows: input must live on CUDA");
    };
    let k_padded = k.div_ceil(MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;
    let mut scratch = unsafe { dev.alloc::<u8>(rows * (k_padded / Q8_1_BLOCK_SIZE) * Q8_1_TYPE_SIZE)? };
    macro_rules! quantize {
        ($t:ty) => {{
            let slice = xs_cuda.as_cuda_slice::<$t>()?;
            let (x_ptr, _xg) = slice_ptr_on_stream(slice, xs_layout.start_offset(), &stream);
            let (s_ptr, _sg) = slice_ptr_mut_on_stream(&mut scratch, 0, &stream);
            unsafe {
                quantize(
                    x_ptr as *const std::ffi::c_void,
                    s_ptr as *mut std::ffi::c_void,
                    k as i32,
                    k_padded as i32,
                    rows as i32,
                    stream.cu_stream() as *mut std::ffi::c_void,
                );
            }
        }};
    }
    match xs.dtype() {
        DType::BF16 => quantize!(half::bf16),
        DType::F16 => quantize!(half::f16),
        _ => quantize!(f32),
    }
    Ok(Q8Rows { scratch, dims: xs.dims().to_vec(), rows, k, dtype: xs.dtype(), dev: dev.clone() })
}

/// `plain_rows` of `w` on rows `quantize_rows` already quantized. Output dtype = the rows' dtype.
pub fn plain_rows_q8(w: &QTensor, x: &Q8Rows) -> Result<Tensor> {
    let dev = &x.dev;
    let (nrows, ncols) = w.shape().dims2()?;
    let (rows, k) = (x.rows, x.k);
    if k != ncols {
        candle_core::bail!("mmvq_rows: weight [{nrows}, {ncols}] vs input {:?}", x.dims);
    }
    let fmt = fmt_index(w.dtype()).ok_or_else(|| candle_core::Error::msg(format!("mmvq_rows: unsupported {:?}", w.dtype())))?;
    let dst = match x.dtype {
        DType::BF16 => (0, "bf16"),
        DType::F16 => (1, "f16"),
        _ => (2, "f32"),
    };
    let func = rows_func(dev, fmt, dst, rows)?;

    let stream = dev.cuda_stream();
    let blocks_per_row = k.div_ceil(MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING / Q8_1_BLOCK_SIZE;
    let (w_ptr, _w_guard) = w.device_ptr_with_guard(&stream)?;
    let out_shape = {
        let mut d = x.dims.clone();
        *d.last_mut().unwrap() = nrows;
        Shape::from(d)
    };
    let (ncols_x, nrows_x, stride_col_y, stride_col_dst) = (k as i32, nrows as i32, blocks_per_row as i32, nrows as i32);
    let block_warps = 8;
    let cfg = LaunchConfig { grid_dim: (nrows.div_ceil(2) as u32, 1, 1), block_dim: (32, block_warps, 1), shared_mem_bytes: 0 };

    macro_rules! run {
        ($t:ty) => {{
            let mut out = unsafe { dev.alloc::<$t>(nrows * rows)? };
            {
                let (s_ptr, _sg) = slice_ptr_on_stream(&x.scratch, 0, &stream);
                let (o_ptr, _og) = slice_ptr_mut_on_stream(&mut out, 0, &stream);
                let mut b = stream.launch_builder(&func);
                let (w_addr, s_addr, o_addr) = (w_ptr as u64, s_ptr as u64, o_ptr as u64);
                b.arg(&w_addr).arg(&s_addr).arg(&o_addr).arg(&ncols_x).arg(&nrows_x).arg(&stride_col_y).arg(&stride_col_dst);
                unsafe { b.launch(cfg) }.w()?;
            }
            Ok(Tensor::from((Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())), out_shape)))
        }};
    }
    match x.dtype {
        DType::BF16 => run!(half::bf16),
        DType::F16 => run!(half::f16),
        _ => run!(f32),
    }
}

/// JIT the rows module now (~2 s for 240 kernels) instead of inside the first verification.
pub fn warm_up(dev: &CudaDevice) -> Result<()> {
    rows_func(dev, (7, "q4_k"), (2, "f32"), 2).map(|_| ())
}

const MMA_SRC: &str = r#"
#define MMA_WARPS 4
__device__ __forceinline__ float h2f(unsigned short b) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(b)); return f; }
__device__ __forceinline__ unsigned ld4(const unsigned char* p) {
    return (unsigned)*(const unsigned short*)p | ((unsigned)*(const unsigned short*)(p + 2) << 16);
}
// out[c * nrows + r] = sum_k w[r, k] * y[c, k] for c < cols <= 8: a block takes 16 weight rows, its warps split the
// Q8_0 blocks of K, each block one int8 m16n8k32 MMA (16 rows x 8 columns x 32 values) scaled by both block scales
extern "C" __global__ void __launch_bounds__(MMA_WARPS * 32) titan_q8_0_mma8(const unsigned char* __restrict__ w,
        const unsigned char* __restrict__ y, float* __restrict__ out, int nrows, int k, int cols, int stride_y, int kchunk,
        int own) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    // own: K too short to split over the warps, each warp takes its own 16 rows (a block 64) over all of K
    const int row0 = own ? (blockIdx.x * MMA_WARPS + wi) * 16 : blockIdx.x * 16, nb = k / 32;
    if (own && row0 >= nrows) return;
    const unsigned char* yc = y + (size_t)min(g, cols - 1) * stride_y * 36;
    const unsigned char* y0 = y + (size_t)min(2 * t, cols - 1) * stride_y * 36;
    const unsigned char* y1 = y + (size_t)min(2 * t + 1, cols - 1) * stride_y * 36;
    const bool cok = g < cols, ok0 = 2 * t < cols, ok1 = 2 * t + 1 < cols;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    // a warp stages 4 consecutive Q8_0 blocks of its 16 rows (136 bytes a row, 4-byte aligned) with word loads
    __shared__ unsigned stage[MMA_WARPS][16][34];
    const int g1 = min(nb, (int)(blockIdx.y + 1) * kchunk) / 4;
    for (int gi = own ? 0 : blockIdx.y * kchunk / 4 + wi; gi < g1; gi += own ? 1 : MMA_WARPS) {
        const int b0 = gi * 4;
#pragma unroll
        for (int i = lane; i < 16 * 34; i += 32) {
            const int r = i / 34, c = i % 34;
            stage[wi][r][c] = *(const unsigned*)(w + ((size_t)min(row0 + r, nrows - 1) * nb + b0) * 34 + c * 4);
        }
        __syncwarp();
        const unsigned char* sa = (const unsigned char*)stage[wi][g];
        const unsigned char* sb = (const unsigned char*)stage[wi][g + 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned char* pa = sa + j * 34;
            const unsigned char* pb = sb + j * 34;
            const unsigned a0 = ld4(pa + 2 + t * 4), a1 = ld4(pb + 2 + t * 4), a2 = ld4(pa + 18 + t * 4), a3 = ld4(pb + 18 + t * 4);
            const unsigned char* py = yc + (b0 + j) * 36;
            const unsigned bb0 = cok ? *(const unsigned*)(py + 4 + t * 4) : 0u, bb1 = cok ? *(const unsigned*)(py + 20 + t * 4) : 0u;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb0), "r"(bb1));
            const float da = h2f(*(const unsigned short*)pa), db = h2f(*(const unsigned short*)pb);
            const float d0 = ok0 ? h2f(*(const unsigned short*)(y0 + (b0 + j) * 36)) : 0.f;
            const float d1 = ok1 ? h2f(*(const unsigned short*)(y1 + (b0 + j) * 36)) : 0.f;
            acc0 = fmaf((float)c0, da * d0, acc0);
            acc1 = fmaf((float)c1, da * d1, acc1);
            acc2 = fmaf((float)c2, db * d0, acc2);
            acc3 = fmaf((float)c3, db * d1, acc3);
        }
        __syncwarp();
    }
    float s[4] = {acc0, acc1, acc2, acc3};
    if (!own) {
        __shared__ float sh[MMA_WARPS][32][4];
        sh[wi][lane][0] = acc0; sh[wi][lane][1] = acc1; sh[wi][lane][2] = acc2; sh[wi][lane][3] = acc3;
        __syncthreads();
        if (wi != 0) return;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = sh[0][lane][i];
#pragma unroll
            for (int j = 1; j < MMA_WARPS; ++j) s[i] += sh[j][lane][i];
        }
    }
    const int ra = row0 + g, rb = row0 + g + 8;
    // K split over gridDim.y blocks: each adds its part into the zeroed output
    if (gridDim.y == 1) {
        if (ra < nrows) {
            if (ok0) out[(size_t)(2 * t) * nrows + ra] = s[0];
            if (ok1) out[(size_t)(2 * t + 1) * nrows + ra] = s[1];
        }
        if (rb < nrows) {
            if (ok0) out[(size_t)(2 * t) * nrows + rb] = s[2];
            if (ok1) out[(size_t)(2 * t + 1) * nrows + rb] = s[3];
        }
    } else {
        if (ra < nrows) {
            if (ok0) atomicAdd(out + (size_t)(2 * t) * nrows + ra, s[0]);
            if (ok1) atomicAdd(out + (size_t)(2 * t + 1) * nrows + ra, s[1]);
        }
        if (rb < nrows) {
            if (ok0) atomicAdd(out + (size_t)(2 * t) * nrows + rb, s[2]);
            if (ok1) atomicAdd(out + (size_t)(2 * t + 1) * nrows + rb, s[3]);
        }
    }
}
"#;

/// Threads of `titan_q8_0_mma8`.
const MMA_THREADS: u32 = 128;
/// Weight rows per `titan_q8_0_mma8` block (the MMA's M).
const MMA_ROWS: usize = 16;
/// Its warps per block, the fewest MMA steps a warp is given when K is split, and the blocks a launch aims for.
const MMA_WARPS: usize = 4;
const MMA_MIN_STEPS: usize = 4;
const MMA_TARGET_BLOCKS: usize = 480;
/// Q8_0 blocks a warp stages per step (a 4-byte aligned run of each row).
const MMA_STAGE_BLOCKS: usize = 4;
/// The K `q8_0_mma_rows` takes is a multiple of this.
pub const MMA_K_MULTIPLE: usize = 32 * MMA_STAGE_BLOCKS;

fn mma_ptx() -> Result<&'static str> {
    use std::sync::OnceLock;
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    PTX.get_or_init(|| {
        let opts = candle_core::cuda::cudarc::nvrtc::safe::CompileOptions { arch: Some("sm_80"), ..Default::default() };
        candle_core::cuda::cudarc::nvrtc::safe::compile_ptx_with_opts(MMA_SRC, opts).map(|p| p.to_src()).map_err(|e| format!("{e:?}"))
    })
    .as_ref()
    .map(String::as_str)
    .map_err(|e| candle_core::Error::msg(format!("q8_0 mma NVRTC compile failed: {e}")))
}

/// `plain_rows_q8` of a Q8_0 `w` on int8 tensor cores: the weights are read once for all rows (the DP4A rows kernels
/// grow with each row). Not bit-identical to them. Output dtype = the rows' dtype.
pub fn q8_0_mma_rows(w: &QTensor, x: &Q8Rows) -> Result<Tensor> {
    let dev = &x.dev;
    let (nrows, ncols) = w.shape().dims2()?;
    if w.dtype() != candle_core::quantized::GgmlDType::Q8_0 || x.k != ncols || ncols % MMA_K_MULTIPLE != 0 {
        candle_core::bail!("q8_0_mma_rows: weight {:?} [{nrows}, {ncols}] vs input {:?}", w.dtype(), x.dims);
    }
    let stream = dev.cuda_stream();
    let stride_y = (x.k.div_ceil(MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING / Q8_1_BLOCK_SIZE) as i32;
    let f = dev.get_or_load_custom_func("titan_q8_0_mma8", "titan_q8_0_mma", mma_ptx()?)?;
    let (w_ptr, _w_guard) = w.device_ptr_with_guard(&stream)?;
    // enough blocks to cover the SMs a few times over: short-N weights split their K, each part at least a few
    // MMA steps per warp
    let (tiles, nb) = (nrows.div_ceil(MMA_ROWS), ncols / 32);
    let own = nb / MMA_STAGE_BLOCKS < MMA_WARPS;
    let max_split = (nb / (MMA_WARPS * MMA_MIN_STEPS)).max(1);
    let split = if own { 1 } else { MMA_TARGET_BLOCKS.div_ceil(tiles).clamp(1, max_split) };
    let kchunk = nb.div_ceil(split).next_multiple_of(MMA_STAGE_BLOCKS);
    let split = nb.div_ceil(kchunk);
    let tiles = if own { tiles.div_ceil(MMA_WARPS) } else { tiles };
    let mut out = if split > 1 { dev.alloc_zeros::<f32>(nrows * x.rows)? } else { unsafe { dev.alloc::<f32>(nrows * x.rows)? } };
    {
        let (s_ptr, _sg) = slice_ptr_on_stream(&x.scratch, 0, &stream);
        let (o_ptr, _og) = slice_ptr_mut_on_stream(&mut out, 0, &stream);
        let (w_addr, s_addr, o_addr) = (w_ptr as u64, s_ptr as u64, o_ptr as u64);
        let (n32, k32, c32) = (nrows as i32, ncols as i32, x.rows as i32);
        let mut b = stream.launch_builder(&f);
        let (kc32, own32) = (kchunk as i32, own as i32);
        b.arg(&w_addr).arg(&s_addr).arg(&o_addr).arg(&n32).arg(&k32).arg(&c32).arg(&stride_y).arg(&kc32).arg(&own32);
        let cfg = LaunchConfig { grid_dim: (tiles as u32, split as u32, 1), block_dim: (MMA_THREADS, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.w()?;
    }
    let mut d = x.dims.clone();
    *d.last_mut().unwrap() = nrows;
    Tensor::from((Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())), Shape::from(d))).to_dtype(x.dtype)
}
