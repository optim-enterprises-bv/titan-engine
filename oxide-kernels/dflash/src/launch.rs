//! Pure-Rust twins of mistral.rs v0.9.4's DFlash extern "C" host launchers (dflash_context.cu,
//! dflash_selector.cu, dynamic_conv.cu and the ranked top-k of sort.cu): same names, same parameter lists and C
//! ABI as the declarations in mistralrs-core/src/cuda/{ffi,dflash_context}.rs, same grid / block / shared-memory selection and host-side
//! control flow, launching the oxide kernels of this crate on the caller's stream through the
//! CUDA driver API.
//!
//! - The reference objects are compiled with `--default-stream per-thread` (`_ptsz` runtime
//!   symbols): stream 0 means the per-thread default stream (`CU_STREAM_PER_THREAD`).
//! - The oxide module is loaded once per CUDA context (the stream's context, or the current one for
//!   stream 0; if no context is current, device 0's primary context, as the runtime API would) and
//!   its functions are cached. The module image is the `#[cuda_module]` bundle embedded in the
//!   running executable; if there is none, `$DFLASH_PTX`, else
//!   `<crate>/dflash.ptx`.
//! - Like the C launchers (`<<<>>>` without error checks), launch failures are dropped. A launch
//!   with a zero grid dimension is an invalid configuration in the reference: skipped here.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
use cuda_core::sys;
use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::{Mutex, OnceLock};

/// `kMaxDFlashContextTaps`.
pub const MAX_TAPS: usize = 64;

/// `DFlashTapPackArgs<T>`: passed by value (one byval kernel parameter), the input pointers as raw addresses.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TapPackArgs {
    pub inputs: [u64; MAX_TAPS],
    pub widths: [i32; MAX_TAPS],
    pub offsets: [i32; MAX_TAPS],
}

const CU_STREAM_PER_THREAD: usize = 0x2;

struct Module {
    module: sys::CUmodule,
    functions: HashMap<&'static str, sys::CUfunction>,
}
// CUmodule / CUfunction are driver handles, valid from any thread of the process.
unsafe impl Send for Module {}

static MODULES: OnceLock<Mutex<HashMap<usize, Module>>> = OnceLock::new();

fn module_image() -> Vec<u8> {
    if let Ok(bundles) = cuda_core::embedded::artifact_bundles_from_current_exe() {
        for b in &bundles {
            if b.name == "dflash" {
                if let Some(p) = b
                    .payload(cuda_core::embedded::ArtifactPayloadKind::Cubin)
                    .or_else(|| b.payload(cuda_core::embedded::ArtifactPayloadKind::Ptx))
                {
                    let mut v = p.to_vec();
                    v.push(0);
                    return v;
                }
            }
        }
    }
    let path = std::env::var("DFLASH_PTX")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/dflash.ptx").to_string());
    let mut v = std::fs::read(&path).unwrap_or_else(|e| panic!("dflash: no embedded module and cannot read {path}: {e}"));
    v.push(0);
    v
}

fn check(r: sys::CUresult, what: &str) {
    assert!(r == 0, "dflash: {what} failed: {r:?}");
}

fn cu_stream(stream: i64) -> sys::CUstream {
    if stream == 0 { CU_STREAM_PER_THREAD as sys::CUstream } else { stream as usize as sys::CUstream }
}

/// The context `stream` belongs to (the current context for the per-thread default stream).
unsafe fn stream_context(stream: sys::CUstream) -> sys::CUcontext {
    unsafe {
        check(sys::cuInit(0), "cuInit");
        let mut ctx: sys::CUcontext = std::ptr::null_mut();
        if stream as usize != CU_STREAM_PER_THREAD && !stream.is_null() {
            check(sys::cuStreamGetCtx(stream, &mut ctx), "cuStreamGetCtx");
            return ctx;
        }
        check(sys::cuCtxGetCurrent(&mut ctx), "cuCtxGetCurrent");
        if ctx.is_null() {
            let mut dev: sys::CUdevice = 0;
            check(sys::cuDeviceGet(&mut dev, 0), "cuDeviceGet");
            check(sys::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain");
            check(sys::cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        }
        ctx
    }
}

/// The oxide kernel `name` in `stream`'s context (loading the module on first use).
unsafe fn function(name: &'static str, stream: sys::CUstream) -> sys::CUfunction {
    unsafe {
        let ctx = stream_context(stream);
        let mut map = MODULES.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
        let m = map.entry(ctx as usize).or_insert_with(|| {
            let mut cur: sys::CUcontext = std::ptr::null_mut();
            check(sys::cuCtxGetCurrent(&mut cur), "cuCtxGetCurrent");
            if cur != ctx {
                check(sys::cuCtxPushCurrent_v2(ctx), "cuCtxPushCurrent");
            }
            let image = module_image();
            let mut module: sys::CUmodule = std::ptr::null_mut();
            check(sys::cuModuleLoadData(&mut module, image.as_ptr() as *const c_void), "cuModuleLoadData");
            if cur != ctx {
                let mut popped: sys::CUcontext = std::ptr::null_mut();
                check(sys::cuCtxPopCurrent_v2(&mut popped), "cuCtxPopCurrent");
            }
            Module { module, functions: HashMap::new() }
        });
        let module = m.module;
        *m.functions.entry(name).or_insert_with(|| {
            let mut f: sys::CUfunction = std::ptr::null_mut();
            let c = CString::new(name).unwrap();
            check(sys::cuModuleGetFunction(&mut f, module, c.as_ptr()), name);
            f
        })
    }
}

static LAUNCHED: OnceLock<Mutex<std::collections::HashSet<&'static str>>> = OnceLock::new();

/// Names of the oxide kernels launched so far by this process (gate coverage).
pub fn launched_kernels() -> Vec<&'static str> {
    LAUNCHED.get_or_init(|| Mutex::new(std::collections::HashSet::new())).lock().unwrap().iter().copied().collect()
}

/// Launch `name` (grid dims as the C `dim3` holds them: unsigned int).
unsafe fn launch(name: &'static str, grid: (u32, u32, u32), block: (u32, u32, u32), smem: u32, stream: sys::CUstream, args: &mut [*mut c_void]) {
    if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
        return;
    }
    LAUNCHED.get_or_init(|| Mutex::new(std::collections::HashSet::new())).lock().unwrap().insert(name);
    unsafe {
        let f = function(name, stream);
        let _ = sys::cuLaunchKernel(f, grid.0, grid.1, grid.2, block.0, block.1, block.2, smem, stream, args.as_mut_ptr(), std::ptr::null_mut());
    }
}

/// Pointers to each argument, in order, for `cuLaunchKernel`.
macro_rules! args {
    ($($a:expr),* $(,)?) => { [$( &raw mut $a as *mut c_void ),*] };
}

/// `cudaErrorInvalidValue`.
const INVALID_VALUE: i32 = 1;

// ================================================================================================
// dflash_context.cu

unsafe fn pack_taps(
    kernel: &'static str, inputs: *const *const c_void, widths: *const i32, taps: i32, row_indices: *const c_void, output: *mut c_void,
    output_rows: i32, output_width: i32, row_start: i32, stream: i64,
) -> i32 {
    if inputs.is_null() || widths.is_null() || output.is_null() || taps <= 0 || taps > MAX_TAPS as i32 || output_rows <= 0 || output_width <= 0 || row_start < 0 {
        return INVALID_VALUE;
    }
    let mut args = TapPackArgs { inputs: [0; MAX_TAPS], widths: [0; MAX_TAPS], offsets: [0; MAX_TAPS] };
    let mut offset = 0i32;
    let mut max_width = 0i32;
    for tap in 0..taps as usize {
        let (input, width) = unsafe { (*inputs.add(tap), *widths.add(tap)) };
        if input.is_null() || width <= 0 {
            return INVALID_VALUE;
        }
        args.inputs[tap] = input as u64;
        args.widths[tap] = width;
        args.offsets[tap] = offset;
        offset = offset.wrapping_add(width);
        max_width = max_width.max(width);
    }
    if offset != output_width {
        return INVALID_VALUE;
    }
    const THREADS: i64 = 256;
    let max_elements = output_rows as i64 * max_width as i64;
    let blocks = ((max_elements + THREADS - 1) / THREADS) as i32;
    let (mut ri, mut out, mut t, mut rows, mut width, mut start) = (row_indices, output, taps, output_rows, output_width, row_start);
    unsafe {
        let s = cu_stream(stream);
        launch(kernel, (blocks as u32, taps as u32, 1), (THREADS as u32, 1, 1), 0, s, &mut args!(args, ri, out, t, rows, width, start));
    }
    0
}

pub unsafe extern "C" fn dflash_pack_taps_f16(
    inputs: *const *const c_void, widths: *const i32, taps: i32, row_indices: *const c_void, output: *mut c_void, output_rows: i32,
    output_width: i32, row_start: i32, stream: i64,
) -> i32 {
    unsafe { pack_taps("dflash_pack_taps_b16", inputs, widths, taps, row_indices, output, output_rows, output_width, row_start, stream) }
}
pub unsafe extern "C" fn dflash_pack_taps_bf16(
    inputs: *const *const c_void, widths: *const i32, taps: i32, row_indices: *const c_void, output: *mut c_void, output_rows: i32,
    output_width: i32, row_start: i32, stream: i64,
) -> i32 {
    unsafe { pack_taps("dflash_pack_taps_b16", inputs, widths, taps, row_indices, output, output_rows, output_width, row_start, stream) }
}
pub unsafe extern "C" fn dflash_pack_taps_f32(
    inputs: *const *const c_void, widths: *const i32, taps: i32, row_indices: *const c_void, output: *mut c_void, output_rows: i32,
    output_width: i32, row_start: i32, stream: i64,
) -> i32 {
    unsafe { pack_taps("dflash_pack_taps_b32", inputs, widths, taps, row_indices, output, output_rows, output_width, row_start, stream) }
}

unsafe fn context_keys(
    kernel: &'static str, input: *const c_void, norm_weights: *const c_void, cos: *const c_void, sin: *const c_void, positions: *const c_void,
    output: *mut c_void, layers: i32, heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32, stream: i64,
) -> i32 {
    if input.is_null() || norm_weights.is_null() || cos.is_null() || sin.is_null() || positions.is_null() || output.is_null()
        || layers <= 0 || heads <= 0 || rows <= 0 || head_dim <= 0 || rot_dim <= 0 || rot_dim.wrapping_mul(2) > head_dim
    {
        return INVALID_VALUE;
    }
    let mut threads = 32i32;
    while threads < head_dim && threads < 1024 {
        threads <<= 1;
    }
    let blocks = layers.wrapping_mul(heads).wrapping_mul(rows);
    let (mut i, mut w, mut c, mut sn, mut p, mut o) = (input, norm_weights, cos, sin, positions, output);
    let (mut h, mut r, mut hd, mut rd, mut e) = (heads, rows, head_dim, rot_dim, eps);
    unsafe {
        let s = cu_stream(stream);
        launch(kernel, (blocks as u32, 1, 1), (threads as u32, 1, 1), 0, s, &mut args!(i, w, c, sn, p, o, h, r, hd, rd, e));
    }
    0
}

pub unsafe extern "C" fn dflash_context_keys_f16(
    input: *const c_void, norm_weights: *const c_void, cos: *const c_void, sin: *const c_void, positions: *const c_void,
    output: *mut c_void, layers: i32, heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32, stream: i64,
) -> i32 {
    unsafe { context_keys("dflash_context_keys_f16", input, norm_weights, cos, sin, positions, output, layers, heads, rows, head_dim, rot_dim, eps, stream) }
}
pub unsafe extern "C" fn dflash_context_keys_bf16(
    input: *const c_void, norm_weights: *const c_void, cos: *const c_void, sin: *const c_void, positions: *const c_void,
    output: *mut c_void, layers: i32, heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32, stream: i64,
) -> i32 {
    unsafe { context_keys("dflash_context_keys_bf16", input, norm_weights, cos, sin, positions, output, layers, heads, rows, head_dim, rot_dim, eps, stream) }
}
pub unsafe extern "C" fn dflash_context_keys_f32(
    input: *const c_void, norm_weights: *const c_void, cos: *const c_void, sin: *const c_void, positions: *const c_void,
    output: *mut c_void, layers: i32, heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32, stream: i64,
) -> i32 {
    unsafe { context_keys("dflash_context_keys_f32", input, norm_weights, cos, sin, positions, output, layers, heads, rows, head_dim, rot_dim, eps, stream) }
}

// ================================================================================================
// dynamic_conv.cu

/// `kMaxDynamicConvKernelSize`.
const MAX_DYNAMIC_CONV_KERNEL_SIZE: i32 = 8;

unsafe fn dynamic_conv(
    kernels: (&'static str, &'static str), hidden: *const c_void, dynamic: *const c_void, base: *const c_void, output: *mut c_void,
    batch: i32, sequence_length: i32, hidden_size: i32, group_size: i32, kernel_size: i32, hidden_stride_b: i64, hidden_stride_s: i64,
    hidden_stride_h: i64, dynamic_stride_b: i64, dynamic_stride_s: i64, dynamic_stride_k: i64, dynamic_stride_g: i64, base_stride_k: i64,
    base_stride_h: i64, stream: i64,
) -> i32 {
    if batch <= 0 || sequence_length <= 0 || hidden_size <= 0 || group_size <= 0 || hidden_size % group_size != 0 || kernel_size <= 0
        || kernel_size > MAX_DYNAMIC_CONV_KERNEL_SIZE
    {
        return INVALID_VALUE;
    }
    const THREADS: i64 = 256;
    let elements = batch as i64 * sequence_length as i64 * hidden_size as i64;
    let blocks = ((elements + THREADS - 1) / THREADS) as i32;
    let kernel = if kernel_size == 2 { kernels.0 } else { kernels.1 };
    let (mut h, mut d, mut b, mut o) = (hidden, dynamic, base, output);
    let (mut n, mut sl, mut hs, mut gs, mut ks) = (batch, sequence_length, hidden_size, group_size, kernel_size);
    let (mut hsb, mut hss, mut hsh) = (hidden_stride_b, hidden_stride_s, hidden_stride_h);
    let (mut dsb, mut dss, mut dsk, mut dsg) = (dynamic_stride_b, dynamic_stride_s, dynamic_stride_k, dynamic_stride_g);
    let (mut bsk, mut bsh) = (base_stride_k, base_stride_h);
    unsafe {
        let s = cu_stream(stream);
        launch(
            kernel,
            (blocks as u32, 1, 1),
            (THREADS as u32, 1, 1),
            0,
            s,
            &mut args!(h, d, b, o, n, sl, hs, gs, ks, hsb, hss, hsh, dsb, dss, dsk, dsg, bsk, bsh),
        );
    }
    0
}

macro_rules! dynamic_conv_launcher {
    ($name:ident, $k2:literal, $k0:literal) => {
        pub unsafe extern "C" fn $name(
            hidden: *const c_void, dynamic: *const c_void, base: *const c_void, output: *mut c_void, batch: i32, sequence_length: i32,
            hidden_size: i32, group_size: i32, kernel_size: i32, hidden_stride_b: i64, hidden_stride_s: i64, hidden_stride_h: i64,
            dynamic_stride_b: i64, dynamic_stride_s: i64, dynamic_stride_k: i64, dynamic_stride_g: i64, base_stride_k: i64,
            base_stride_h: i64, stream: i64,
        ) -> i32 {
            unsafe {
                dynamic_conv(
                    ($k2, $k0), hidden, dynamic, base, output, batch, sequence_length, hidden_size, group_size, kernel_size, hidden_stride_b,
                    hidden_stride_s, hidden_stride_h, dynamic_stride_b, dynamic_stride_s, dynamic_stride_k, dynamic_stride_g, base_stride_k,
                    base_stride_h, stream,
                )
            }
        }
    };
}
dynamic_conv_launcher!(dynamic_conv_bf16, "dynamic_conv_bf16_k2", "dynamic_conv_bf16_k0");
dynamic_conv_launcher!(dynamic_conv_f16, "dynamic_conv_f16_k2", "dynamic_conv_f16_k0");
dynamic_conv_launcher!(dynamic_conv_f32, "dynamic_conv_f32_k2", "dynamic_conv_f32_k0");

// ================================================================================================
// dflash_selector.cu

pub unsafe extern "C" fn dflash_greedy_select(
    packed_topk: *const f32, projected_hidden: *const c_void, predecessor_codebook: *const c_void, successor_codebook: *const c_void,
    anchors: *const u32, selected: *mut u32, batch: i32, positions: i32, rank: i32, vocab: i32, k: i32, packed_width: i32,
    hidden_dtype: i32, predecessor_dtype: i32, successor_dtype: i32, stream: i64,
) {
    const THREADS: u32 = 256;
    let (mut pt, mut ph, mut pc, mut sc, mut an, mut se) = (packed_topk, projected_hidden, predecessor_codebook, successor_codebook, anchors, selected);
    let (mut b, mut p, mut r, mut v, mut kk, mut pw) = (batch, positions, rank, vocab, k, packed_width);
    let (mut hd, mut pd, mut sd) = (hidden_dtype, predecessor_dtype, successor_dtype);
    unsafe {
        let s = cu_stream(stream);
        launch(
            "dflash_greedy_select",
            (batch as u32, 1, 1),
            (THREADS, 1, 1),
            0,
            s,
            &mut args!(pt, ph, pc, sc, an, se, b, p, r, v, kk, pw, hd, pd, sd),
        );
    }
}

// ================================================================================================
// sort.cu: ranked large-vocabulary top-k

/// radix_topk.cuh's constants: the cooperative radix select runs for top-k in `[MIN_K, MAX_K]`.
const RADIX_BLOCK_THREADS: i64 = 1024;
const RADIX_MIN_K: i32 = 8;
const RADIX_MAX_K: i32 = 32;
const RADIX_MAX_CTAS_PER_GROUP: i64 = 256;
const RADIX_LAUNCH_SMEM_HEADROOM: i64 = 2048;
/// `(kRadix + 32 + 8) * 4` rounded up to 16 bytes.
const RADIX_FIXED_BYTES: i64 = 1184;
/// `sizeof(RowState) / sizeof(uint32_t)`: 3 x 256 histogram words, the arrival counter, 2 x 256 counts, padded to 16 bytes.
const RADIX_STATE_WORDS_PER_ROW: usize = 1284;
/// sort.cu's cub fallback: chunks of `RANKED_TOPK_RADIX_THREADS * RANKED_TOPK_RADIX_ITEMS_PER_THREAD` values.
const CUB_CAPACITY: i32 = 2048;
const CUB_MIN_K: i32 = 8;
const CUB_MAX_K: i32 = 16;
const STAGE_THREADS: u32 = 256;

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Whether `mistralrs_radix_topk::launch` runs its cooperative kernel for this shape on `stream`'s device: the same
/// checks, with the occupancy of a 1024-thread block (`__launch_bounds__(1024)`) from the device's per-SM limits.
unsafe fn radix_launches(stream: sys::CUstream, elem_bytes: i64, nrows: i32, ncols: i32, k: i32) -> bool {
    if k < RADIX_MIN_K || k > RADIX_MAX_K || ncols <= k || nrows <= 0 {
        return false;
    }
    let attr = |a: sys::CUdevice_attribute, dev: sys::CUdevice| -> i64 {
        let mut v = 0;
        unsafe { sys::cuDeviceGetAttribute(&mut v, a, dev) };
        v as i64
    };
    let dev = unsafe {
        let ctx = stream_context(stream);
        let mut cur: sys::CUcontext = std::ptr::null_mut();
        sys::cuCtxGetCurrent(&mut cur);
        if cur != ctx {
            sys::cuCtxPushCurrent_v2(ctx);
        }
        let mut dev: sys::CUdevice = 0;
        sys::cuCtxGetDevice(&mut dev);
        if cur != ctx {
            let mut popped: sys::CUcontext = std::ptr::null_mut();
            sys::cuCtxPopCurrent_v2(&mut popped);
        }
        dev
    };
    let num_sms = attr(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    let max_smem = attr(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);
    let cooperative = attr(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, dev);
    if cooperative == 0 || num_sms <= 0 || max_smem <= RADIX_FIXED_BYTES + RADIX_LAUNCH_SMEM_HEADROOM {
        return false;
    }
    let vec = gcd(16 / elem_bytes, ncols as i64);
    let mut max_chunk = (max_smem - RADIX_FIXED_BYTES - RADIX_LAUNCH_SMEM_HEADROOM) / elem_bytes;
    max_chunk = max_chunk / vec * vec;
    if max_chunk < RADIX_BLOCK_THREADS * vec {
        return false;
    }
    let ctas = (ncols as i64 + max_chunk - 1) / max_chunk;
    if ctas == 0 || ctas > RADIX_MAX_CTAS_PER_GROUP {
        return false;
    }
    let mut chunk = (ncols as i64 + ctas - 1) / ctas;
    chunk = (chunk + vec - 1) / vec * vec;
    if chunk > max_chunk {
        return false;
    }
    if !matches!(vec, 1 | 2 | 4) && !(vec == 8 && elem_bytes == 2) {
        return false;
    }
    let smem = RADIX_FIXED_BYTES + chunk * elem_bytes;
    let threads_per_sm = attr(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev);
    let blocks_per_sm = attr(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, dev);
    let smem_per_sm = attr(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev);
    let reserved = attr(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, dev);
    let active = (threads_per_sm / RADIX_BLOCK_THREADS).min(blocks_per_sm).min(smem_per_sm / (smem + reserved));
    if active <= 0 {
        return false;
    }
    (nrows as i64).min(active * num_sms / ctas) > 0
}

unsafe fn ranked(
    kernels: (&'static str, &'static str), elem_bytes: i64, input: *const c_void, block_values: *mut f32, block_indices: *mut u32,
    packed_out: *mut f32, nrows: i32, ncols: i32, k: i32, chunk_size: i32, nblocks: i32, stream: i64,
) -> i32 {
    let s = cu_stream(stream);
    let ordered = unsafe { radix_launches(s, elem_bytes, nrows, ncols, k) }
        || (chunk_size == CUB_CAPACITY && (CUB_MIN_K..=CUB_MAX_K).contains(&k) && nblocks.wrapping_mul(k) <= CUB_CAPACITY);
    let (mut i, mut bv, mut bi, mut po) = (input, block_values, block_indices, packed_out);
    let (mut nc, mut kk, mut cs, mut nb) = (ncols, k, chunk_size, nblocks);
    unsafe {
        if ordered {
            launch(kernels.0, (nblocks as u32, nrows as u32, 1), (STAGE_THREADS, 1, 1), 0, s, &mut args!(i, bv, bi, nc, kk, cs));
            launch("ranked_stage2", (nrows as u32, 1, 1), (STAGE_THREADS, 1, 1), 0, s, &mut args!(bv, bi, po, nb, kk));
        } else {
            let smem1 = chunk_size as u32;
            let smem2 = (nblocks as i64 * k as i64) as u32;
            launch(kernels.1, (nblocks as u32, nrows as u32, 1), (STAGE_THREADS, 1, 1), smem1, s, &mut args!(i, bv, bi, nc, kk, cs));
            launch("generic_stage2", (nrows as u32, 1, 1), (STAGE_THREADS, 1, 1), smem2, s, &mut args!(bv, bi, po, nb, kk));
        }
    }
    0
}

pub unsafe extern "C" fn topk_large_ranked_state_words_per_row() -> usize {
    RADIX_STATE_WORDS_PER_ROW
}

pub unsafe extern "C" fn topk_large_ranked_f32_packed_batched(
    input: *const f32, block_values: *mut f32, block_indices: *mut u32, packed_out: *mut f32, _radix_workspace: *mut c_void, nrows: i32,
    ncols: i32, k: i32, chunk_size: i32, nblocks: i32, stream: i64,
) -> i32 {
    unsafe {
        ranked(("ranked_stage1_f32", "generic_stage1_f32"), 4, input as *const c_void, block_values, block_indices, packed_out, nrows, ncols, k, chunk_size, nblocks, stream)
    }
}
pub unsafe extern "C" fn topk_large_ranked_bf16_packed_batched(
    input: *const c_void, block_values: *mut f32, block_indices: *mut u32, packed_out: *mut f32, _radix_workspace: *mut c_void, nrows: i32,
    ncols: i32, k: i32, chunk_size: i32, nblocks: i32, stream: i64,
) -> i32 {
    unsafe {
        ranked(("ranked_stage1_bf16", "generic_stage1_bf16"), 2, input, block_values, block_indices, packed_out, nrows, ncols, k, chunk_size, nblocks, stream)
    }
}
pub unsafe extern "C" fn topk_large_ranked_f16_packed_batched(
    input: *const c_void, block_values: *mut f32, block_indices: *mut u32, packed_out: *mut f32, _radix_workspace: *mut c_void, nrows: i32,
    ncols: i32, k: i32, chunk_size: i32, nblocks: i32, stream: i64,
) -> i32 {
    unsafe {
        ranked(("ranked_stage1_f16", "generic_stage1_f16"), 2, input, block_values, block_indices, packed_out, nrows, ncols, k, chunk_size, nblocks, stream)
    }
}
