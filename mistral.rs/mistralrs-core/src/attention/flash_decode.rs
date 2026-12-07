//! Split-K flash-decoding for CUDA decode rows (titan-engine).
//!
//! One `split` + one `combine` launch per attention layer and step covers every query row of the
//! step (the decode row, or the MTP verify rows): each KV head's K and V are read once for its
//! `n_rep` query heads x rows, in fixed 128-key tiles grouped into `chunk`-key blocks with an
//! online softmax, then merged per row in chunk order. Row `i` of a call sees keys
//! `< past + i + 1`. A row's result depends only on its own key count, not on the other rows of the
//! call (oxide-kernels/flash-decode gates this bit for bit), so a verify row still equals the decode
//! step it replaces, as MTP requires.
//!
//! Numerics: llama.cpp fattn-vec style (f32 scaled Q, f32 dots and V accumulation, fast-math expf,
//! combine by max-rescaled sums), not the cuBLASLt path's bf16-rounded scores and probabilities;
//! hence the threshold `MIN_KV`: shorter contexts keep the existing path and its
//! exact results.
//!
//! The kernels are cuda-oxide (`titan-engine/oxide-kernels/flash-decode`), embedded as PTX and
//! launched from Rust, so the nvcc and the nvcc-free `oxide` builds share them. Regenerate
//! flash_decode_oxide.ptx with oxide-kernels/flash-decode/export_ptx.sh.
//!
//! Capture: `decode_rows_dyn` reads the past key count from a device buffer and sizes its grid for the
//! longest call it serves, so a CUDA graph captured once replays it at any length up to that bound
//! (the partials are graph allocations).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::{
    cuda::{
        cudarc::driver::{sys, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg},
        CudaDevice, DeviceId, WrapErr,
    },
    CudaStorage, DType, Device, Result, Shape, Storage, Tensor,
};

use super::SdpaParams;

const PTX: &str = include_str!("flash_decode_oxide.ptx");
const MODULE: &str = "titan_flash_decode";
const HEAD_DIM: usize = 256;
const TILE: usize = 128;
/// Queries (n_rep x rows) per block, the largest kernel instance.
const GMAX: usize = 24;
/// Keys from which decode rows take the flash kernel.
const MIN_KV: usize = 1024;
/// Keys per split block (a multiple of 128).
const CHUNK: usize = 256;



type FnCache = Mutex<HashMap<(DeviceId, usize), CudaFunction>>;
static FNS: OnceLock<FnCache> = OnceLock::new();
const NAMES: [&str; 13] = [
    "flash_decode_split_g8",
    "flash_decode_split_g16",
    "flash_decode_split_g24",
    "flash_decode_combine",
    // F8E4M3 K/V (TITAN_KV_FP8): bit-identical to the bf16 kernels on the cache cast to bf16 (gate (0))
    "flash_decode_split_g8_fp8",
    "flash_decode_split_g16_fp8",
    "flash_decode_split_g24_fp8",
    // a key-block bitmap per row (QSA), bf16 then F8E4M3: an all-ones bitmap gives the plain kernels' bits (gate (5))
    "flash_decode_split_g8_sel",
    "flash_decode_split_g16_sel",
    "flash_decode_split_g24_sel",
    "flash_decode_split_g8_fp8_sel",
    "flash_decode_split_g16_fp8_sel",
    "flash_decode_split_g24_fp8_sel",
];
/// First `NAMES` index of the bitmap kernels.
const SEL_BASE: usize = 7;

/// Streaming multiprocessors (a call's rows go to separate blocks while its grid fits one wave).
fn sm_count(dev: &CudaDevice) -> usize {
    static SMS: OnceLock<usize> = OnceLock::new();
    *SMS.get_or_init(|| {
        let a = sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
        dev.cuda_stream().context().attribute(a).map_or(0, |n| n as usize)
    })
}

fn func(dev: &CudaDevice, idx: usize) -> Result<CudaFunction> {
    let key = (dev.id(), idx);
    let mut map = FNS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    if let Some(f) = map.get(&key) {
        return Ok(f.clone());
    }
    let f = dev
        .get_or_load_custom_func(NAMES[idx], MODULE, PTX)?
        .into_cuda_function();
    map.insert(key, f.clone());
    Ok(f)
}

/// Shape, dtype and layout support (the key count aside): CUDA, batch 1, bf16, head_dim 256, GQA
/// with at most 24 query heads per KV head, K/V rows contiguous and 16-byte aligned, no softcap,
/// sliding window or sinks.
pub(crate) fn supported(q: &Tensor, k: &Tensor, v: &Tensor, p: &SdpaParams) -> bool {
    let (Ok((b, h, _, d)), Ok((kb, kvh, kl, kd)), Ok((vb, vh, vl, vd))) =
        (q.dims4(), k.dims4(), v.dims4())
    else {
        return false;
    };
    let rows_ok = |t: &Tensor| {
        let st = t.stride();
        st[3] == 1 && st[2] == HEAD_DIM && st[1] % 8 == 0 && t.layout().start_offset() % 8 == 0
    };
    q.device().is_cuda()
        && q.dtype() == DType::BF16
        && k.dtype() == v.dtype()
        && matches!(k.dtype(), DType::BF16 | DType::F8E4M3)
        && b == 1
        && kb == 1
        && vb == 1
        && d == HEAD_DIM
        && kd == HEAD_DIM
        && vd == HEAD_DIM
        && kvh == vh
        && kl == vl
        && kvh > 0
        && h % kvh == 0
        && h / kvh <= GMAX
        && h / kvh == p.n_kv_groups.max(1)
        && p.softcap.is_none()
        && p.sliding_window.is_none()
        && p.sinks.is_none()
        && rows_ok(k)
        && rows_ok(v)
        && !mistralrs_quant::distributed::use_nccl()
}

/// For query rows `0..n` of `q` (1, h, n, 256) at key counts `past + 1 ..= past + n`: the first row
/// the flash kernel takes (`n` if none). Rows from the threshold on take it, so a row's path
/// depends on its own key count only (decode and verify agree).
pub(crate) fn first_row(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    past: usize,
    n: usize,
    p: &SdpaParams,
    min_kv: Option<usize>,
) -> usize {
    let min = min_kv.unwrap_or(MIN_KV);
    if n == 0
        || past + n < min
        || k.dim(2).map_or(true, |l| l < past + n)
        || !supported(q, k, v, p)
    {
        return n;
    }
    // row i has past + i + 1 keys
    (min.saturating_sub(past + 1)).min(n)
}

/// Keys from which decode rows take the kernel.
pub(crate) fn min_kv() -> Option<usize> {
    Some(MIN_KV)
}

fn dptr(
    t: &Tensor,
    stream: &std::sync::Arc<candle_core::cuda::cudarc::driver::CudaStream>,
) -> Result<u64> {
    let (st, l) = t.storage_and_layout();
    let Storage::Cuda(c) = &*st else {
        candle_core::bail!("flash-decode: tensor must live on CUDA");
    };
    let p = match t.dtype() {
        DType::F8E4M3 => {
            let s = c.as_cuda_slice::<float8::F8E4M3>()?;
            let (p, _g) = s.device_ptr(stream);
            p
        }
        _ => {
            let s = c.as_cuda_slice::<half::bf16>()?;
            let (p, _g) = s.device_ptr(stream);
            p
        }
    };
    Ok(p + (l.start_offset() * t.dtype().size_in_bytes()) as u64)
}

/// Attention for query rows `q` (1, h, m, 256) where row `i` sees keys `< past + i + 1` of `k`, `v`
/// (1, kvh, >= past + m, 256). Returns `(1, m, h * 256)` bf16. Call only where `first_row` said so.
pub(crate) fn decode_rows(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    past: usize,
    p: &SdpaParams,
) -> Result<Tensor> {
    decode_rows_sel(q, k, v, past, p, None)
}

/// `decode_rows` attending only the keys `sel` (m, words) u32 keeps: row i's bitmap row i, bit b of word w = keys
/// 128w + 4b .. +4 (whole tiles no row picks are skipped).
pub(crate) fn decode_rows_sel(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    past: usize,
    p: &SdpaParams,
    sel: Option<&Tensor>,
) -> Result<Tensor> {
    decode_rows_impl(q, k, v, past, p, sel, None)
}

/// `decode_rows` with the past key count read from `past_dev` (U32, its first element) when the kernels run, for
/// CUDA-graph capture: the launches serve any past count up to `past_max` (`k`, `v` must hold `past_max + m` keys).
pub(crate) fn decode_rows_dyn(q: &Tensor, k: &Tensor, v: &Tensor, past_dev: &Tensor, past_max: usize, p: &SdpaParams) -> Result<Tensor> {
    decode_rows_impl(q, k, v, past_max, p, None, Some(past_dev))
}

/// Null `kv_base`: the kernels take the key count by value.
const NO_BASE: u64 = 0;

fn decode_rows_impl(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    past: usize,
    p: &SdpaParams,
    sel: Option<&Tensor>,
    past_dev: Option<&Tensor>,
) -> Result<Tensor> {
    let Device::Cuda(dev) = q.device() else {
        candle_core::bail!("flash-decode: CUDA only");
    };
    let (_, h, m, _) = q.dims4()?;
    let (_, kvh, kl, _) = k.dims4()?;
    if kl < past + m || m == 0 {
        candle_core::bail!("flash-decode: {m} rows after {past} keys, cache holds {kl}");
    }
    let n_rep = h / kvh;
    let rows_per = (GMAX / n_rep).max(1);
    let chunk = CHUNK;
    let q = q.contiguous()?;
    let stream = dev.cuda_stream();
    let (q_ptr, k_ptr, v_ptr) = (dptr(&q, &stream)?, dptr(k, &stream)?, dptr(v, &stream)?);
    let (k_hs, v_hs) = (k.stride()[1] as u64, v.stride()[1] as u64);
    // 16-byte K row loads (bf16), 8-byte ones (F8E4M3)
    let fp8 = k.dtype() == DType::F8E4M3;
    if (k_ptr | v_ptr) % if fp8 { 8 } else { 16 } != 0 {
        candle_core::bail!("flash-decode: K/V rows misaligned");
    }
    let sel = match sel {
        Some(t) => {
            let (rows, ws) = t.dims2()?;
            let t = t.contiguous()?;
            if rows != m || t.dtype() != DType::U32 || ws * TILE < past + m {
                candle_core::bail!("flash-decode: selection {:?} {:?} for {m} rows over {} keys", t.shape(), t.dtype(), past + m);
            }
            let ptr = {
                let (st, l) = t.storage_and_layout();
                let Storage::Cuda(c) = &*st else {
                    candle_core::bail!("flash-decode: selection must live on CUDA");
                };
                let (ptr, _g) = c.as_cuda_slice::<u32>()?.device_ptr(&stream);
                ptr + (l.start_offset() * 4) as u64
            };
            Some((t, ptr, ws))
        }
        None => None,
    };
    let mut out = unsafe { dev.alloc::<half::bf16>(m * h * HEAD_DIM)? };
    let out_ptr = {
        let (p, _g) = out.device_ptr(&stream);
        p
    };
    let base_ptr = match past_dev {
        Some(t) => {
            if t.dtype() != DType::U32 || !t.is_contiguous() {
                candle_core::bail!("flash-decode: past count must be contiguous U32, got {:?}", t.dtype());
            }
            let (st, l) = t.storage_and_layout();
            let Storage::Cuda(c) = &*st else {
                candle_core::bail!("flash-decode: past count must live on CUDA");
            };
            let (ptr, _g) = c.as_cuda_slice::<u32>()?.device_ptr(&stream);
            ptr + (l.start_offset() * 4) as u64
        }
        None => NO_BASE,
    };
    let comb = func(&dev, 3)?;
    let mut r0 = 0;
    while r0 < m {
        let rows = rows_per.min(m - r0);
        let l = past + r0 + rows;
        let nchunks = l.div_ceil(chunk);
        // rows over grid z (bit-identical per row) while one block per row still fits one wave
        let z = if nchunks * kvh * rows <= sm_count(&dev) { rows } else { 1 };
        let rpb = rows / z;
        let g = n_rep * rpb;
        let gi = if g <= 8 {
            0
        } else if g <= 16 {
            1
        } else {
            2
        };
        let split = func(
            &dev,
            match sel {
                Some(_) => SEL_BASE + gi + if fp8 { 3 } else { 0 },
                None => gi + if fp8 { 4 } else { 0 },
            },
        )?;
        let nq = rows * h;
        let part = unsafe { dev.alloc::<f32>(nq * nchunks * HEAD_DIM)? };
        let meta = unsafe { dev.alloc::<f32>(nq * nchunks * 2)? };
        let (part_ptr, meta_ptr) = {
            let (a, _ga) = part.device_ptr(&stream);
            let (b, _gb) = meta.device_ptr(&stream);
            (a, b)
        };
        let qp = q_ptr + (r0 * HEAD_DIM * 2) as u64;
        let op = out_ptr + (r0 * h * HEAD_DIM * 2) as u64;
        let l_arg = if past_dev.is_some() { r0 + rows } else { l };
        let (n_rep_i, h_i, l_i, rows_i, chunk_i, nch_i) = (
            n_rep as i32,
            h as i32,
            l_arg as i32,
            rows as i32,
            chunk as i32,
            nchunks as i32,
        );
        let rpb_i = rpb as i32;
        let (q_hs, q_rs) = ((m * HEAD_DIM) as i32, HEAD_DIM as i32);
        let (out_rs, out_hs) = ((h * HEAD_DIM) as i32, HEAD_DIM as i32);
        let scale = p.softmax_scale;
        let mut b = stream.launch_builder(&split);
        b.arg(&qp)
            .arg(&k_ptr)
            .arg(&v_ptr)
            .arg(&part_ptr)
            .arg(&meta_ptr)
            .arg(&scale);
        b.arg(&n_rep_i)
            .arg(&h_i)
            .arg(&l_i)
            .arg(&rpb_i)
            .arg(&chunk_i)
            .arg(&nch_i);
        b.arg(&q_hs).arg(&q_rs).arg(&k_hs).arg(&v_hs);
        let sel_args = sel.as_ref().map(|(_, ptr, ws)| (ptr + (r0 * ws * 4) as u64, *ws as i32));
        if let Some((ptr, ws)) = &sel_args {
            b.arg(ptr).arg(ws);
        }
        b.arg(&base_ptr);
        let cfg_s = LaunchConfig {
            grid_dim: (nchunks as u32, kvh as u32, z as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { b.launch(cfg_s) }.w()?;
        let mut b = stream.launch_builder(&comb);
        b.arg(&part_ptr)
            .arg(&meta_ptr)
            .arg(&op)
            .arg(&h_i)
            .arg(&rows_i)
            .arg(&l_i);
        b.arg(&chunk_i).arg(&nch_i).arg(&out_rs).arg(&out_hs).arg(&base_ptr);
        let cfg_c = LaunchConfig {
            grid_dim: (h as u32, rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { b.launch(cfg_c) }.w()?;
        // part / meta are freed stream-ordered after the launches
        drop((part, meta));
        r0 += rows;
    }
    Ok(Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        Shape::from((1, m, h * HEAD_DIM)),
    )))
}

/// Split attention (TITAN_KV_SPILL): every row of `q` (1, h, m, 256) over ALL keys of the device part `k`, `v`
/// (1, kvh, n, 256) — the rows' own keys live in the host part — as `(o, lse)`: `o` (1, h, m, 256) F32 normalised and
/// `lse` (1, h, m, 1) its log-sum-exp, for merging with the host part's. The split kernel runs once per row as a
/// one-row call over `n` keys; its chunk partials are combined here.
pub(crate) fn decode_partial(q: &Tensor, k: &Tensor, v: &Tensor, p: &SdpaParams) -> Result<(Tensor, Tensor)> {
    let Device::Cuda(dev) = q.device() else {
        candle_core::bail!("flash-decode partial: CUDA only");
    };
    if !supported(q, k, v, p) {
        candle_core::bail!("flash-decode partial: unsupported q {:?} k {:?} {:?}", q.shape(), k.shape(), k.dtype());
    }
    let (_, h, m, _) = q.dims4()?;
    let (_, kvh, n, _) = k.dims4()?;
    let n_rep = h / kvh;
    let chunk = CHUNK;
    let nchunks = n.div_ceil(chunk);
    let q = q.contiguous()?;
    let stream = dev.cuda_stream();
    let (q_ptr, k_ptr, v_ptr) = (dptr(&q, &stream)?, dptr(k, &stream)?, dptr(v, &stream)?);
    let (k_hs, v_hs) = (k.stride()[1] as u64, v.stride()[1] as u64);
    let fp8 = k.dtype() == DType::F8E4M3;
    let split = func(&dev, (if n_rep <= 8 { 0 } else if n_rep <= 16 { 1 } else { 2 }) + if fp8 { 4 } else { 0 })?;
    let mut os = Vec::with_capacity(m);
    let mut ls = Vec::with_capacity(m);
    for r in 0..m {
        let part = unsafe { dev.alloc::<f32>(h * nchunks * HEAD_DIM)? };
        let meta = unsafe { dev.alloc::<f32>(h * nchunks * 2)? };
        let (part_ptr, meta_ptr) = {
            let (a, _ga) = part.device_ptr(&stream);
            let (b, _gb) = meta.device_ptr(&stream);
            (a, b)
        };
        let qp = q_ptr + (r * HEAD_DIM * 2) as u64;
        let (n_rep_i, h_i, l_i, rows_i, chunk_i, nch_i) = (n_rep as i32, h as i32, n as i32, 1i32, chunk as i32, nchunks as i32);
        let (q_hs, q_rs) = ((m * HEAD_DIM) as i32, HEAD_DIM as i32);
        let scale = p.softmax_scale;
        let mut b = stream.launch_builder(&split);
        b.arg(&qp).arg(&k_ptr).arg(&v_ptr).arg(&part_ptr).arg(&meta_ptr).arg(&scale);
        b.arg(&n_rep_i).arg(&h_i).arg(&l_i).arg(&rows_i).arg(&chunk_i).arg(&nch_i);
        b.arg(&q_hs).arg(&q_rs).arg(&k_hs).arg(&v_hs).arg(&NO_BASE);
        let cfg_s = LaunchConfig { grid_dim: (nchunks as u32, kvh as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg_s) }.w()?;
        let part = Tensor::from((Storage::Cuda(CudaStorage::wrap_cuda_slice(part, dev.clone())), Shape::from((h, nchunks, HEAD_DIM))));
        let meta = Tensor::from((Storage::Cuda(CudaStorage::wrap_cuda_slice(meta, dev.clone())), Shape::from((h, nchunks, 2))));
        let mc = meta.narrow(2, 0, 1)?; // (h, nchunks, 1)
        let sc = meta.narrow(2, 1, 1)?;
        let mx = mc.max_keepdim(1)?; // (h, 1, 1)
        let w = mc.broadcast_sub(&mx)?.exp()?;
        let sum = (&w * &sc)?.sum_keepdim(1)?; // (h, 1, 1)
        let o = part.broadcast_mul(&w)?.sum_keepdim(1)?.broadcast_div(&sum)?; // (h, 1, 256)
        let lse = (mx + sum.log()?)?; // (h, 1, 1)
        os.push(o);
        ls.push(lse);
    }
    let o = Tensor::cat(&os, 1)?.unsqueeze(0)?; // (1, h, m, 256)
    let lse = Tensor::cat(&ls, 1)?.unsqueeze(0)?; // (1, h, m, 1)
    Ok((o, lse))
}
