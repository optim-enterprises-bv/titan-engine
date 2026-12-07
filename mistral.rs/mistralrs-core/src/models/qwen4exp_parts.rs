//! qwen4exp (Qwen3.8-Flash-Next) pieces on top of the qwen35moe trunk: the hyper-connection streams that replace the
//! layer norms, and the PLE n-gram hash embedding block. After llama.cpp `src/models/qwen4exp.cpp` and transformers
//! `modeling_qwen4_exp.py`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Result, Tensor, D};
use mistralrs_quant::{GgufMatMul, QuantMethod, QuantMethodConfig};

use crate::gguf::Content;

pub(crate) const ARCH: &str = "qwen4exp";
/// Floor of |gate| before the signed square root of the PLE gate.
const PLE_GATE_FLOOR: f64 = 1e-6;
/// Positions a PLE or QSA state can step back (a rejected speculative draft): more than the widest verification.
pub(crate) const STATE_REWIND: usize = 16;
/// kvalues_iq4nl (ggml-common.h).
const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
const IQ4NL_BLOCK: usize = 32;
const IQ4NL_BYTES: usize = 18;

/// A projection and its quantized weight (for `fused::q8_0_matvec`).
struct Proj {
    m: Arc<dyn QuantMethod>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    q: Arc<candle_core::quantized::QTensor>,
}

impl Proj {
    fn load(q: candle_core::quantized::QTensor) -> Result<Self> {
        let q = Arc::new(q);
        let m: Arc<dyn QuantMethod> = Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf { q_weight: q.clone(), b: None })?);
        Ok(Self { m, q })
    }

    /// `x @ w.T` as f32.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(y) = fused::q8_0_matvec(&self.q, x)? {
            return Ok(y);
        }
        self.m.forward(x)?.to_dtype(DType::F32)
    }
}

fn linear(q: candle_core::quantized::QTensor) -> Result<Arc<dyn QuantMethod>> {
    Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf { q_weight: Arc::new(q), b: None })?))
}

/// A BF16/F32 file tensor requantized to Q8_0 (the decode matvec reads a quarter of the f32 bytes).
fn linear_q8<R: std::io::Seek + std::io::Read>(ct: &mut Content<'_, R>, name: &str, device: &Device) -> Result<Arc<dyn QuantMethod>> {
    let w = ct.tensor(name, &Device::Cpu)?.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;
    linear(candle_core::quantized::QTensor::quantize_onto(&w, GgmlDType::Q8_0, device)?)
}

fn f32_tensor<R: std::io::Seek + std::io::Read>(ct: &mut Content<'_, R>, name: &str, device: &Device) -> Result<Tensor> {
    ct.tensor(name, device)?.dequantize(device)?.to_dtype(DType::F32)
}

/// Outputs from which `pow2_sum` adds halves as whole tensors: fast_sum gives every output element its own block of
/// only the reduced length's threads (a 512-token hc mix over 4 streams, ~3.4 ms).
const TREE_SUM_MIN_OUT: usize = 1 << 16;

/// `x.sum(dim)` for a power-of-two `dim`, past `TREE_SUM_MIN_OUT` outputs as fast_sum's own pairwise halving
/// (`shr[t] += shr[t + s]` for s = n/2, ..., 1); the same f32 sums in the same order.
pub(crate) fn pow2_sum(x: &Tensor, dim: usize) -> Result<Tensor> {
    let n = x.dim(dim)?;
    if !n.is_power_of_two() || x.elem_count() / n < TREE_SUM_MIN_OUT {
        return x.sum(dim);
    }
    let mut x = x.clone();
    let mut w = n;
    while w > 1 {
        w /= 2;
        x = (x.narrow(dim, 0, w)? + x.narrow(dim, w, w)?)?;
    }
    x.squeeze(dim)
}

/// The hyper-connection ops as single `titan_fused` launches (f32 on CUDA), each the same f32 operations in the same
/// order as the candle ops it replaces.
#[cfg(feature = "cuda")]
mod fused {
    use super::*;
    use candle_core::cuda::cudarc::driver::{CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
    use candle_core::cuda::CudaStorage;
    use candle_core::Storage;

    use crate::models::quantized_qwen35_moe::TITAN_FUSED_PTX;

    const BLOCK: u32 = 256;
    /// fast_sum's widest block.
    const MAX_BLOCK: usize = 1024;
    /// Streams `titan_hc_mix_f32` sums in registers.
    const MAX_HC: usize = 32;

    pub(super) fn usable(ts: &[&Tensor]) -> bool {
        ts.iter().all(|t| t.device().is_cuda() && t.dtype() == DType::F32)
    }

    fn dev(t: &Tensor) -> Result<candle_core::cuda::CudaDevice> {
        match t.device() {
            Device::Cuda(d) => Ok(d.clone()),
            _ => candle_core::bail!("{ARCH} fused: not on CUDA"),
        }
    }

    /// Device address of a contiguous tensor's first element.
    fn addr(t: &Tensor) -> Result<u64> {
        let stream = dev(t)?.cuda_stream();
        let (st, l) = t.storage_and_layout();
        let Storage::Cuda(cs) = &*st else {
            candle_core::bail!("{ARCH} fused: not on CUDA");
        };
        let (p, bytes) = match t.dtype() {
            DType::F32 => (cs.as_cuda_slice::<f32>()?.device_ptr(&stream).0, 4),
            DType::BF16 => (cs.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0, 2),
            d => candle_core::bail!("{ARCH} fused: dtype {d:?}"),
        };
        Ok(p + (l.start_offset() * bytes) as u64)
    }

    fn wrap(out: CudaSlice<f32>, d: &candle_core::cuda::CudaDevice, shape: &[usize]) -> Tensor {
        Tensor::from((Storage::Cuda(CudaStorage::wrap_cuda_slice(out, d.clone())), candle_core::Shape::from(shape)))
    }

    fn grid(n: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: (n.div_ceil(BLOCK as usize) as u32, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
    }

    /// Threads of `titan_kth_desc_f32` (one per radix bin).
    const KTH_BLOCK: u32 = 256;

    /// Per row `i` of `scores` `(r, n)` f32, its value at descending rank min((pos + i + 1) / ratio, top).max(1) - 1,
    /// `(r, 1)`: what a full sort and a gather give, by radix select. `None` when the kernel does not apply.
    pub(super) fn kth_desc(
        scores: &Tensor,
        pos: usize,
        ratio: usize,
        top: usize,
    ) -> Result<Option<Tensor>> {
        if !usable(&[scores]) {
            return Ok(None);
        }
        let scores = scores.contiguous()?;
        let (r, n) = scores.dims2()?;
        let d = dev(&scores)?;
        let out = unsafe { d.alloc::<f32>(r)? };
        let f = d.get_or_load_custom_func("titan_kth_desc_f32", "titan_fused_oxide", TITAN_FUSED_PTX)?;
        let (ps, po) = (addr(&scores)?, out.device_ptr(&d.cuda_stream()).0);
        let (n32, p32, ra32, t32) = (n as u32, pos as u32, ratio as u32, top as u32);
        let mut b = f.builder();
        b.arg(&ps).arg(&po).arg(&n32).arg(&p32).arg(&ra32).arg(&t32);
        let cfg = LaunchConfig { grid_dim: (r as u32, 1, 1), block_dim: (KTH_BLOCK, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.map_err(candle_core::Error::wrap)?;
        let y = wrap(out, &d, &[r, 1]);
        Ok(Some(y))
    }

    /// Fewest rows whose matvec runs on the int8 MMA rows kernel; fewer stay on the matvec kernels.
    const MATVEC_MMQ_MIN_ROWS: usize = 3;

    /// Most rows the `titan_q8_0_matvec_r*` kernels take.
    const MATVEC_ROWS: usize = 8;
    /// Values per thread step of those kernels (their MV_VEC), and the fewest steps a thread is given.
    const MATVEC_VEC: usize = 4;
    const MATVEC_MIN_STEPS: usize = 2;
    const MATVEC_BLOCK: u32 = 256;
    /// Q8_0 values per block.
    const Q8_0_BLOCK: usize = 32;

    /// `x @ w.T` f32 for a Q8_0 `w` `(n, k)` and at most `MATVEC_ROWS` f32 rows: K split over up to 256 threads per
    /// output (the stock matvec gives a 260-output, K = 8192 projection one warp per output). `None` elsewhere.
    pub(super) fn q8_0_matvec(w: &candle_core::quantized::QTensor, x: &Tensor) -> Result<Option<Tensor>> {
        let (n, k) = match w.shape().dims() {
            &[n, k] => (n, k),
            _ => return Ok(None),
        };
        let rows = x.elem_count() / k.max(1);
        if w.dtype() != GgmlDType::Q8_0 || !usable(&[x]) || x.dim(D::Minus1)? != k || rows == 0
            || rows > MATVEC_ROWS || k % Q8_0_BLOCK != 0
        {
            return Ok(None);
        }
        let x = x.contiguous()?;
        // the kernel reads x 16 bytes at a time
        if addr(&x)? % 16 != 0 {
            return Ok(None);
        }
        let d = dev(&x)?;
        if rows >= MATVEC_MMQ_MIN_ROWS {
            let q8 = mistralrs_quant::mmvq_rows::quantize_rows(&x.reshape((rows, k))?)?;
            let y = mistralrs_quant::mmvq_rows::q8_0_mma_rows(w, &q8)?.to_dtype(DType::F32)?;
            let mut dims = x.dims().to_vec();
            *dims.last_mut().expect("rank > 0") = n;
            return Ok(Some(y.reshape(dims)?));
        }
        let tpr = (k / MATVEC_VEC / MATVEC_MIN_STEPS).next_power_of_two().clamp(32, MATVEC_BLOCK as usize) as u32;
        let name = match rows {
            1 => "titan_q8_0_matvec_r1",
            2 => "titan_q8_0_matvec_r2",
            3 | 4 => "titan_q8_0_matvec_r4",
            _ => "titan_q8_0_matvec_r8",
        };
        let per_block = MATVEC_BLOCK / tpr;
        let y = unsafe { d.alloc::<f32>(rows * n)? };
        let f = d.get_or_load_custom_func(name, "titan_fused_oxide", TITAN_FUSED_PTX)?;
        let (pw, px, py) = (w.device_ptr()? as u64, addr(&x)?, y.device_ptr(&d.cuda_stream()).0);
        let (n32, k32, r32) = (n as u32, k as u32, rows as u32);
        let mut b = f.builder();
        b.arg(&pw).arg(&px).arg(&py).arg(&n32).arg(&k32).arg(&r32).arg(&tpr);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(per_block), 1, 1),
            block_dim: (MATVEC_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { b.launch(cfg) }.map_err(candle_core::Error::wrap)?;
        let mut dims = x.dims().to_vec();
        *dims.last_mut().expect("rank > 0") = n;
        Ok(Some(wrap(y, &d, &dims)))
    }

    pub(super) fn grouped_rms(x: &Tensor, w: &Tensor, hc: usize, eps: f64) -> Result<Tensor> {
        let x = x.contiguous()?;
        let w = w.contiguous()?;
        let d = dev(&x)?;
        let e = x.dim(D::Minus1)? / hc;
        let groups = x.elem_count() / e;
        let out = unsafe { d.alloc::<f32>(x.elem_count())? };
        let f = d.get_or_load_custom_func("titan_grouped_rms_f32", "titan_fused_oxide", TITAN_FUSED_PTX)?;
        let (px, pw, po) = (addr(&x)?, addr(&w)?, out.device_ptr(&d.cuda_stream()).0);
        let (e32, hc32, inv_e, eps32) = (e as u32, hc as u32, (1f64 / e as f64) as f32, eps as f32);
        let block = e.min(MAX_BLOCK).next_power_of_two() as u32;
        let mut b = f.builder();
        b.arg(&px).arg(&pw).arg(&po).arg(&e32).arg(&hc32).arg(&inv_e).arg(&eps32);
        let cfg = LaunchConfig { grid_dim: (groups as u32, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.map_err(candle_core::Error::wrap)?;
        let y = wrap(out, &d, x.dims());
        Ok(y)
    }

    /// `li` `(.., rank + hc)` -> silu(li[.., :rank] / hc) and, with `inject`, sigmoid(li[.., rank:] / hc) * 2.
    pub(super) fn gates(li: &Tensor, rank: usize, hc: usize, inject: bool) -> Result<(Tensor, Option<Tensor>)> {
        let li = li.contiguous()?;
        let d = dev(&li)?;
        let mut lead = li.dims().to_vec();
        lead.pop();
        let rows: usize = lead.iter().product();
        let lo = unsafe { d.alloc::<f32>(rows * rank)? };
        let inj = if inject { Some(unsafe { d.alloc::<f32>(rows * hc)? }) } else { None };
        let f = d.get_or_load_custom_func("titan_hc_gates_f32", "titan_fused_oxide", TITAN_FUSED_PTX)?;
        let stream = d.cuda_stream();
        let (pl, plo) = (addr(&li)?, lo.device_ptr(&stream).0);
        let pinj = inj.as_ref().map_or(0u64, |s| s.device_ptr(&stream).0);
        // the kernel's row width is rank + its hc argument: the final mixer's li carries no inject logits
        let (r32, k32, h32, inv) = (rows as u32, rank as u32, if inject { hc as u32 } else { 0 }, (1f64 / hc as f64) as f32);
        if li.dim(D::Minus1)? != rank + h32 as usize {
            candle_core::bail!("{ARCH} fused: hc gates over {:?} for rank {rank}, inject {inject}", li.dims());
        }
        let mut b = f.builder();
        b.arg(&pl).arg(&plo).arg(&pinj).arg(&r32).arg(&k32).arg(&h32).arg(&inv);
        unsafe { b.launch(grid(rows * (rank + hc))) }.map_err(candle_core::Error::wrap)?;
        let shape = |n: usize| [lead.as_slice(), &[n]].concat();
        let lo = wrap(lo, &d, &shape(rank));
        let inj = inj.map(|s| wrap(s, &d, &shape(hc)));
        Ok((lo, inj))
    }

    /// The mixed input `(.., e)`: the mean over the streams of xn * sigmoid(glogit), both `(.., hc * e)`.
    pub(super) fn mix(xn: &Tensor, glogit: &Tensor, hc: usize) -> Result<Option<Tensor>> {
        if !hc.is_power_of_two() || hc > MAX_HC {
            return Ok(None);
        }
        let (xn, gl) = (xn.contiguous()?, glogit.contiguous()?);
        let d = dev(&xn)?;
        let mut dims = xn.dims().to_vec();
        let e = dims.pop().expect("rank > 0") / hc;
        let rows: usize = dims.iter().product();
        let out = unsafe { d.alloc::<f32>(rows * e)? };
        let f = d.get_or_load_custom_func("titan_hc_mix_f32", "titan_fused_oxide", TITAN_FUSED_PTX)?;
        let (px, pg, po) = (addr(&xn)?, addr(&gl)?, out.device_ptr(&d.cuda_stream()).0);
        let (r32, e32, h32, inv) = (rows as u32, e as u32, hc as u32, (1f64 / hc as f64) as f32);
        let mut b = f.builder();
        b.arg(&px).arg(&pg).arg(&po).arg(&r32).arg(&e32).arg(&h32).arg(&inv);
        unsafe { b.launch(grid(rows * e)) }.map_err(candle_core::Error::wrap)?;
        dims.push(e);
        let y = wrap(out, &d, &dims);
        Ok(Some(y))
    }

    /// `hc_combine` with `out` f32 or bf16.
    pub(super) fn combine(x: &Tensor, out: &Tensor, w: &Tensor) -> Result<Tensor> {
        let (x, o, w) = (x.contiguous()?, out.contiguous()?, w.contiguous()?);
        let d = dev(&x)?;
        let (b0, t, hd) = x.dims3()?;
        let hc = w.dim(D::Minus1)?;
        let (rows, e) = (b0 * t, hd / hc);
        let y = unsafe { d.alloc::<f32>(x.elem_count())? };
        let f = d.get_or_load_custom_func("titan_hc_combine_f32", "titan_fused_oxide", TITAN_FUSED_PTX)?;
        let po = addr(&o)?;
        let (pof, pob) = if o.dtype() == DType::BF16 { (0u64, po) } else { (po, 0u64) };
        let (px, pw, py) = (addr(&x)?, addr(&w)?, y.device_ptr(&d.cuda_stream()).0);
        let (r32, e32, h32) = (rows as u32, e as u32, hc as u32);
        let mut b = f.builder();
        b.arg(&px).arg(&pof).arg(&pob).arg(&pw).arg(&py).arg(&r32).arg(&e32).arg(&h32);
        unsafe { b.launch(grid(x.elem_count())) }.map_err(candle_core::Error::wrap)?;
        let y = wrap(y, &d, x.dims());
        Ok(y)
    }
}

/// RMS over each of the `hc` groups of the last dim, times `w` (`hc * e`, the converter's folded 1 + w).
pub(crate) fn grouped_rms(x: &Tensor, w: &Tensor, hc: usize, eps: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if fused::usable(&[x, w]) {
        return fused::grouped_rms(x, w, hc, eps);
    }
    grouped_rms_ops(x, w, hc, eps)
}

fn grouped_rms_ops(x: &Tensor, w: &Tensor, hc: usize, eps: f64) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let e = dims[dims.len() - 1] / hc;
    let mut g = dims[..dims.len() - 1].to_vec();
    g.extend([hc, e]);
    let xg = x.reshape(g)?;
    let inv = (xg.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?.recip()?;
    xg.broadcast_mul(&inv)?.reshape(dims)?.broadcast_mul(w)
}

/// One hyper-connection module: the sub-block input mixed from the `hc` streams, and (unless it is the final
/// mixer) the weights that scatter the sub-block output back into the streams.
pub(crate) struct HcMix {
    norm: Tensor,
    down: Proj,
    up: Proj,
    hc: usize,
    low_rank: usize,
    inject: bool,
    eps: f64,
}

impl HcMix {
    /// `prefix` `blk.N.hc_attn`, `blk.N.hc_ffn` (down and inject merged as `<prefix>_down_inject`) or `output_hc`.
    pub(crate) fn load<R: std::io::Seek + std::io::Read>(
        ct: &mut Content<'_, R>,
        prefix: &str,
        hc: usize,
        low_rank: usize,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        let norm = f32_tensor(ct, &format!("{prefix}_norm.weight"), device)?.flatten_all()?;
        let merged = format!("{prefix}_down_inject.weight");
        let (down, inject) = if ct.has_tensor(&merged) {
            (Proj::load(ct.tensor(&merged, device)?)?, true)
        } else {
            if ct.has_tensor(&format!("{prefix}_inject.weight")) {
                candle_core::bail!("{prefix}: separate hc down / inject weights are not supported, re-convert with merges");
            }
            (Proj::load(ct.tensor(&format!("{prefix}_down.weight"), device)?)?, false)
        };
        let up = Proj::load(ct.tensor(&format!("{prefix}_up.weight"), device)?)?;
        Ok(Self { norm, down, up, hc, low_rank, inject, eps })
    }

    /// `x` `(b, t, hc * e)` f32 -> the mixed input `(b, t, e)` and the scatter weights `(b, t, hc)`.
    pub(crate) fn mix(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let (b, t, hd) = x.dims3()?;
        let e = hd / self.hc;
        let xn = grouped_rms(x, &self.norm, self.hc, self.eps)?;
        #[cfg(feature = "cuda")]
        if fused::usable(&[&xn]) {
            let li = self.down.forward(&xn)?;
            let (lo, inject) = fused::gates(&li, self.low_rank, self.hc, self.inject)?;
            let glogit = self.up.forward(&lo)?;
            if let Some(mixed) = fused::mix(&xn, &glogit, self.hc)? {
                return Ok((mixed, inject));
            }
        }
        let li = (self.down.forward(&xn)? / self.hc as f64)?;
        let lo = candle_nn::ops::silu(&li.narrow(2, 0, self.low_rank)?.contiguous()?)?;
        let gate = candle_nn::ops::sigmoid(&self.up.forward(&lo)?)?;
        let mixed = (pow2_sum(&(xn * gate)?.reshape((b, t, self.hc, e))?, 2)? / self.hc as f64)?;
        let inject = if self.inject {
            let logits = li.narrow(2, self.low_rank, self.hc)?.contiguous()?;
            Some((candle_nn::ops::sigmoid(&logits)? * 2.0)?)
        } else {
            None
        };
        Ok((mixed, inject))
    }
}

/// `x + out * w` per stream: `x` `(b, t, hc * e)`, `out` `(b, t, e)`, `w` `(b, t, hc)`.
pub(crate) fn hc_combine(x: &Tensor, out: &Tensor, w: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if fused::usable(&[x, w]) && matches!(out.dtype(), DType::F32 | DType::BF16) && out.device().is_cuda() {
        return fused::combine(x, out, w);
    }
    hc_combine_ops(x, out, w)
}

fn hc_combine_ops(x: &Tensor, out: &Tensor, w: &Tensor) -> Result<Tensor> {
    let (b, t, hd) = x.dims3()?;
    let add = out.to_dtype(DType::F32)?.unsqueeze(2)?.broadcast_mul(&w.unsqueeze(3)?)?;
    x + add.reshape((b, t, hd))?
}

/// The `hc` copies of the embedding the streams start from: `(b, t, e)` -> `(b, t, hc * e)`.
pub(crate) fn hc_init(x: &Tensor, hc: usize) -> Result<Tensor> {
    x.to_dtype(DType::F32)?.repeat((1, 1, hc))
}

const PAGE_BYTES: usize = 4096;


/// `TITAN_PLE_TIMING=1`: log the mean PLE table gather time every 256 calls.
fn ple_timing() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_PLE_TIMING", false))
}

/// MADV_RANDOM over the mapped PLE table. Its rows are read at hashed, scattered
/// offsets; with the default read-around a cold row's fault reads ~128 KiB, filling the page cache with unused rows
/// that push out the tiered experts' host bytes.
fn advise_random(map: &memmap2::Mmap, off: usize, len: usize) {
    let a = map.as_ptr() as usize + off;
    let a0 = a & !(PAGE_BYTES - 1);
    unsafe { libc::madvise(a0 as *mut libc::c_void, len + (a - a0), libc::MADV_RANDOM) };
}

/// Per sequence slot: the last `ngram - 1 + STATE_REWIND` tokens and `history_len() + STATE_REWIND` conv rows (the
/// oldest zero until filled), valid for the next position `pos`; a pass up to `STATE_REWIND` positions back trims them.
struct PleState {
    pos: usize,
    tokens: Vec<u32>,
    hist: Tensor,
}

/// PLE: each token gathers `n_heads` rows of the n-gram hash table (in the GGUF mmap), projects them to a value and
/// one key per stream, gates the value per stream, and adds it plus a dilated causal conv of its normed copy.
pub(crate) struct Ple {
    table: Arc<memmap2::Mmap>,
    table_off: usize,
    table_rows: usize,
    head_dim: usize,
    n_heads: usize,
    ngram: usize,
    per_gram: usize,
    eos: u32,
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    vocab: Vec<u64>,
    key: Arc<dyn QuantMethod>,
    value: Arc<dyn QuantMethod>,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    /// `(hc * e, kernel)` f32: tap k reads `(kernel - 1 - k) * dilation` positions back
    conv: Tensor,
    kernel: usize,
    dilation: usize,
    hc: usize,
    eps: f64,
    state: Mutex<HashMap<usize, PleState>>,
}

/// Any GGUF integer value as u64 (the converter writes these arrays as I32, U32, I64 or U64).
pub(crate) fn int_u64(x: &candle_core::quantized::gguf_file::Value) -> Result<u64> {
    x.to_u64()
        .or_else(|_| x.to_u32().map(u64::from))
        .or_else(|_| x.to_i64().map(|v| v as u64))
        .or_else(|_| x.to_i32().map(|v| v as u64))
}

fn u64s(v: &candle_core::quantized::gguf_file::Value) -> Result<Vec<u64>> {
    v.to_vec()?.iter().map(int_u64).collect()
}

impl Ple {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load<R: std::io::Seek + std::io::Read>(
        ct: &mut Content<'_, R>,
        layer: usize,
        hc: usize,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        let md = ct.get_metadata();
        let get = |k: &str| md.get(&format!("{ARCH}.{k}")).ok_or_else(|| candle_core::Error::msg(format!("{ARCH}: missing {k}")));
        let ngram = get("ple.ngram_size")?.to_u32()? as usize;
        let per_gram = get("ple.heads_per_ngram")?.to_u32()? as usize;
        let kernel = get("ple.conv_kernel")?.to_u32()? as usize;
        let eos = get("ple.eos_token_id")?.to_u32()?;
        let head_dim = get("embedding_length_per_layer_input")?.to_u32()? as usize;
        let multipliers = u64s(get("ple.layer_multipliers")?)?;
        let offsets = u64s(get("ple.head_offsets")?)?;
        let vocab = u64s(get("ple.head_vocab_sizes")?)?;
        let n_heads = (ngram - 1) * per_gram;
        if multipliers.len() < ngram || offsets.len() < n_heads || vocab.len() < n_heads {
            candle_core::bail!("{ARCH}: PLE hash constants shorter than {ngram} / {n_heads}");
        }
        let name = "per_layer_token_embd.weight";
        let info = ct.tensor_info(name)?;
        if info.ggml_dtype != GgmlDType::IQ4NL || head_dim % IQ4NL_BLOCK != 0 {
            candle_core::bail!("{ARCH}: PLE table {:?} rows of {head_dim}: only IQ4_NL is read in place", info.ggml_dtype);
        }
        let table_rows = info.shape.dims()[0];
        let (table, table_off) = ct
            .tensor_mapped(name)
            .ok_or_else(|| candle_core::Error::msg(format!("{ARCH}: the PLE table needs the GGUF memory-mapped")))?;
        let row_bytes = head_dim / IQ4NL_BLOCK * IQ4NL_BYTES;
        advise_random(&table, table_off, table_rows * row_bytes);
        let p = |s: &str| format!("blk.{layer}.{s}");
        let conv = f32_tensor(ct, &p("ple_conv1d.weight"), device)?; // GGUF {kernel, hc*e}: (hc*e, kernel)
        Ok(Self {
            table,
            table_off,
            table_rows,
            head_dim,
            n_heads,
            ngram,
            per_gram,
            eos,
            multipliers,
            offsets,
            vocab,
            key: linear_q8(ct, &p("ple_key.weight"), device)?,
            value: linear_q8(ct, &p("ple_value.weight"), device)?,
            norm_key: f32_tensor(ct, &p("ple_norm_key.weight"), device)?.flatten_all()?,
            norm_query: f32_tensor(ct, &p("ple_norm_query.weight"), device)?.flatten_all()?,
            norm_conv: f32_tensor(ct, &p("ple_norm_conv.weight"), device)?.flatten_all()?,
            conv,
            kernel,
            dilation: ngram,
            hc,
            eps,
            state: Mutex::new(HashMap::new()),
        })
    }

    fn history_len(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// The `n_heads` table rows of each token: `toks` is the prefix context (oldest first) followed by the new tokens.
    fn rows(&self, ctx: &[u32], new: usize) -> Vec<u32> {
        let n_prev = self.ngram - 1;
        let base = ctx.len() - new;
        let mut idx = Vec::with_capacity(new * self.n_heads);
        for i in 0..new {
            let p = base + i;
            let mut gram = vec![self.eos as u64; self.ngram];
            gram[0] = ctx[p] as u64;
            let mut cut = false;
            for s in 1..=n_prev {
                let t = if p >= s && !cut { Some(ctx[p - s]) } else { None };
                cut = cut || t.is_none() || t == Some(self.eos);
                gram[s] = if cut { self.eos as u64 } else { t.unwrap_or(self.eos) as u64 };
            }
            for n in 2..=self.ngram {
                let mut mixed = gram[0].wrapping_mul(self.multipliers[0]);
                for j in 1..n {
                    mixed ^= gram[j].wrapping_mul(self.multipliers[j]);
                }
                let h0 = (n - 2) * self.per_gram;
                for h in h0..h0 + self.per_gram {
                    idx.push((mixed % self.vocab[h] + self.offsets[h]) as u32);
                }
            }
        }
        idx
    }

    /// IQ4_NL rows of the mapped table, dequantized: `(rows.len(), head_dim)` flattened.
    fn gather(&self, rows: &[u32]) -> Result<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let r = self.gather_rows(rows);
        if ple_timing() {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let us = US.fetch_add(t0.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed) + t0.elapsed().as_micros() as u64;
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n % 256 == 0 {
                tracing::info!("{ARCH} PLE gather: {n} calls, mean {} us", us / n);
            }
        }
        r
    }

    fn gather_rows(&self, rows: &[u32]) -> Result<Vec<f32>> {
        let row_bytes = self.head_dim / IQ4NL_BLOCK * IQ4NL_BYTES;
        {
            // queue every row's page read before the first touch: cold rows fault in parallel, not one by one
            let base = self.table.as_ptr() as usize + self.table_off;
            for &r in rows.iter().filter(|r| (**r as usize) < self.table_rows) {
                let a = base + r as usize * row_bytes;
                let a0 = a & !(PAGE_BYTES - 1);
                unsafe { libc::madvise(a0 as *mut libc::c_void, a + row_bytes - a0, libc::MADV_WILLNEED) };
            }
        }
        let mut out = vec![0f32; rows.len() * self.head_dim];
        for (r, o) in rows.iter().zip(out.chunks_exact_mut(self.head_dim)) {
            if *r as usize >= self.table_rows {
                candle_core::bail!("{ARCH}: PLE row {r} past the table ({})", self.table_rows);
            }
            let src = &self.table[self.table_off + *r as usize * row_bytes..][..row_bytes];
            for (blk, ob) in src.chunks_exact(IQ4NL_BYTES).zip(o.chunks_exact_mut(IQ4NL_BLOCK)) {
                let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for j in 0..16 {
                    let q = blk[2 + j];
                    ob[j] = d * KVALUES_IQ4NL[(q & 0xF) as usize] as f32;
                    ob[j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        Ok(out)
    }

    /// Host copy of `slot`'s history as it stood right after position `pos - 1` (at most `STATE_REWIND` back from its
    /// newest): `(tokens, rows)`, `None` when the slot has none covering `pos`.
    pub(crate) fn snapshot(&self, slot: usize, pos: usize) -> Result<Option<(Vec<u32>, Tensor)>> {
        let states = self.state.lock().expect("ple state poisoned");
        let Some(s) = states.get(&slot).filter(|s| s.pos >= pos && s.pos - pos <= STATE_REWIND) else {
            return Ok(None);
        };
        let back = s.pos - pos;
        let rows = s.hist.dim(0)?;
        let mut tokens = s.tokens.clone();
        tokens.truncate(tokens.len().saturating_sub(back));
        // the same row count as a live state: the rows a rewind would drop are zeros in front
        let kept = s.hist.narrow(0, 0, rows - back)?;
        let hist = if back > 0 { Tensor::cat(&[&Tensor::zeros((back, kept.dim(1)?), DType::F32, kept.device())?, &kept], 0)? } else { kept };
        Ok(Some((tokens, hist.to_device(&Device::Cpu)?)))
    }

    /// Put a `snapshot` back as `slot`'s history at `pos`.
    pub(crate) fn restore(&self, slot: usize, pos: usize, tokens: &[u32], rows: &Tensor, device: &Device) -> Result<()> {
        let hist = rows.to_device(device)?;
        self.state.lock().expect("ple state poisoned").insert(slot, PleState { pos, tokens: tokens.to_vec(), hist });
        Ok(())
    }

    /// `x + ple(x)` for one sequence: `x` `(1, t, hc * e)`, `tokens` its `t` new ids at positions `pos..pos + t` of
    /// recurrent slot `slot`.
    pub(crate) fn forward(&self, x: &Tensor, tokens: &[u32], slot: usize, pos: usize) -> Result<Tensor> {
        let prep = self.prepare(tokens, slot, pos, x)?;
        let (y, hist) = self.apply(x, &prep.emb, &prep.kept)?;
        self.commit(slot, pos + tokens.len(), prep.tokens, hist);
        Ok(y)
    }

    /// The host side of `forward`: the n-gram rows of `tokens` uploaded, and the slot's conv rows up to `pos` as a
    /// fixed `(hist_len + STATE_REWIND, hc * e)` block (rows a rewind dropped are zeros in front).
    pub(crate) fn prepare(&self, tokens: &[u32], slot: usize, pos: usize, x: &Tensor) -> Result<PlePrep> {
        let (b, t, _) = x.dims3()?;
        if b != 1 || tokens.len() != t {
            candle_core::bail!("{ARCH}: PLE runs one sequence at a time, got {:?} for {} tokens", x.dims(), tokens.len());
        }
        let mut host = self.prepare_host(tokens, slot, pos)?;
        let emb = Tensor::from_vec(std::mem::take(&mut host.emb), (1, t, self.emb_width()), x.device())?;
        self.prepare_finish(host, emb, x)
    }

    /// Width of one token's gathered rows.
    pub(crate) fn emb_width(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// `prepare`'s CPU work (thread-safe, no device calls): the slot's prior state taken out and the n-gram rows of
    /// `tokens` gathered and dequantized.
    pub(crate) fn prepare_host(&self, tokens: &[u32], slot: usize, pos: usize) -> Result<PleHost> {
        let prior = self.state.lock().expect("ple state poisoned").remove(&slot).filter(|s| pos > 0 && s.pos >= pos && s.pos - pos <= STATE_REWIND);
        if prior.is_none() && pos > 0 {
            tracing::warn!("{ARCH}: PLE has no history for slot {slot} at position {pos}; the n-gram window and conv restart");
        }
        let (mut ctx_tokens, back) = match &prior {
            Some(s) => {
                let back = s.pos - pos;
                let mut t = s.tokens.clone();
                t.truncate(t.len().saturating_sub(back));
                (t, back)
            }
            None => (Vec::new(), 0),
        };
        ctx_tokens.extend_from_slice(tokens);
        let emb = self.gather(&self.rows(&ctx_tokens, tokens.len()))?;
        Ok(PleHost { hist: prior.map(|s| (s.hist, back)), ctx_tokens, emb })
    }

    /// `prepare` from its host part and the uploaded rows `emb` `(1, t, emb_width)`.
    pub(crate) fn prepare_finish(&self, host: PleHost, emb: Tensor, x: &Tensor) -> Result<PlePrep> {
        let hd = x.dim(D::Minus1)?;
        let keep_rows = self.history_len() + STATE_REWIND;
        let kept = match host.hist {
            Some((hist, back)) if back > 0 => {
                Tensor::cat(&[&Tensor::zeros((back, hd), DType::F32, x.device())?, &hist.narrow(0, 0, keep_rows - back)?], 0)?
            }
            Some((hist, _)) => hist,
            None => Tensor::zeros((keep_rows, hd), DType::F32, x.device())?,
        };
        let ctx = host.ctx_tokens;
        let keep = ctx.len().min(self.ngram - 1 + STATE_REWIND);
        Ok(PlePrep { emb, kept, tokens: ctx[ctx.len() - keep..].to_vec() })
    }

    /// The device side of `forward` (capturable): `(x + ple(x), the slot's next conv rows)`.
    pub(crate) fn apply(&self, x: &Tensor, emb: &Tensor, kept: &Tensor) -> Result<(Tensor, Tensor)> {
        let (_, t, hd) = x.dims3()?;
        let e = hd / self.hc;
        let hist_len = self.history_len();
        let keep_rows = hist_len + STATE_REWIND;
        let hist = kept.narrow(0, keep_rows - hist_len, hist_len)?;
        let key = grouped_rms(&self.key.forward(emb)?.to_dtype(DType::F32)?, &self.norm_key, self.hc, self.eps)?;
        let value = self.value.forward(emb)?.to_dtype(DType::F32)?; // (1, t, e)
        let query = grouped_rms(x, &self.norm_query, self.hc, self.eps)?;
        let s = ((key * query)?.reshape((1, t, self.hc, e))?.sum(D::Minus1)? / (e as f64).sqrt())?; // (1, t, hc)
        let mag = s.abs()?.maximum(PLE_GATE_FLOOR)?.sqrt()?;
        let sign = ((s.ge(0f64)?.to_dtype(DType::F32)? * 2.0)? - 1.0)?;
        let gate = candle_nn::ops::sigmoid(&(sign * mag)?)?;
        let gated = value.unsqueeze(2)?.broadcast_mul(&gate.unsqueeze(3)?)?.reshape((1, t, hd))?;
        let normed = grouped_rms(&gated, &self.norm_conv, self.hc, self.eps)?.squeeze(0)?; // (t, hd)

        let padded = Tensor::cat(&[&hist, &normed], 0)?; // (hist + t, hd)
        let mut conv: Option<Tensor> = None;
        for k in 0..self.kernel {
            let start = hist_len - (self.kernel - 1 - k) * self.dilation;
            let term = padded.narrow(0, start, t)?.broadcast_mul(&self.conv.narrow(1, k, 1)?.t()?)?;
            conv = Some(match conv {
                Some(c) => (c + term)?,
                None => term,
            });
        }
        let conv = candle_nn::ops::silu(&conv.expect("kernel > 0"))?.unsqueeze(0)?;
        let all = Tensor::cat(&[kept, &normed], 0)?;
        let new_hist = all.narrow(0, all.dim(0)? - keep_rows, keep_rows)?.contiguous()?;
        Ok((((x + gated)? + conv)?, new_hist))
    }

    /// Store `apply`'s conv rows as `slot`'s history at `pos`.
    pub(crate) fn commit(&self, slot: usize, pos: usize, tokens: Vec<u32>, hist: Tensor) {
        self.state.lock().expect("ple state poisoned").insert(slot, PleState { pos, tokens, hist });
    }
}

/// `Ple::prepare_host`'s output: the prior history `(rows, positions rewound)`, the context tokens and the rows.
pub(crate) struct PleHost {
    hist: Option<(Tensor, usize)>,
    ctx_tokens: Vec<u32>,
    pub emb: Vec<f32>,
}

/// `Ple::prepare`'s output for one pass.
pub(crate) struct PlePrep {
    pub emb: Tensor,
    pub kept: Tensor,
    pub tokens: Vec<u32>,
}

/// Indexer state of one sequence slot, valid for positions `0..len`: raw keys, and the pooled (normed, rotated) key of
/// each of the first `nb` complete blocks, both in buffers with spare rows.
struct QsaKeys {
    len: usize,
    buf: Tensor,
    pooled: Tensor,
    nb: usize,
}

/// Keys per bit of a selection bitmap (a QSA block), and blocks per u32 word.
pub(crate) const SEL_KEYS_PER_BIT: usize = 4;
const SEL_BITS: usize = 32;
pub(crate) const SEL_KEYS_PER_WORD: usize = SEL_KEYS_PER_BIT * SEL_BITS;

/// The keys a QSA pass keeps: row i (position `pos + i`) attends the blocks set in row i of `bits` (bit b of word w =
/// keys 128w + 4b .. +4), causally. The attention kernels read it as is; `dense_mask` spells it out for the eager path.
pub(crate) struct QsaSel {
    pub(crate) bits: Tensor,
    pub(crate) pos: usize,
}

impl QsaSel {
    pub(crate) fn host_rows(&self) -> Result<Vec<Vec<u32>>> {
        self.bits.to_vec2::<u32>()
    }

    /// Additive `(rows, kv_len)` mask in `dtype` on `device`: 0 where row i keeps the key and it is causal, -inf elsewhere.
    pub(crate) fn dense_mask(&self, kv_len: usize, dtype: DType, device: &Device) -> Result<Tensor> {
        let rows = self.host_rows()?;
        let mut m = vec![f32::NEG_INFINITY; rows.len() * kv_len];
        for (i, w) in rows.iter().enumerate() {
            let p = self.pos + i;
            for (key, x) in m[i * kv_len..][..kv_len].iter_mut().enumerate().take(p + 1) {
                let blk = key / SEL_KEYS_PER_BIT;
                if w[blk / SEL_BITS] >> (blk % SEL_BITS) & 1 != 0 {
                    *x = 0.0;
                }
            }
        }
        Tensor::from_vec(m, (rows.len(), kv_len), device)?.to_dtype(dtype)
    }
}

/// QSA: each query attends to the `budget / ratio` best blocks of `ratio` consecutive keys (scored by the indexer)
/// plus the incomplete tail block. With at most `budget + ratio - 1` visible keys every block is kept, i.e. dense.
pub(crate) struct Qsa {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    q_norm: Tensor,
    k_norm: Tensor,
    n_heads: usize,
    head_dim: usize,
    budget: usize,
    ratio: usize,
    /// RoPE inverse frequencies over the first `2 * inv_freq.len()` dims (rotate-half layout)
    inv_freq: Vec<f32>,
    eps: f64,
    keys: Mutex<HashMap<usize, QsaKeys>>,
    /// Positions the running prompt will reach: the key buffers grow to it at once, not per chunk.
    planned: std::sync::atomic::AtomicUsize,
    /// `1 << b` for b < 32, (1, 1, 32) u32: packs a row's block flags into bitmap words
    pow2: Tensor,
}

impl Qsa {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load<R: std::io::Seek + std::io::Read>(
        ct: &mut Content<'_, R>,
        layer: usize,
        rope_dims: usize,
        rope_base: f32,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        let md = ct.get_metadata();
        let get = |k: &str| -> Result<usize> {
            Ok(int_u64(md.get(&format!("{ARCH}.attention.{k}")).ok_or_else(|| candle_core::Error::msg(format!("{ARCH}: missing attention.{k}")))?)? as usize)
        };
        let n_heads = get("indexer.head_count")?;
        let head_dim = get("indexer.key_length")?;
        let budget = get("indexer.top_k")?;
        let ratio = match md.get(&format!("{ARCH}.attention.compress_ratios")) {
            Some(v) => v.to_vec()?.get(layer).map(int_u64).transpose()?.unwrap_or(0) as usize,
            None => 0,
        };
        if ratio != SEL_KEYS_PER_BIT || budget % ratio != 0 {
            candle_core::bail!("{ARCH}: layer {layer} has QSA ratio {ratio} for budget {budget} (the kernels take blocks of {SEL_KEYS_PER_BIT})");
        }
        let p = |s: &str| format!("blk.{layer}.indexer.{s}");
        let inv_freq = (0..rope_dims / 2).map(|j| rope_base.powf(-(2.0 * j as f32) / rope_dims as f32)).collect();
        Ok(Self {
            q_proj: linear(ct.tensor(&p("q_proj.weight"), device)?)?,
            k_proj: linear(ct.tensor(&p("k_proj.weight"), device)?)?,
            q_norm: f32_tensor(ct, &p("q_norm.weight"), device)?,
            k_norm: f32_tensor(ct, &p("k_norm.weight"), device)?,
            n_heads,
            head_dim,
            budget,
            ratio,
            inv_freq,
            eps,
            keys: Mutex::new(HashMap::new()),
            planned: std::sync::atomic::AtomicUsize::new(0),
            pow2: Tensor::from_vec((0..SEL_BITS as u32).map(|b| 1u32 << b).collect::<Vec<_>>(), (1, 1, SEL_BITS), device)?,
        })
    }

    /// Keys a query sees before the selection drops any block.
    pub(crate) fn dense_keys(&self) -> usize {
        self.budget + self.ratio - 1
    }

    /// Whether the layer is in QSA (needs the indexer) given the file's compress ratio.
    pub(crate) fn applies<R: std::io::Seek + std::io::Read>(ct: &Content<'_, R>, layer: usize) -> bool {
        ct.get_metadata()
            .get(&format!("{ARCH}.attention.compress_ratios"))
            .and_then(|v| v.to_vec().ok().and_then(|a| a.get(layer).and_then(|x| int_u64(x).ok())))
            .is_some_and(|r| r > 1)
    }

    fn rms(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        let inv = (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?.recip()?;
        x.broadcast_mul(&inv)?.broadcast_mul(w)
    }

    /// `rope` of pooled keys `x` `(n, head_dim)` at the first positions of blocks `b0 .. b0 + n`, from a device table of
    /// block angles shared by the layers (no host upload per pass).
    fn rope_blocks(&self, x: &Tensor, b0: usize) -> Result<Tensor> {
        let n = x.dim(0)?;
        let (cos, sin) = {
            let mut tabs = BLOCK_ROPE.lock().expect("qsa rope table poisoned");
            let key = (format!("{:?}", x.device().location()), self.ratio, self.inv_freq.iter().map(|f| f.to_bits()).collect::<Vec<_>>());
            let have = tabs.get(&key).map_or(0, |(c, _)| c.dim(0).unwrap_or(0));
            if have < b0 + n {
                let rows = (b0 + n).div_ceil(ROPE_BLOCKS_STEP) * ROPE_BLOCKS_STEP;
                let angles: Vec<f32> = (0..rows).flat_map(|b| self.inv_freq.iter().map(move |f| (b * self.ratio) as f32 * f)).collect();
                let half = self.inv_freq.len();
                let a = Tensor::from_vec(angles, (rows, half), x.device())?;
                tabs.insert(key.clone(), (Tensor::cat(&[&a, &a], 1)?.cos()?, Tensor::cat(&[&a, &a], 1)?.sin()?));
            }
            let (c, s) = &tabs[&key];
            (c.narrow(0, b0, n)?, s.narrow(0, b0, n)?)
        };
        self.rotate(x, &cos, &sin)
    }

    /// Rotate-half RoPE on the first dims of `x` `(rows, .., head_dim)` at positions `p0..p0 + rows`. The host-built
    /// tables are kept for the next layer at the same positions: a pageable upload waits for the stream to drain.
    fn rope(&self, x: &Tensor, p0: usize) -> Result<Tensor> {
        let half = self.inv_freq.len();
        let rows = x.dim(0)?;
        let mut shape = vec![rows];
        shape.extend(std::iter::repeat_n(1, x.rank() - 2));
        shape.push(2 * half);
        let key = RowRopeKey {
            device: format!("{:?}", x.device().location()),
            inv_freq: self.inv_freq.iter().map(|f| f.to_bits()).collect(),
            p0,
            shape: shape.clone(),
        };
        let mut last = ROW_ROPE.lock().expect("qsa row rope poisoned");
        if last.as_ref().is_none_or(|(k, _, _)| *k != key) {
            let (mut cos, mut sin) = (Vec::with_capacity(rows * 2 * half), Vec::with_capacity(rows * 2 * half));
            for p in p0..p0 + rows {
                for _ in 0..2 {
                    for f in &self.inv_freq {
                        let a = p as f32 * f;
                        cos.push(a.cos());
                        sin.push(a.sin());
                    }
                }
            }
            let cos = Tensor::from_vec(cos, shape.clone(), x.device())?;
            let sin = Tensor::from_vec(sin, shape, x.device())?;
            *last = Some((key, cos, sin));
        }
        let (_, cos, sin) = last.as_ref().expect("filled above");
        self.rotate(x, cos, sin)
    }

    /// Rotate-half on the first `cos.dim(-1)` dims of `x`, `cos` / `sin` broadcasting over its rows.
    fn rotate(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let half = self.inv_freq.len();
        let r = x.narrow(D::Minus1, 0, 2 * half)?;
        let rest = x.narrow(D::Minus1, 2 * half, self.head_dim - 2 * half)?;
        let (r1, r2) = (r.narrow(D::Minus1, 0, half)?, r.narrow(D::Minus1, half, half)?);
        let rot = Tensor::cat(&[&r2.neg()?, &r1], D::Minus1)?;
        let r = (r.broadcast_mul(cos)? + rot.broadcast_mul(sin)?)?;
        Tensor::cat(&[&r, &rest], D::Minus1)
    }

    /// Size the key buffers for a prompt reaching `rows` positions when they next grow.
    pub(crate) fn plan_rows(&self, rows: usize) {
        self.planned.store(rows, std::sync::atomic::Ordering::Relaxed);
    }

    /// Device bytes the key buffers still have to grow by to hold `rows` positions.
    pub(crate) fn growth_bytes(&self, rows: usize) -> usize {
        let held = self.keys.lock().expect("qsa keys poisoned").values().map(|c| c.buf.dim(0).unwrap_or(0)).max().unwrap_or(0);
        let extra = key_rows(rows).saturating_sub(held);
        (extra + extra / self.ratio) * self.head_dim * DType::F32.size_in_bytes()
    }

    /// Append the indexer keys of `h` `(1, t, e)` at positions `pos..` to `slot`'s (a longer state, rows of rejected
    /// drafts, is cut back to `pos`) and, past the dense budget, pool the complete blocks not pooled yet; the slot's pooled
    /// keys `(nb, head_dim)` (all `(pos + t) / ratio` complete blocks past the budget), `None` when it has no keys up to `pos`.
    pub(crate) fn append_keys(&self, h: &Tensor, slot: usize, pos: usize) -> Result<Option<Tensor>> {
        let t = h.dim(1)?;
        let raw = self.k_proj.forward(h)?.to_dtype(DType::F32)?.reshape((t, self.head_dim))?;
        let dev = raw.device();
        let need = pos + t;
        let nb = need / self.ratio;
        let grow = |old: &Tensor, rows: usize, keep: usize| -> Result<Tensor> {
            let b = Tensor::zeros((rows, self.head_dim), DType::F32, dev)?;
            if keep > 0 {
                b.slice_set(&old.narrow(0, 0, keep)?, 0, 0)?;
            }
            Ok(b)
        };
        let rows = key_rows(need.max(self.planned.load(std::sync::atomic::Ordering::Relaxed)));
        let mut cache = self.keys.lock().expect("qsa keys poisoned");
        let (buf, pooled, done) = match cache.remove(&slot).filter(|c| c.len >= pos) {
            Some(c) => {
                let done = c.nb.min(pos / self.ratio);
                let buf = if c.buf.dim(0)? >= need { c.buf } else { grow(&c.buf, rows, pos)? };
                let pooled = if c.pooled.dim(0)? >= nb { c.pooled } else { grow(&c.pooled, rows / self.ratio, done)? };
                (buf, pooled, done)
            }
            None if pos == 0 => (grow(&raw, rows, 0)?, grow(&raw, rows / self.ratio, 0)?, 0),
            None => return Ok(None),
        };
        // in place: views handed out earlier are only read within their own pass
        buf.slice_set(&raw, 0, pos)?;
        // pooled only once some query sees past the dense budget: short contexts never score blocks
        let nb = if need > self.dense_keys() { nb } else { done };
        if nb > done {
            let n = nb - done;
            let mean = buf.narrow(0, done * self.ratio, n * self.ratio)?.reshape((n, self.ratio, self.head_dim))?;
            let mean = (pow2_sum(&mean, 1)? / self.ratio as f64)?;
            pooled.slice_set(&self.rope_blocks(&self.rms(&mean, &self.k_norm)?, done)?, 0, done)?;
        }
        let out = pooled.narrow(0, 0, nb)?;
        cache.insert(slot, QsaKeys { len: need, buf, pooled, nb });
        Ok(Some(out))
    }

    /// Host copy of `slot`'s raw indexer keys for positions `0..len`, `None` when it has fewer.
    pub(crate) fn snapshot_keys(&self, slot: usize, len: usize) -> Result<Option<Tensor>> {
        let cache = self.keys.lock().expect("qsa keys poisoned");
        match cache.get(&slot).filter(|c| c.len >= len) {
            Some(c) => Ok(Some(c.buf.narrow(0, 0, len)?.to_device(&Device::Cpu)?)),
            None => Ok(None),
        }
    }

    /// `slot`'s raw keys from a `snapshot_keys` copy cut to `len`; its blocks are pooled again when a query needs them.
    pub(crate) fn restore_keys(&self, slot: usize, keys: &Tensor, len: usize, device: &Device) -> Result<()> {
        let buf = Tensor::zeros((key_rows(len.max(1)), self.head_dim), DType::F32, device)?;
        if len > 0 {
            buf.slice_set(&keys.narrow(0, 0, len)?.to_device(device)?, 0, 0)?;
        }
        let pooled = Tensor::zeros((key_rows(len.max(1)) / self.ratio, self.head_dim), DType::F32, device)?;
        self.keys.lock().expect("qsa keys poisoned").insert(slot, QsaKeys { len, buf, pooled, nb: 0 });
        Ok(())
    }

    /// Append this pass's indexer keys, and when some query sees more than `budget + ratio - 1` keys return the
    /// pass's key selection; `None` means dense causal.
    pub(crate) fn select(&self, h: &Tensor, slot: usize, pos: usize) -> Result<Option<QsaSel>> {
        let (b, t, _) = h.dims3()?;
        if b != 1 {
            candle_core::bail!("{ARCH}: QSA runs one sequence at a time");
        }
        let Some(pooled) = self.append_keys(h, slot, pos)? else {
            tracing::warn!("{ARCH}: QSA has no indexer keys for slot {slot} at position {pos}; attending densely");
            return Ok(None);
        };
        let l = pos + t;
        if l <= self.dense_keys() {
            return Ok(None);
        }
        let dev = h.device();
        let q = self.q_proj.forward(h)?.to_dtype(DType::F32)?.reshape((t, self.n_heads, self.head_dim))?;
        let q = self.rope(&self.rms(&q, &self.q_norm)?, pos)?;
        let nb = pooled.dim(0)?;
        let words = l.div_ceil(SEL_KEYS_PER_WORD);
        let nbp = words * SEL_BITS;
        let top = self.budget / self.ratio;
        let block_ids = Tensor::arange(0f32, nb as f32, dev)?.unsqueeze(0)?;
        let padded_ids = Tensor::arange(0f32, nbp as f32, dev)?.unsqueeze(0)?;
        let neg = Tensor::full(f32::NEG_INFINITY, (1, 1), dev)?;
        let bits = Tensor::zeros((t, words), DType::U32, dev)?;
        // built in row blocks: the scores are (rows * heads, nb) f32, 128 MiB per 256 rows at 128k keys
        for r0 in (0..t).step_by(MASK_ROWS) {
            let r = MASK_ROWS.min(t - r0);
            let qr = q.narrow(0, r0, r)?.reshape((r * self.n_heads, self.head_dim))?;
            let scores = qr.matmul(&pooled.t()?)?.relu()?;
            let scores = (pow2_sum(&scores.reshape((r, self.n_heads, nb))?, 1)? / (self.head_dim as f64).sqrt())?; // (r, nb)
            // blocks a row cannot see (beyond its own complete blocks) score -inf
            let nb_row: Vec<f32> = (r0..r0 + r).map(|i| ((pos + i + 1) / self.ratio) as f32).collect();
            let nb_row = Tensor::from_vec(nb_row, (r, 1), dev)?;
            let valid = block_ids.broadcast_lt(&nb_row)?;
            let scores = valid.where_cond(&scores, &neg.broadcast_as((r, nb))?)?;
            // k-th best score per row (rows with fewer blocks keep all of them)
            let sorted_thr = || -> Result<Tensor> {
                let sorted = top_sorted(&scores, top)?;
                let k_row: Vec<u32> = (r0..r0 + r).map(|i| (((pos + i + 1) / self.ratio).min(top).max(1) - 1) as u32).collect();
                sorted.gather(&Tensor::from_vec(k_row, (r, 1), dev)?, 1)
            };
            #[cfg(feature = "cuda")]
            let thr = match fused::kth_desc(&scores, pos + r0, self.ratio, top)? {
                Some(t) => t,
                None => sorted_thr()?,
            };
            #[cfg(not(feature = "cuda"))]
            let thr = sorted_thr()?;
            let chosen = scores.broadcast_ge(&thr)?.mul(&valid)?; // (r, nb) u8
            let chosen = Tensor::cat(&[&chosen, &Tensor::zeros((r, nbp - nb), DType::U8, dev)?], 1)?;
            // the tail: the row's incomplete block (empty when the row ends a block, causality covers that)
            let tail = padded_ids.broadcast_eq(&nb_row)?;
            let keep = (chosen + tail)?.gt(0u8)?.to_dtype(DType::U32)?.reshape((r, words, SEL_BITS))?;
            bits.slice_set(&keep.broadcast_mul(&self.pow2)?.sum(2)?, 0, r0)?;
        }
        Ok(Some(QsaSel { bits, pos }))
    }

    /// `slot`'s key buffer, grown to hold `rows` positions, for a CUDA graph to append the rows `pos..pos + t` to with
    /// `append_keys_dyn`; `None` when the slot has no keys up to `pos` or the pass would pool blocks or select.
    pub(crate) fn dyn_buffer(&self, slot: usize, pos: usize, t: usize, rows: usize) -> Result<Option<Tensor>> {
        if pos + t > self.dense_keys() {
            return Ok(None);
        }
        let mut cache = self.keys.lock().expect("qsa keys poisoned");
        let Some(c) = cache.get_mut(&slot).filter(|c| c.len >= pos) else {
            return Ok(None);
        };
        if c.buf.dim(0)? < rows {
            let grown = Tensor::zeros((key_rows(rows), self.head_dim), DType::F32, c.buf.device())?;
            if pos > 0 {
                grown.slice_set(&c.buf.narrow(0, 0, pos)?, 0, 0)?;
            }
            c.buf = grown;
        }
        Ok(Some(c.buf.clone()))
    }

    /// `append_keys` of `h` `(1, t, e)` without pooling, at the position `positions` (U32) starts with, into `buf`.
    #[cfg(feature = "cuda")]
    pub(crate) fn append_keys_dyn(&self, h: &Tensor, buf: &Tensor, positions: &Tensor) -> Result<()> {
        let t = h.dim(1)?;
        let raw = self.k_proj.forward(h)?.to_dtype(DType::F32)?.reshape((t, self.head_dim))?.contiguous()?;
        crate::titan_dynput::put_rows(buf, &raw, positions, 0)
    }

    /// `slot`'s keys after `append_keys_dyn` wrote the rows `pos..len`.
    pub(crate) fn commit_dyn(&self, slot: usize, pos: usize, len: usize) {
        if let Some(c) = self.keys.lock().expect("qsa keys poisoned").get_mut(&slot) {
            c.nb = c.nb.min(pos / self.ratio);
            c.len = len;
        }
    }
}

/// Block RoPE angle tables (cos, sin) `(blocks, rope dims)` by device, block size and frequencies, shared by the layers.
type RopeTables = HashMap<(String, usize, Vec<u32>), (Tensor, Tensor)>;
static BLOCK_ROPE: std::sync::LazyLock<Mutex<RopeTables>> = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

#[derive(PartialEq)]
struct RowRopeKey {
    device: String,
    inv_freq: Vec<u32>,
    p0: usize,
    shape: Vec<usize>,
}

/// The last row RoPE tables (cos, sin) built, shared by the layers of a pass.
static ROW_ROPE: Mutex<Option<(RowRopeKey, Tensor, Tensor)>> = Mutex::new(None);

/// Block RoPE tables grow in steps of this many blocks (16k positions at 4 per block).
const ROPE_BLOCKS_STEP: usize = 4096;

/// QSA key buffers grow in steps of this many rows (2 MiB per layer): one copy per 4096 decoded tokens, little slack.
const KEY_ROWS_STEP: usize = 4096;

fn key_rows(need: usize) -> usize {
    need.div_ceil(KEY_ROWS_STEP) * KEY_ROWS_STEP
}

/// Query rows per block of the QSA selection.
const MASK_ROWS: usize = 256;

/// Widest row candle's CUDA sort takes (it sorts a power-of-two padded row in 48 KiB of shared memory).
const SORT_MAX_COLS: usize = 8192;

/// Each row of `(t, n)` scores sorted descending, at least its best `top` (all of it when `n <= SORT_MAX_COLS`).
/// Wider rows sort in segments and keep each segment's best `top`: the row's best `top` are among them.
fn top_sorted(scores: &Tensor, top: usize) -> Result<Tensor> {
    let n = scores.dim(1)?;
    if n <= SORT_MAX_COLS {
        return Ok(scores.contiguous()?.sort_last_dim(false)?.0);
    }
    let mut best = Vec::new();
    for start in (0..n).step_by(SORT_MAX_COLS) {
        let len = SORT_MAX_COLS.min(n - start);
        let seg = scores.narrow(1, start, len)?.contiguous()?.sort_last_dim(false)?.0;
        best.push(seg.narrow(1, 0, top.min(len))?);
    }
    top_sorted(&Tensor::cat(&best, 1)?, top)
}
