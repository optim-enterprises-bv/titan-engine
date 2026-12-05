#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::too_many_arguments)]

//! GGUF `inkling2` / `inkling2_loop` (Thinking Machines Inkling 2 Mini), after llama.cpp
//! `src/models/inkling2.cpp` and `inkling2-loop.cpp` (PR #32694 layout, with #32704's per-expert scales).
//!
//! No RoPE: a learned relative-position bias per head (projected from the query input onto a distance
//! table) and a per-query sink logit. Keys, values and the attention/FFN outputs pass causal short
//! convolutions (4 taps, input-dependent taps for K and V on the full-attention layers). Each layer's
//! inputs are a softmax mix ("attention residuals") over the finished blocks of `attn_res.block_size`
//! layers. The loop variant runs a core of layers `loop.start..loop.end` `loop.count` times; passes after
//! the first restart from the prelude output and mix in messages from the previous pass through low-rank
//! controllers. Every visit of a layer has its own KV cache and convolution state ("slot").
//!
//! Routed experts only (sigmoid routing with a selection bias, top-k, renormalized, scaled), fused
//! gate/up, SiTU activation. This first version keeps every weight on the GPU and runs each routed
//! expert as its own quantized matmul, which covers every GGUF expert format candle can multiply.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use candle_core::quantized::gguf_file::Value;
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Result, Tensor, D};
use mistralrs_quant::{GgufMatMul, QuantMethod, QuantMethodConfig};

use super::quantized_qwen35_moe::{device_free_bytes, kv_from_host, kv_to_host, prefix_slot, QEmbedding};
use crate::device_map::DeviceMapper;
use crate::gguf::Content;
use crate::kv_cache::{
    HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, HybridPrefixEntry, HybridPrefixPoint, KvCache,
    RecurrentLayerConfig, RecurrentStatePool, RecurrentStateSpec, RotatingCache, RotatingCacheSnapshot,
};
use crate::layers::QRmsNorm;
use crate::paged_attention::AttentionImplementation;
use crate::pipeline::{EitherCache, ModelForwardContext, RecurrentBatchKind, RecurrentMetadata};
use crate::speculative::dflash::{CtxAppend, DFlashDraftModel, DFlashLoadTarget};
use crate::utils::model_config as ModelConfig;
use crate::utils::progress::{new_multi_progress, NiceProgressBar};

const PREFILL_CHUNK: usize = 512;
/// Smallest `INKLING_PREFILL_CHUNK` (the fused attention kernel's tile).
const MIN_PREFILL_CHUNK: usize = 16;
/// Default prompt tokens per chunk: 512 runs out of VRAM next to a 128k F8E4M3 KV cache on 16 GB once agent-sized
/// prompts (15-78k tokens) follow each other.
const DEFAULT_PREFILL_CHUNK: usize = 256;

/// Prompt tokens per prefill chunk (`INKLING_PREFILL_CHUNK`, 16..=512, multiple of 16): smaller chunks need less scratch.
fn prefill_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        mistralrs_quant::titan_cfg::var("INKLING_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(DEFAULT_PREFILL_CHUNK, |c| (c / MIN_PREFILL_CHUNK * MIN_PREFILL_CHUNK).clamp(MIN_PREFILL_CHUNK, PREFILL_CHUNK))
    })
}
/// Largest attention score block (bytes) one query block may build.
const SCORES_BYTES: usize = 64 << 20;
const RECURRENT_SLOTS: usize = 2;
/// llama.cpp `expert_weights_norm_eps` for inkling2.
const ROUTER_NORM_MIN: f32 = 1e-20;
/// Unweighted RMS norms (attention residual mixing, loop controllers).
const MIX_EPS: f64 = 1e-6;
const CTRL_Q: usize = 0;
const CTRL_FFN: usize = 3;
/// Query chunks up to this many tokens use the fused attention kernel (every chunk: the reference path is for checks).
const FUSED_ATTN_MAX_T: usize = PREFILL_CHUNK;
/// Expert chunks of at least this many tokens run gate/up per expert through MMQ instead of the indexed GEMV.
const EXPERT_MMQ_MIN_TOKENS: usize = 32;

/// `INKLING_EXPERT_MMQ_MIN_TOKENS`: fewest rows that take the tensor-core expert paths (default 32).
fn expert_mmq_min_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        mistralrs_quant::titan_cfg::var("INKLING_EXPERT_MMQ_MIN_TOKENS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(EXPERT_MMQ_MIN_TOKENS)
    })
}

fn value_u64(v: &Value) -> Option<u64> {
    Some(match v {
        Value::U8(x) => u64::from(*x),
        Value::U16(x) => u64::from(*x),
        Value::U32(x) => u64::from(*x),
        Value::U64(x) => *x,
        Value::I8(x) => u64::try_from(*x).ok()?,
        Value::I16(x) => u64::try_from(*x).ok()?,
        Value::I32(x) => u64::try_from(*x).ok()?,
        Value::I64(x) => u64::try_from(*x).ok()?,
        _ => return None,
    })
}

struct Md<'a> {
    md: &'a HashMap<String, Value>,
    arch: String,
}

impl Md<'_> {
    fn key(&self, k: &str) -> String {
        format!("{}.{k}", self.arch)
    }
    fn u(&self, k: &str) -> Result<usize> {
        let key = self.key(k);
        match self.md.get(&key) {
            Some(Value::Array(a)) => a
                .first()
                .and_then(value_u64)
                .map(|v| v as usize)
                .ok_or_else(|| candle_core::Error::msg(format!("inkling2: `{key}` is empty"))),
            Some(v) => value_u64(v)
                .map(|v| v as usize)
                .ok_or_else(|| candle_core::Error::msg(format!("inkling2: `{key}` is not an integer"))),
            None => candle_core::bail!("inkling2: missing metadata `{key}`"),
        }
    }
    fn u_or(&self, k: &str, d: usize) -> Result<usize> {
        if self.md.contains_key(&self.key(k)) {
            self.u(k)
        } else {
            Ok(d)
        }
    }
    fn f(&self, k: &str) -> Result<f32> {
        let key = self.key(k);
        match self.md.get(&key) {
            Some(Value::F32(x)) => Ok(*x),
            Some(Value::F64(x)) => Ok(*x as f32),
            _ => candle_core::bail!("inkling2: missing float metadata `{key}`"),
        }
    }
    fn f_or(&self, k: &str, d: f32) -> Result<f32> {
        if self.md.contains_key(&self.key(k)) {
            self.f(k)
        } else {
            Ok(d)
        }
    }
    fn bools(&self, k: &str) -> Result<Vec<bool>> {
        let key = self.key(k);
        match self.md.get(&key) {
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    Value::Bool(b) => Ok(*b),
                    other => value_u64(other)
                        .map(|x| x != 0)
                        .ok_or_else(|| candle_core::Error::msg(format!("inkling2: `{key}` is not a bool array"))),
                })
                .collect(),
            _ => candle_core::bail!("inkling2: missing array metadata `{key}`"),
        }
    }
}

#[derive(Clone, Debug)]
struct LoopHp {
    start: usize,
    end: usize,
    passes: usize,
}

#[derive(Clone, Debug)]
struct Hp {
    n_phys: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    top_k: usize,
    n_ff_exp: usize,
    rms_eps: f64,
    qk_clip: f64,
    n_rel: usize,
    rel_extent: usize,
    rel_clip: f64,
    log_floor: f64,
    log_alpha: f64,
    n_swa: usize,
    is_swa: Vec<bool>,
    conv_k: usize,
    res_block: usize,
    situ_beta: f64,
    situ_lb: f64,
    expert_scale: f32,
    softcap: f64,
    vocab_unpadded: usize,
    max_seq_len: usize,
    lp: Option<LoopHp>,
}

impl Hp {
    fn from_metadata(md: &HashMap<String, Value>, arch: &str) -> Result<Self> {
        let m = Md { md, arch: arch.to_string() };
        let n_phys = m.u("block_count")?;
        let is_swa = m.bools("attention.sliding_window_pattern")?;
        if is_swa.len() != n_phys {
            candle_core::bail!("inkling2: sliding_window_pattern has {} entries for {n_phys} layers", is_swa.len());
        }
        let lp = if arch == "inkling2_loop" {
            if matches!(md.get(&m.key("loop.varying")), Some(Value::Bool(true))) {
                candle_core::bail!("inkling2_loop: variable loop counts are not supported");
            }
            Some(LoopHp { start: m.u("loop.start")?, end: m.u("loop.end")?, passes: m.u("loop.count")? })
        } else {
            None
        };
        let head_dim = m.u("attention.key_length")?;
        if m.u("attention.value_length")? != head_dim {
            candle_core::bail!("inkling2: key and value head sizes differ");
        }
        Ok(Self {
            n_phys,
            n_embd: m.u("embedding_length")?,
            n_head: m.u("attention.head_count")?,
            n_head_kv: m.u("attention.head_count_kv")?,
            head_dim,
            top_k: m.u("expert_used_count")?,
            n_ff_exp: m.u("expert_feed_forward_length")?,
            rms_eps: f64::from(m.f("attention.layer_norm_rms_epsilon")?),
            qk_clip: f64::from(m.f("attention.qk_clip")?),
            n_rel: m.u("attention.relative_length")?,
            rel_extent: m.u("attention.relative_extent")?,
            rel_clip: f64::from(m.f("attention.relative_clip")?),
            log_floor: m.u("attention.log_scale_floor")? as f64,
            log_alpha: f64::from(m.f("attention.log_scale_alpha")?),
            n_swa: m.u("attention.sliding_window")?,
            is_swa,
            conv_k: m.u("shortconv.l_cache")?,
            res_block: m.u("attn_res.block_size")?,
            situ_beta: f64::from(m.f("activation.situ_beta")?),
            situ_lb: f64::from(m.f("activation.situ_linear_beta")?),
            expert_scale: m.f_or("expert_weights_scale", 1.0)?,
            softcap: f64::from(m.f_or("final_logit_softcapping", 0.0)?),
            vocab_unpadded: m.u("vocab_size_unpadded")?,
            // the KV caches are sized (and, with TITAN_KV_PREALLOC, allocated) for the context the loader planned
            // (TITAN_MAX_SEQ_LEN), not the GGUF's 1M: preallocating 1M tokens asked for 16 GiB
            max_seq_len: {
                let gguf = m.u("context_length")?;
                mistralrs_quant::titan_cfg::var("TITAN_MAX_SEQ_LEN").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&c| c > 0).map_or(gguf, |c| c.min(gguf))
            },
            lp,
        })
    }

    fn k_gqa(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Convolution state channels per slot: K, V, the attention output and the FFN output.
    fn conv_channels(&self) -> usize {
        2 * self.k_gqa() + 2 * self.n_embd
    }

    fn n_slots(&self) -> usize {
        match &self.lp {
            Some(l) => self.n_phys + (l.passes - 1) * (l.end - l.start),
            None => self.n_phys,
        }
    }

    fn phys(&self, slot: usize) -> usize {
        match &self.lp {
            Some(l) if slot >= self.n_phys => l.start + (slot - self.n_phys) % (l.end - l.start),
            _ => slot,
        }
    }
}

fn linear(q: QTensor) -> Result<Arc<dyn QuantMethod>> {
    Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf { q_weight: Arc::new(q), b: None })?))
}

fn load_linear<R: std::io::Seek + std::io::Read>(
    ct: &mut Content<'_, R>,
    name: &str,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    linear(ct.tensor(name, device)?)
}

fn load_f32<R: std::io::Seek + std::io::Read>(ct: &mut Content<'_, R>, name: &str, device: &Device) -> Result<Tensor> {
    ct.tensor(name, device)?.dequantize(device)?.to_dtype(DType::F32)
}

fn fwd(l: &Arc<dyn QuantMethod>, x: &Tensor) -> Result<Tensor> {
    l.forward(x)?.to_dtype(DType::F32)
}

/// `x / sqrt(mean(x^2) + eps)` over the last dimension, no weight.
fn rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    x.broadcast_div(&(ms + eps)?.sqrt()?)
}

/// llama.cpp `graph::clip`: optional per-channel scale, then each row scaled down to an L2 norm of at
/// most `thr`.
fn clip(x: &Tensor, scale: Option<&Tensor>, thr: f64) -> Result<Tensor> {
    let x = match scale {
        Some(s) => x.broadcast_mul(s)?,
        None => x.clone(),
    };
    let norm = (x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()? + 1e-6)?;
    let factor = norm.recip()?.affine(thr, 0.0)?.clamp(0f32, 1f32)?;
    x.broadcast_mul(&factor)
}

/// Attention over depth: `blocks` and `cur` are `(n, t, E)`; `query` is `(q, E)`. Returns `(n, t, q, E)`,
/// each query's softmax-weighted sum of the RMS-normalized states.
fn mix(blocks: &[Tensor], cur: &Tensor, query: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if cur.device().is_cuda() && blocks.len() < crate::titan_inkling::MIX_MAX && fused_part("MIX") {
        let mut all: Vec<&Tensor> = blocks.iter().collect();
        all.push(cur);
        let y = crate::titan_inkling::mix(&all, query, MIX_EPS as f32)?;
        check("mix", &y, || mix_ref(blocks, cur, query))?;
        return Ok(y);
    }
    mix_ref(blocks, cur, query)
}

fn mix_ref(blocks: &[Tensor], cur: &Tensor, query: &Tensor) -> Result<Tensor> {
    let mut all: Vec<&Tensor> = blocks.iter().collect();
    all.push(cur);
    let states = rms(&Tensor::stack(&all, 2)?, MIX_EPS)?; // (n, t, nb, E)
    let e = states.dim(D::Minus1)?;
    let scores = (states.broadcast_matmul(&query.t()?)? / (e as f64).sqrt())?; // (n, t, nb, q)
    let probs = candle_nn::ops::softmax_last_dim(&scores.transpose(2, 3)?.contiguous()?)?; // (n, t, q, nb)
    probs.matmul(&states)
}

/// `INKLING_FUSED=0` falls back to the candle-op reference path.
fn fused() -> bool {
    mistralrs_quant::titan_cfg::flag("INKLING_FUSED", true)
}

/// `INKLING_CHECK=1`: run the reference beside each fused kernel and log the worst relative difference seen.
fn check(part: &'static str, fused: &Tensor, reference: impl FnOnce() -> Result<Tensor>) -> Result<()> {
    if !mistralrs_quant::titan_cfg::flag("INKLING_CHECK", false) {
        return Ok(());
    }
    static WORST: Mutex<Option<HashMap<&'static str, f32>>> = Mutex::new(None);
    let r = reference()?.to_dtype(DType::F32)?;
    let scale = r.abs()?.max_all()?.to_scalar::<f32>()?.max(1e-30);
    let d = (fused.to_dtype(DType::F32)? - &r)?.abs()?;
    let diff = d.max_all()?.to_scalar::<f32>()? / scale;
    let mean_rel = d.mean_all()?.to_scalar::<f32>()? / r.abs()?.mean_all()?.to_scalar::<f32>()?.max(1e-30);
    let mut g = WORST.lock().expect("check");
    let w = g.get_or_insert_with(HashMap::new).entry(part).or_insert(0.0);
    if diff > *w {
        *w = diff;
        tracing::info!("inkling2 check {part}: new worst relative max diff {diff:.3e} (this call mean rel {mean_rel:.3e})");
    }
    Ok(())
}

fn fused_part(part: &str) -> bool {
    fused() && mistralrs_quant::titan_cfg::flag(&format!("INKLING_FUSED_{part}"), true)
}

/// Row clip with an optional per-token scale after it (`tau` `(n, t, 1, 1)`).
fn clip_tau(x: &Tensor, scale: Option<&Tensor>, thr: f64, tau: Option<&Tensor>) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && fused() {
        if fused_part("ROWS") {
            let y = crate::titan_inkling::rows(x, scale, thr as f32, tau, None)?;
            check("clip", &y, || {
                let y = clip(x, scale, thr)?;
                match tau {
                    Some(t) => y.broadcast_mul(t),
                    None => Ok(y),
                }
            })?;
            return Ok(y);
        }
    }
    let y = clip(x, scale, thr)?;
    match tau {
        Some(t) => y.broadcast_mul(t),
        None => Ok(y),
    }
}

fn rms_rows(x: &Tensor, eps: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && fused_part("ROWS") {
        let y = crate::titan_inkling::rows(x, None, 0.0, None, Some(eps as f32))?;
        check("rms", &y, || rms(x, eps))?;
        return Ok(y);
    }
    rms(x, eps)
}

/// One layer visit's convolution state: the gathered history (`None` when fresh) and the next one, `(n, C, taps - 1)`.
/// `full` collects each convolution's history plus inputs `(n, c, taps - 1 + t)` when a verification records them.
struct ConvCtx {
    input: Option<Tensor>,
    out: Tensor,
    full: Option<Vec<Tensor>>,
}

/// `x @ w.t()` for `x` `(.., K)` and an F32 weight `w` `(N, K)`: flattened to 2-D so the GEMV sees the transposed
/// view (k-split kernel) instead of a broadcast copy in (K, N) layout.
fn mm_t(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let k = *dims.last().expect("rank > 0");
    let y = x.reshape(((), k))?.matmul(&w.t()?)?;
    let mut out = dims[..dims.len() - 1].to_vec();
    out.push(w.dim(0)?);
    y.reshape(out)
}

fn take(x: &Tensor, i: usize) -> Result<Tensor> {
    x.narrow(2, i, 1)?.squeeze(2)?.contiguous()
}

struct Conv {
    /// `(channels, taps)`
    w: Tensor,
}

impl Conv {
    /// [`Conv::forward`] on channels `off..off + C` of the visit's state.
    fn run(&self, cur: &Tensor, cx: &mut ConvCtx, off: usize, dynamic: Option<(&Tensor, usize)>) -> Result<Tensor> {
        let (n, _, c) = cur.dims3()?;
        let taps = self.w.dim(1)?;
        if cx.full.is_some() {
            let hist = match &cx.input {
                Some(s) => s.narrow(1, off, c)?,
                None => Tensor::zeros((n, c, taps - 1), DType::F32, cur.device())?,
            };
            let x = Tensor::cat(&[&hist, &cur.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?], 2)?;
            cx.full.as_mut().expect("checked").push(x);
        }
        #[cfg(feature = "cuda")]
        if cur.device().is_cuda() && taps <= crate::titan_inkling::CONV_MAX_TAPS && fused_part("CONV") {
            let denom = (((if dynamic.is_some() { 2 } else { 1 }) * taps + 1) as f64).sqrt();
            let y = crate::titan_inkling::conv(cur, &self.w, cx.input.as_ref(), &cx.out, off, dynamic, (1.0 / denom) as f32)?;
            check("conv", &y, || {
                let hist = match &cx.input {
                    Some(s) => s.narrow(1, off, c)?.contiguous()?,
                    None => Tensor::zeros((n, c, taps - 1), DType::F32, cur.device())?,
                };
                let (y_ref, next) = self.forward(cur, &hist, dynamic.map(|d| d.0))?;
                check("conv_state", &cx.out.narrow(1, off, c)?, || Ok(next))?;
                Ok(y_ref)
            })?;
            return Ok(y);
        }
        let hist = match &cx.input {
            Some(s) => s.narrow(1, off, c)?.contiguous()?,
            None => Tensor::zeros((n, c, taps - 1), DType::F32, cur.device())?,
        };
        let (y, next) = self.forward(cur, &hist, dynamic.map(|d| d.0))?;
        cx.out = cx.out.slice_assign(&[0..n, off..off + c, 0..taps - 1], &next)?;
        Ok(y)
    }

    /// Causal short convolution with a residual. `cur` `(n, t, C)`, `hist` `(n, C, taps - 1)` (the previous
    /// inputs), `dynamic` `(n, t, heads * taps)` adds input-dependent taps per head. Returns the output and
    /// the next history.
    fn forward(&self, cur: &Tensor, hist: &Tensor, dynamic: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
        let (n, t, c) = cur.dims3()?;
        let taps = self.w.dim(1)?;
        let x = Tensor::cat(&[hist, &cur.transpose(1, 2)?.contiguous()?], 2)?; // (n, C, taps - 1 + t)
        let mut acc: Option<Tensor> = None;
        for k in 0..taps {
            let term = x.narrow(2, k, t)?.broadcast_mul(&self.w.narrow(1, k, 1)?.unsqueeze(0)?)?;
            acc = Some(match acc {
                Some(a) => (a + term)?,
                None => term,
            });
        }
        let mut out = acc.expect("taps > 0").transpose(1, 2)?.contiguous()?; // (n, t, C)
        if let Some(dynamic) = dynamic {
            let heads = dynamic.dim(D::Minus1)? / taps;
            let d = dynamic.reshape((n, t, heads, taps))?;
            for lag in 0..taps {
                let tap = d.narrow(3, lag, 1)?; // (n, t, heads, 1)
                let window = x.narrow(2, taps - 1 - lag, t)?.transpose(1, 2)?.contiguous()?.reshape((n, t, heads, c / heads))?;
                out = (out + window.broadcast_mul(&tap)?.reshape((n, t, c))?)?;
            }
        }
        let denom = (((if dynamic.is_some() { 2 } else { 1 }) * taps + 1) as f64).sqrt();
        let y = ((cur + out)? / denom)?;
        let next = x.narrow(2, t, taps - 1)?.contiguous()?;
        Ok((y, next))
    }
}

struct Attn {
    wq: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    wv: Arc<dyn QuantMethod>,
    wo: Arc<dyn QuantMethod>,
    wgate: Arc<dyn QuantMethod>,
    /// `(n_head, head_dim)`
    q_clip: Tensor,
    sink: Arc<dyn QuantMethod>,
    rel: Arc<dyn QuantMethod>,
    /// `(extent + 1, n_rel)`: the distance table with a zero row for distances past the extent (used transposed).
    rel_bias: Tensor,
    /// `(n_head, n_rel)`
    rel_clip: Tensor,
    k_conv: Conv,
    v_conv: Conv,
    post_conv: Conv,
    /// SWA layers: one input norm; full layers: separate Q, K, V norms and dynamic K/V taps.
    norm: Option<QRmsNorm>,
    qkv_norms: Option<[QRmsNorm; 3]>,
    k_conv_proj: Option<Arc<dyn QuantMethod>>,
    v_conv_proj: Option<Arc<dyn QuantMethod>>,
}

enum ExpertWeights {
    /// whole `(n_expert, rows, cols)` tensors run by candle's indexed MoE (routing ids stay on the device)
    Indexed { gate_up: QMatMul, down: QMatMul },
    /// one matmul per routed expert: any GGUF format, one host sync per layer visit
    PerExpert { gate_up: Vec<Arc<dyn QuantMethod>>, down: Vec<Arc<dyn QuantMethod>> },
}

struct Experts {
    w: ExpertWeights,
    gate_up_scale: Option<Vec<f32>>,
    down_scale: Option<Vec<f32>>,
    /// device copies of the scales for the indexed path, `(n_expert,)`
    gate_up_scale_t: Option<Tensor>,
    down_scale_t: Option<Tensor>,
}

/// GGUF expert formats candle's CUDA indexed MoE covers.
fn indexed_moe_supported(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
            | GgmlDType::IQ2XXS
            | GgmlDType::IQ2XS
            | GgmlDType::IQ2S
            | GgmlDType::IQ3XXS
            | GgmlDType::IQ3S
            | GgmlDType::IQ4XS
            | GgmlDType::IQ4NL
            | GgmlDType::NVFP4
    )
}

struct Moe {
    /// `(n_expert, E)`: used as `x @ router.t()` so the GEMV splits over E (a (E, n) weight gets n/32 blocks)
    router: Tensor,
    select_bias: Option<Tensor>,
    experts: Experts,
}

struct LoopLayer {
    /// `(4, E)`: Q, K, V and FFN message queries
    msg_query: Tensor,
    /// per controller, `(out, in)`: down `(rank, 2E)`, gain `(E, rank)`, forget `(E, rank)`
    ctrl: Vec<(Tensor, Tensor, Tensor)>,
}

struct Layer {
    attn: Attn,
    /// `(q, E)`: 1 query on SWA layers, 3 (Q, K, V) on full layers; absent on layer 0.
    attn_res_query: Option<Tensor>,
    /// `(1, E)`
    ffn_res_query: Tensor,
    ffn_norm: QRmsNorm,
    moe: Moe,
    ffn_post_conv: Conv,
}

pub struct ModelWeights {
    tok_embeddings: QEmbedding,
    tok_norm: QRmsNorm,
    layers: Vec<Layer>,
    loop_layers: Vec<LoopLayer>,
    output_res_query: Tensor,
    output_norm: QRmsNorm,
    output: Arc<dyn QuantMethod>,
    pub(crate) device: Device,
    pub(crate) cache: EitherCache,
    pub(crate) max_seq_len: usize,
    hp: Hp,
    /// Prefix-cache resume points saved during the prompt passes of each recurrent slot.
    prefix_points: Mutex<HashMap<usize, Vec<Arc<HybridPrefixPoint>>>>,
    /// DFlash drafter (`TITAN_DFLASH`).
    spec: Option<Spec>,
    /// Per layer visit, the convolution histories plus inputs of the running verification.
    conv_rec: Mutex<Option<Vec<(usize, Tensor)>>>,
}

/// A sliding-window ring's snapshot with its retained rows on the host.
fn ring_to_host(r: &RotatingCache) -> Result<RotatingCacheSnapshot> {
    let mut snap = r.snapshot()?;
    snap.retained = snap.retained.map(|t| t.to_device(&Device::Cpu)).transpose()?;
    Ok(snap)
}

/// A sliding-window ring on `dev` rebuilt from a host snapshot.
fn ring_from_host(snap: &RotatingCacheSnapshot, dev: &Device) -> Result<RotatingCache> {
    let mut snap = snap.clone();
    snap.retained = snap.retained.map(|t| t.to_device(dev)).transpose()?;
    RotatingCache::restore_from_snapshot(&snap, None, snap.current_seq_len)
}

fn split_rows(q: &QTensor, rows: usize, cols: usize, device: &Device) -> Result<Vec<QTensor>> {
    let (experts, r, c) = q.shape().dims3()?;
    if r != rows || c != cols {
        candle_core::bail!("inkling2: expert tensor {:?}, want (_, {rows}, {cols})", q.shape());
    }
    let dtype = q.dtype();
    let row_bytes = cols / dtype.block_size() * dtype.type_size();
    let stride = rows * row_bytes;
    let data = q.data()?;
    if data.len() < experts * stride {
        candle_core::bail!("inkling2: expert tensor has {} bytes, want {}", data.len(), experts * stride);
    }
    (0..experts)
        .map(|e| {
            let bytes = &data[e * stride..(e + 1) * stride];
            QTensor::new(QStorage::from_data(Cow::Borrowed(bytes), device, dtype)?, (rows, cols))
        })
        .collect()
}

fn load_scale<R: std::io::Seek + std::io::Read>(ct: &mut Content<'_, R>, name: &str) -> Result<Option<Vec<f32>>> {
    if !ct.has_tensor(name) {
        return Ok(None);
    }
    Ok(Some(load_f32(ct, name, &Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?))
}

impl Experts {
    fn load<R: std::io::Seek + std::io::Read>(
        ct: &mut Content<'_, R>,
        prefix: &str,
        hp: &Hp,
        device: &Device,
    ) -> Result<Self> {
        let gu_name = format!("{prefix}.ffn_gate_up_exps.weight");
        let down_name = format!("{prefix}.ffn_down_exps.weight");
        let indexed = device.is_cuda()
            && !mistralrs_quant::titan_cfg::flag("INKLING_PER_EXPERT", false)
            && [&gu_name, &down_name].iter().all(|n| ct.tensor_info(n).is_ok_and(|i| indexed_moe_supported(i.ggml_dtype)));
        let w = if indexed {
            // zeroed row padding: the grouped prefill MMQ's last tile reads past the last expert into it
            let mut padded = |name: &str| -> Result<QMatMul> {
                let mut t = ct.tensor(name, device)?;
                #[cfg(feature = "cuda")]
                t.zero_cuda_padding()?;
                QMatMul::from_qtensor(t)
            };
            let gate_up = padded(&gu_name)?;
            let down = padded(&down_name)?;
            ExpertWeights::Indexed { gate_up, down }
        } else {
            let gu = ct.tensor(&gu_name, &Device::Cpu)?;
            let down = ct.tensor(&down_name, &Device::Cpu)?;
            ExpertWeights::PerExpert {
                gate_up: split_rows(&gu, 2 * hp.n_ff_exp, hp.n_embd, device)?.into_iter().map(linear).collect::<Result<Vec<_>>>()?,
                down: split_rows(&down, hp.n_embd, hp.n_ff_exp, device)?.into_iter().map(linear).collect::<Result<Vec<_>>>()?,
            }
        };
        let gate_up_scale = load_scale(ct, &format!("{prefix}.ffn_gate_up_exps.scale"))?;
        let down_scale = load_scale(ct, &format!("{prefix}.ffn_down_exps.scale"))?;
        let dev_scale = |s: &Option<Vec<f32>>| s.as_ref().map(|v| Tensor::from_slice(v, v.len(), device)).transpose();
        Ok(Self {
            w,
            gate_up_scale_t: dev_scale(&gate_up_scale)?,
            down_scale_t: dev_scale(&down_scale)?,
            gate_up_scale,
            down_scale,
        })
    }
}

impl Moe {
    /// `x` `(n, t, E)` F32.
    fn forward(&self, x: &Tensor, hp: &Hp) -> Result<Tensor> {
        let (n, t, e) = x.dims3()?;
        let flat = x.reshape((n * t, e))?.contiguous()?;
        let tokens = n * t;
        let topk = crate::ops::moe_router_topk(
            &flat.matmul(&self.router.t()?)?,
            crate::ops::MoeRouterTopKConfig {
                top_k: hp.top_k,
                score_function: crate::ops::MoeRouterScoreFunction::Sigmoid,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: true,
                norm_min: ROUTER_NORM_MIN,
                output_scale: hp.expert_scale,
                logit_clip: None,
            },
            self.select_bias.as_ref(),
            None,
        )?;
        if tokens > 1 && tokens <= PROF_VERIFY_MAX_ROWS && mistralrs_quant::titan_cfg::flag("INKLING_PROFILE", false) {
            let ids = topk.indices.flatten_all()?.to_vec1::<u32>()?;
            let unique = ids.iter().collect::<std::collections::HashSet<_>>().len();
            static SHARE: Mutex<(u64, u64, u64)> = Mutex::new((0, 0, 0));
            let mut sh = SHARE.lock().expect("share");
            sh.0 += 1;
            sh.1 += ids.len() as u64;
            sh.2 += unique as u64;
            if sh.0 % 2048 == 0 {
                tracing::info!("inkling2 profile verify experts: {} rows avg, {:.1} pairs, {:.1} unique experts per visit", tokens, sh.1 as f64 / sh.0 as f64, sh.2 as f64 / sh.0 as f64);
            }
        }
        let ExpertWeights::PerExpert { gate_up, down } = &self.experts.w else {
            return self.forward_indexed(&flat, &topk, hp)?.reshape((n, t, e));
        };
        let ids = topk.indices.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
        let weights = topk.values.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
        let mut per_expert: HashMap<usize, (Vec<u32>, Vec<f32>)> = HashMap::new();
        for (tok, (row, wrow)) in ids.iter().zip(&weights).enumerate() {
            for (&id, &w) in row.iter().zip(wrow) {
                let entry = per_expert.entry(id as usize).or_default();
                entry.0.push(tok as u32);
                entry.1.push(w);
            }
        }
        let ff = hp.n_ff_exp;
        let mut out = Tensor::zeros((tokens, e), DType::F32, x.device())?;
        let mut keys: Vec<usize> = per_expert.keys().copied().collect();
        keys.sort_unstable();
        for id in keys {
            let (toks, ws) = &per_expert[&id];
            let idx = Tensor::from_slice(toks, toks.len(), x.device())?;
            let xe = flat.index_select(&idx, 0)?;
            let mut gu = fwd(&gate_up[id], &xe)?;
            if let Some(s) = &self.experts.gate_up_scale {
                gu = (gu * f64::from(s[id]))?;
            }
            let gate = gu.narrow(1, 0, ff)?;
            let up = gu.narrow(1, ff, ff)?;
            let act = situ(&gate, &up, hp.situ_beta, hp.situ_lb)?;
            let mut y = fwd(&down[id], &act.contiguous()?)?;
            let mut scale = Tensor::from_slice(ws, (ws.len(), 1), x.device())?;
            if let Some(s) = &self.experts.down_scale {
                scale = (scale * f64::from(s[id]))?;
            }
            y = y.broadcast_mul(&scale)?;
            out = out.index_add(&idx, &y, 0)?;
        }
        out.reshape((n, t, e))
    }
}

impl Moe {
    /// All routed experts of all tokens in two indexed launches; `flat` `(T, E)`, returns `(T, E)`.
    fn forward_indexed(&self, flat: &Tensor, topk: &crate::ops::TopKOutput, hp: &Hp) -> Result<Tensor> {
        let ExpertWeights::Indexed { gate_up, down } = &self.experts.w else {
            candle_core::bail!("inkling2: indexed experts expected");
        };
        let (tokens, e) = flat.dims2()?;
        let k = hp.top_k;
        let ff = hp.n_ff_exp;
        let ids = topk.indices.contiguous()?;
        if let Some(y) = self.experts_grouped(flat, &ids, &topk.values, gate_up, down, hp)? {
            return Ok(y);
        }
        if let Some(y) = self.experts_mmq(flat, &ids, &topk.values, gate_up, down, hp)? {
            return Ok(y);
        }
        let per_slot = |scale: &Option<Tensor>| -> Result<Option<Tensor>> {
            scale.as_ref().map(|s| s.index_select(&ids.flatten_all()?, 0)?.reshape((tokens, k, 1))).transpose()
        };
        let act = match self.gate_up_mmq(flat, &ids, gate_up, hp)? {
            Some(act) => act,
            None => {
                let gu = gate_up.indexed_moe_forward(&flat.reshape((tokens, 1, e))?, &ids)?.to_dtype(DType::F32)?; // (T, k, 2F)
                let reference = || -> Result<Tensor> {
                    let gu = match per_slot(&self.experts.gate_up_scale_t)? {
                        Some(s) => gu.broadcast_mul(&s)?,
                        None => gu.clone(),
                    };
                    situ(&gu.narrow(2, 0, ff)?, &gu.narrow(2, ff, ff)?, hp.situ_beta, hp.situ_lb)?.contiguous()
                };
                #[cfg(feature = "cuda")]
                if gu.device().is_cuda() && fused_part("SITU") {
                    let a = crate::titan_inkling::situ(&gu, &ids, self.experts.gate_up_scale_t.as_ref(), hp.situ_beta as f32, hp.situ_lb as f32)?;
                    check("situ", &a, reference)?;
                    a
                } else {
                    reference()?
                }
                #[cfg(not(feature = "cuda"))]
                reference()?
            }
        };
        let y = down.indexed_moe_forward(&act, &ids)?.to_dtype(DType::F32)?; // (T, k, E)
        #[cfg(feature = "cuda")]
        if y.device().is_cuda() && fused_part("WSUM") {
            let out = crate::titan_inkling::wsum(&y, &topk.values, &ids, self.experts.down_scale_t.as_ref())?;
            check("wsum", &out, || {
                let mut w = topk.values.to_dtype(DType::F32)?.reshape((tokens, k, 1))?;
                if let Some(s) = per_slot(&self.experts.down_scale_t)? {
                    w = w.mul(&s)?;
                }
                y.broadcast_mul(&w)?.sum(1)
            })?;
            return Ok(out);
        }
        let mut y = y;
        let mut w = topk.values.to_dtype(DType::F32)?.reshape((tokens, k, 1))?;
        if let Some(s) = per_slot(&self.experts.down_scale_t)? {
            w = w.mul(&s)?;
        }
        y = y.broadcast_mul(&w)?;
        y.sum(1)
    }
}

impl Moe {
    /// Prefill: all routed rows of all experts in two grouped MMQs (gate/up over the tokens, down over the activated
    /// slots) with the fused SiTU and weighted sum between; `None` for short chunks or uncovered formats.
    fn experts_grouped(&self, flat: &Tensor, ids: &Tensor, values: &Tensor, gate_up: &QMatMul, down: &QMatMul, hp: &Hp) -> Result<Option<Tensor>> {
        #[cfg(feature = "cuda")]
        {
            let (tokens, e) = flat.dims2()?;
            let (QMatMul::QTensor(wgu), QMatMul::QTensor(wd)) = (gate_up, down) else { return Ok(None) };
            if tokens < expert_mmq_min_tokens()
                || !flat.device().is_cuda()
                || !fused_part("EXPERT_GROUPED")
                || !fused_part("SITU")
                || !fused_part("WSUM")
            {
                return Ok(None);
            }
            let (k, ff) = (hp.top_k, hp.n_ff_exp);
            let host = ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
            let x = flat.to_dtype(DType::F32)?.contiguous()?;
            let Some(gu) = mistralrs_quant::mmq_grouped_stack(wgu, &x, &host, false, Some(&moe_scratch(0, tokens * k, 2 * ff, flat.device())?))? else {
                return Ok(None);
            };
            let act = crate::titan_inkling::situ(&gu.reshape((tokens, k, 2 * ff))?, ids, self.experts.gate_up_scale_t.as_ref(), hp.situ_beta as f32, hp.situ_lb as f32)?;
            let act = act.to_dtype(DType::F32)?.reshape((tokens * k, ff))?.contiguous()?;
            let Some(y) = mistralrs_quant::mmq_grouped_stack(wd, &act, &host, true, Some(&moe_scratch(1, tokens * k, e, flat.device())?))? else {
                return Ok(None);
            };
            let out = crate::titan_inkling::wsum(&y.reshape((tokens, k, e))?, values, ids, self.experts.down_scale_t.as_ref())?;
            check("experts_grouped", &out, || {
                let per_slot = |s: &Tensor| -> Result<Tensor> { s.index_select(&ids.flatten_all()?, 0)?.reshape((tokens, k, 1)) };
                let mut gu = gate_up.indexed_moe_forward(&flat.reshape((tokens, 1, e))?, ids)?.to_dtype(DType::F32)?;
                if let Some(s) = &self.experts.gate_up_scale_t {
                    gu = gu.broadcast_mul(&per_slot(s)?)?;
                }
                let act = situ(&gu.narrow(2, 0, ff)?, &gu.narrow(2, ff, ff)?, hp.situ_beta, hp.situ_lb)?.contiguous()?;
                let y = down.indexed_moe_forward(&act, ids)?.to_dtype(DType::F32)?;
                let mut w = values.to_dtype(DType::F32)?.reshape((tokens, k, 1))?;
                if let Some(s) = &self.experts.down_scale_t {
                    w = w.mul(&per_slot(s)?)?;
                }
                y.broadcast_mul(&w)?.sum(1)
            })?;
            return Ok(Some(out));
        }
        #[allow(unreachable_code)]
        Ok(None)
    }

    /// Prefill: every used expert's gate/up and down as two MMQs over its tokens, weighted outputs added straight into
    /// `(T, E)`; `None` for short chunks or formats without an MMQ port (the indexed GEMV path then runs).
    fn experts_mmq(&self, flat: &Tensor, ids: &Tensor, values: &Tensor, gate_up: &QMatMul, down: &QMatMul, hp: &Hp) -> Result<Option<Tensor>> {
        #[cfg(feature = "cuda")]
        {
            let (tokens, e) = flat.dims2()?;
            let (QMatMul::QTensor(wgu), QMatMul::QTensor(wd)) = (gate_up, down) else { return Ok(None) };
            if tokens < expert_mmq_min_tokens()
                || !flat.device().is_cuda()
                || !fused_part("EXPERT_MMQ")
                || !mistralrs_quant::supports_llama_mmq(wgu.dtype())
                || !mistralrs_quant::supports_llama_mmq(wd.dtype())
            {
                return Ok(None);
            }
            let ff = hp.n_ff_exp;
            let host_ids = ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
            let host_w = values.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
            let mut per_expert: HashMap<usize, (Vec<u32>, Vec<f32>)> = HashMap::new();
            for (tok, (row, wrow)) in host_ids.iter().zip(&host_w).enumerate() {
                for (&id, &w) in row.iter().zip(wrow) {
                    let entry = per_expert.entry(id as usize).or_default();
                    entry.0.push(tok as u32);
                    entry.1.push(w);
                }
            }
            let mut out = Tensor::zeros((tokens, e), DType::F32, flat.device())?;
            let mut experts: Vec<usize> = per_expert.keys().copied().collect();
            experts.sort_unstable();
            for id in experts {
                let (toks, ws) = &per_expert[&id];
                let idx = Tensor::from_slice(toks, toks.len(), flat.device())?;
                let xe = flat.index_select(&idx, 0)?.contiguous()?;
                let mut gu = expert_mm(gate_up, wgu, id, &xe)?;
                if let Some(s) = &self.experts.gate_up_scale {
                    gu = (gu * f64::from(s[id]))?;
                }
                let act = situ(&gu.narrow(1, 0, ff)?, &gu.narrow(1, ff, ff)?, hp.situ_beta, hp.situ_lb)?.contiguous()?;
                let y = expert_mm(down, wd, id, &act)?;
                let ds = self.experts.down_scale.as_ref().map_or(1.0, |s| s[id]);
                let w: Vec<f32> = ws.iter().map(|w| w * ds).collect();
                let y = y.broadcast_mul(&Tensor::from_vec(w, (toks.len(), 1), flat.device())?)?;
                out = out.index_add(&idx, &y, 0)?;
            }
            check("experts_mmq", &out, || {
                let mut gu = gate_up.indexed_moe_forward(&flat.reshape((tokens, 1, e))?, ids)?.to_dtype(DType::F32)?;
                let k = hp.top_k;
                let per_slot = |s: &Tensor| -> Result<Tensor> { s.index_select(&ids.flatten_all()?, 0)?.reshape((tokens, k, 1)) };
                if let Some(s) = &self.experts.gate_up_scale_t {
                    gu = gu.broadcast_mul(&per_slot(s)?)?;
                }
                let act = situ(&gu.narrow(2, 0, ff)?, &gu.narrow(2, ff, ff)?, hp.situ_beta, hp.situ_lb)?.contiguous()?;
                let y = down.indexed_moe_forward(&act, ids)?.to_dtype(DType::F32)?;
                let mut w = values.to_dtype(DType::F32)?.reshape((tokens, k, 1))?;
                if let Some(s) = &self.experts.down_scale_t {
                    w = w.mul(&per_slot(s)?)?;
                }
                y.broadcast_mul(&w)?.sum(1)
            })?;
            return Ok(Some(out));
        }
        #[allow(unreachable_code)]
        Ok(None)
    }

    /// Prefill: activated gate/up `(T, k, F)` with one MMQ per used expert over its tokens; `None` for short chunks
    /// or formats/shapes without an MMQ port (the indexed GEMV path then runs).
    fn gate_up_mmq(&self, flat: &Tensor, ids: &Tensor, gate_up: &QMatMul, hp: &Hp) -> Result<Option<Tensor>> {
        #[cfg(feature = "cuda")]
        {
            let (tokens, _) = flat.dims2()?;
            let QMatMul::QTensor(w) = gate_up else { return Ok(None) };
            if tokens < expert_mmq_min_tokens() || !flat.device().is_cuda() || !fused_part("EXPERT_MMQ") {
                return Ok(None);
            }
            let k = hp.top_k;
            let ff = hp.n_ff_exp;
            let host = ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
            let mut per_expert: HashMap<usize, (Vec<u32>, Vec<u32>)> = HashMap::new();
            for (tok, row) in host.iter().enumerate() {
                for (slot, &id) in row.iter().enumerate() {
                    let entry = per_expert.entry(id as usize).or_default();
                    entry.0.push(tok as u32);
                    entry.1.push((tok * k + slot) as u32);
                }
            }
            let mut act = Tensor::zeros((tokens * k, ff), DType::F32, flat.device())?;
            let mut experts: Vec<usize> = per_expert.keys().copied().collect();
            experts.sort_unstable();
            for id in experts {
                let (toks, pairs) = &per_expert[&id];
                let xe = flat.index_select(&Tensor::from_slice(toks, toks.len(), flat.device())?, 0)?.contiguous()?;
                let mut gu = expert_mm(gate_up, w, id, &xe)?;
                if let Some(s) = &self.experts.gate_up_scale {
                    gu = (gu * f64::from(s[id]))?;
                }
                let a = situ(&gu.narrow(1, 0, ff)?, &gu.narrow(1, ff, ff)?, hp.situ_beta, hp.situ_lb)?;
                act = act.index_add(&Tensor::from_slice(pairs, pairs.len(), flat.device())?, &a.contiguous()?, 0)?;
            }
            let act = act.reshape((tokens, k, ff))?;
            check(if matches!(w.dtype(), GgmlDType::NVFP4) { "expert_mmq_nvfp4" } else { "expert_mmq_iq" }, &act, || {
                let e = flat.dim(1)?;
                let mut gu = gate_up.indexed_moe_forward(&flat.reshape((tokens, 1, e))?, ids)?.to_dtype(DType::F32)?;
                if let Some(s) = &self.experts.gate_up_scale_t {
                    gu = gu.broadcast_mul(&s.index_select(&ids.flatten_all()?, 0)?.reshape((tokens, k, 1))?)?;
                }
                situ(&gu.narrow(2, 0, ff)?, &gu.narrow(2, ff, ff)?, hp.situ_beta, hp.situ_lb)
            })?;
            return Ok(Some(act));
        }
        #[allow(unreachable_code)]
        Ok(None)
    }
}

/// Expert `id` of a stack times `x` `(n, k)`: the MMQ port, or the indexed GEMV where the port does not cover it.
#[cfg(feature = "cuda")]
fn expert_mm(m: &QMatMul, w: &candle_core::quantized::QTensor, id: usize, x: &Tensor) -> Result<Tensor> {
    if let Some(y) = mistralrs_quant::mmq_plain_expert(w, id, x)? {
        return Ok(y);
    }
    let (n, k) = x.dims2()?;
    let ids = Tensor::from_vec(vec![id as u32; n], (n, 1), x.device())?;
    m.indexed_moe_forward(&x.reshape((n, 1, k))?, &ids)?.to_dtype(DType::F32)?.reshape((n, ()))
}

/// Persistent f32 scratch `slot` of at least `rows x cols` on `dev` for the grouped expert MMQ outputs: one buffer
/// reused by every layer visit (one stream) instead of a fresh ~19 MiB pool allocation per visit, which fragmented the
/// pool by ~350 MiB at 128k context.
fn moe_scratch(slot: usize, rows: usize, cols: usize, dev: &Device) -> Result<Tensor> {
    static S: Mutex<[Option<Tensor>; 2]> = Mutex::new([None, None]);
    let mut s = S.lock().expect("moe scratch poisoned");
    let need = rows * cols;
    if let Some(t) = &s[slot] {
        if t.elem_count() >= need && t.device().same_device(dev) {
            return t.narrow(0, 0, need);
        }
    }
    // long-lived: from titan's own pool, so it does not pin a block among a prompt's temporaries
    #[cfg(feature = "cuda")]
    let t = match dev {
        Device::Cuda(d) => Tensor::from((
            candle_core::Storage::Cuda(candle_core::cuda::CudaStorage::wrap_cuda_slice(
                mistralrs_quant::titan_static_pool::alloc_zeros::<f32>(d, need)?,
                d.clone(),
            )),
            candle_core::Shape::from(need),
        )),
        _ => Tensor::zeros(need, DType::F32, dev)?,
    };
    #[cfg(not(feature = "cuda"))]
    let t = Tensor::zeros(need, DType::F32, dev)?;
    s[slot] = Some(t.clone());
    Ok(t)
}

/// `situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)` (no linear clamp when lb == 0).
fn situ(gate: &Tensor, up: &Tensor, beta: f64, lb: f64) -> Result<Tensor> {
    let act = ((gate / beta)?.tanh()? * beta)?.mul(&candle_nn::ops::sigmoid(gate)?)?;
    let up = if lb > 0.0 { ((up / lb)?.tanh()? * lb)? } else { up.clone() };
    act.mul(&up)
}

impl Attn {
    fn load<R: std::io::Seek + std::io::Read>(
        ct: &mut Content<'_, R>,
        prefix: &str,
        hp: &Hp,
        swa: bool,
        device: &Device,
    ) -> Result<Self> {
        let p = |s: &str| format!("{prefix}.{s}");
        let conv = |ct: &mut Content<'_, R>, s: &str| -> Result<Conv> {
            // GGUF {taps, channels} -> (channels, taps)
            Ok(Conv { w: load_f32(ct, &p(s), device)? })
        };
        let rel_bias = load_f32(ct, &p("attn_rel_bias.weight"), device)?; // (extent, n_rel)
        let rel_bias = Tensor::cat(&[&rel_bias, &Tensor::zeros((1, hp.n_rel), DType::F32, device)?], 0)?.contiguous()?;
        let (norm, qkv_norms, k_conv_proj, v_conv_proj) = if swa {
            (Some(QRmsNorm::new(ct.tensor(&p("attn_norm.weight"), device)?, hp.rms_eps as f32)?), None, None, None)
        } else {
            let n = |ct: &mut Content<'_, R>, s: &str| QRmsNorm::new(ct.tensor(&p(s), device)?, hp.rms_eps as f32);
            (
                None,
                Some([n(ct, "attn_q_inp_norm.weight")?, n(ct, "attn_k_inp_norm.weight")?, n(ct, "attn_v_inp_norm.weight")?]),
                Some(load_linear(ct, &p("attn_k_conv_proj.weight"), device)?),
                Some(load_linear(ct, &p("attn_v_conv_proj.weight"), device)?),
            )
        };
        Ok(Self {
            wq: load_linear(ct, &p("attn_q.weight"), device)?,
            wk: load_linear(ct, &p("attn_k.weight"), device)?,
            wv: load_linear(ct, &p("attn_v.weight"), device)?,
            wo: load_linear(ct, &p("attn_output.weight"), device)?,
            wgate: load_linear(ct, &p("attn_gate.weight"), device)?,
            q_clip: load_f32(ct, &p("attn_q_clip.weight"), device)?,
            sink: load_linear(ct, &p("attn_sink_proj.weight"), device)?,
            rel: load_linear(ct, &p("attn_rel.weight"), device)?,
            rel_bias,
            rel_clip: load_f32(ct, &p("attn_rel_clip.weight"), device)?,
            k_conv: conv(ct, "attn_k_conv.weight")?,
            v_conv: conv(ct, "attn_v_conv.weight")?,
            post_conv: conv(ct, "attn_post_conv.weight")?,
            norm,
            qkv_norms,
            k_conv_proj,
            v_conv_proj,
        })
    }
}

/// Per forward: the absolute positions of the batch rows and the log-scale factors of the full layers.
struct Positions {
    /// first position of each sequence in this forward
    starts: Vec<usize>,
    t: usize,
    /// `(n, t, 1, 1)`
    tau: Tensor,
    /// distance-table index and mask per (sequence, sliding, keys, first query, queries): every visit of
    /// the same kind shares them, so each is uploaded once per forward
    bias_idx: Mutex<HashMap<(usize, bool, usize, usize, usize), (Tensor, Tensor)>>,
}

impl ModelConfig::FromGGUF for ModelWeights {
    fn from_gguf<R: std::io::Seek + std::io::Read>(
        mut ct: Content<'_, R>,
        device: &Device,
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        _attention_mechanism: AttentionImplementation,
        _dtype: DType,
    ) -> Result<Self> {
        let arch = match ct.get_metadata().get("general.architecture") {
            Some(Value::String(s)) => s.clone(),
            _ => candle_core::bail!("inkling2: missing general.architecture"),
        };
        let hp = Hp::from_metadata(ct.get_metadata(), &arch)?;
        // every layer and slot on the main device in this version
        if (0..hp.n_phys).any(|i| mapper.device_for(i, false).is_some_and(|d| !d.same_device(device))) {
            candle_core::bail!("inkling2: every layer must be on the main device (no CPU offload in this version)");
        }
        let tok_embeddings = QEmbedding::new(ct.tensor("token_embd.weight", &Device::Cpu)?)?;
        let tok_norm = QRmsNorm::new(ct.tensor("token_embd_norm.weight", device)?, hp.rms_eps as f32)?;
        let output_norm = QRmsNorm::new(ct.tensor("output_norm.weight", device)?, hp.rms_eps as f32)?;
        let output = load_linear(&mut ct, "output.weight", device)?;
        let output_res_query = load_f32(&mut ct, "output_res_query.weight", device)?.reshape((1, hp.n_embd))?;

        let mut layers = Vec::with_capacity(hp.n_phys);
        for i in NiceProgressBar::<_, 'b'>(0..hp.n_phys, "Loading repeating layers", &new_multi_progress()) {
            let prefix = format!("blk.{i}");
            let swa = hp.is_swa[i];
            let attn = Attn::load(&mut ct, &prefix, &hp, swa, device)?;
            let attn_res_query = if i > 0 {
                let q = load_f32(&mut ct, &format!("{prefix}.attn_res_query.weight"), device)?;
                Some(q.reshape(((), hp.n_embd))?)
            } else {
                None
            };
            let router = load_f32(&mut ct, &format!("{prefix}.ffn_gate_inp.weight"), device)?; // (n_expert, E)
            let bias_name = format!("{prefix}.exp_probs_b.bias");
            let select_bias = if ct.has_tensor(&bias_name) { Some(load_f32(&mut ct, &bias_name, device)?) } else { None };
            layers.push(Layer {
                attn,
                attn_res_query,
                ffn_res_query: load_f32(&mut ct, &format!("{prefix}.ffn_res_query.weight"), device)?.reshape((1, hp.n_embd))?,
                ffn_norm: QRmsNorm::new(ct.tensor(&format!("{prefix}.ffn_norm.weight"), device)?, hp.rms_eps as f32)?,
                moe: Moe {
                    router,
                    select_bias,
                    experts: Experts::load(&mut ct, &prefix, &hp, device)?,
                },
                ffn_post_conv: Conv { w: load_f32(&mut ct, &format!("{prefix}.ffn_post_conv.weight"), device)? },
            });
        }

        let mut loop_layers = Vec::new();
        if let Some(lp) = &hp.lp {
            for i in lp.start..lp.end {
                let p = |s: &str| format!("blk.{i}.{s}");
                let mut ctrl = Vec::with_capacity(4);
                for c in ["q", "k", "v", "ffn"] {
                    let down = load_f32(&mut ct, &p(&format!("loop_{c}_ctrl_down.weight")), device)?; // (rank, 2E)
                    let gain = load_f32(&mut ct, &p(&format!("loop_{c}_ctrl_gain.weight")), device)?; // (E, rank)
                    let forget = load_f32(&mut ct, &p(&format!("loop_{c}_ctrl_forget.weight")), device)?;
                    ctrl.push((down, gain, forget));
                }
                loop_layers.push(LoopLayer {
                    msg_query: load_f32(&mut ct, &p("loop_msg_query.weight"), device)?.reshape((4, hp.n_embd))?,
                    ctrl,
                });
            }
        }

        let n_slots = hp.n_slots();
        let mut layer_types = vec![HybridLayerType::Attention; n_slots];
        layer_types.extend(std::iter::repeat_n(HybridLayerType::Recurrent, n_slots));
        let mut cache = HybridCache::with_slots(
            HybridCacheConfig {
                layer_types,
                max_seq_len: hp.max_seq_len,
                recurrent: RecurrentLayerConfig {
                    conv_dim: hp.conv_channels(),
                    conv_width: hp.conv_k - 1,
                    state: RecurrentStateSpec::Opaque { dims: vec![1] },
                    recurrent_dtype: Some(DType::F32),
                },
            },
            DType::F32,
            &vec![device.clone(); 2 * n_slots],
            RECURRENT_SLOTS,
        )?;
        let n_swa_slots = (0..n_slots).filter(|&s| hp.is_swa[hp.phys(s)]).count();
        for slot in 0..n_slots {
            if hp.is_swa[hp.phys(slot)] {
                if let Some(c) = cache.get_mut(slot) {
                    *c = HybridLayerCache::Attention(KvCache::new_rotating(2, hp.n_swa, hp.n_swa + crate::kv_cache::NormalCache::CACHE_GROW_SIZE));
                }
            }
        }
        tracing::info!(
            "inkling2: {} physical layers, {n_slots} layer visits ({n_swa_slots} sliding-window of {}, {} full)",
            hp.n_phys,
            hp.n_swa,
            n_slots - n_swa_slots
        );

        Ok(Self {
            tok_embeddings,
            tok_norm,
            layers,
            loop_layers,
            output_res_query,
            output_norm,
            output,
            device: device.clone(),
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            max_seq_len: hp.max_seq_len,
            spec: Spec::load(&hp, device)?,
            hp,
            prefix_points: Mutex::new(HashMap::new()),
            conv_rec: Mutex::new(None),
        })
    }
}

impl ModelWeights {
    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let prefill = matches!(ctx.recurrent_batch_kind(), Some(RecurrentBatchKind::Prefill));
        if prefill {
            // pool memory freed by earlier requests back to the device: a prompt step at 128k context has ~800 MiB to
            // work in, and part of its scratch does not come from the stream pool that holds it
            crate::titan_swap::trim_pool(&self.device);
        }
        if prefill {
            if let Some(spec) = &self.spec {
                let rows = input_ids.dim(1)?;
                spec.park_for_prompt(ctx.seqlen_offsets().first().copied().unwrap_or(0) + rows, rows, &self.device)?;
            }
        }
        if prefill && input_ids.dim(1)? > prefill_chunk() {
            return self.forward_chunked(input_ids, ctx);
        }
        let fresh = prefill && ctx.seqlen_offsets().first().copied().unwrap_or(0) == 0;
        if fresh {
            if let Some(slot) = prefix_slot(ctx) {
                self.prefix_points.lock().expect("prefix points poisoned").remove(&slot);
            }
        }
        let starts = ctx.seqlen_offsets().to_vec();
        let slot = state_slot(ctx);
        let (b, t) = input_ids.dims2()?;
        // a decode step carrying staged draft tokens: every row's logits, and what a rollback needs
        let verify = !prefill && t > 1 && self.spec.is_some();
        if verify && b != 1 {
            candle_core::bail!("inkling2: speculative verification runs one sequence per step, got {b}");
        }
        if prefill && starts.first() == Some(&0) {
            if let (Some(spec), Some(slot)) = (&self.spec, slot) {
                spec.reset(slot);
            }
        }
        *self.conv_rec.lock().expect("conv record poisoned") = verify.then(Vec::new);
        if verify && mistralrs_quant::titan_cfg::flag("INKLING_MEMLOG", false) {
            tracing::info!("inkling2 dflash memlog: verify at {}, {} MiB free", starts[0], device_free_bytes(&self.device).unwrap_or(0) >> 20);
        }
        let timer = (verify && dflash_time()).then(|| {
            let _ = self.device.synchronize();
            std::time::Instant::now()
        });
        let out = self.forward_trunk(input_ids, &starts, ctx, fresh, self.spec.is_some() && b == 1);
        let conv = self.conv_rec.lock().expect("conv record poisoned").take();
        let (x, taps) = out?;
        if let (Some(spec), Some(slot), Some(taps)) = (&self.spec, slot, taps) {
            spec.push_rows(slot, starts[0], taps);
            if verify {
                let conv = conv.unwrap_or_default();
                spec.rows.lock().expect("spec rows poisoned").verify = Some(Verify { start: starts[0], rows: t, slot, conv });
            }
        }
        if verify {
            let logits = self.head(&x)?;
            if let (Some(t), Some(spec)) = (timer, &self.spec) {
                self.device.synchronize()?;
                spec.rows.lock().expect("spec rows poisoned").verify_secs += t.elapsed().as_secs_f64();
            }
            if dflash_debug() {
                let picks = logits.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?;
                let ids = input_ids.flatten_all()?.to_vec1::<u32>()?;
                tracing::info!("inkling2 dflash debug: verify at {} rows {ids:?} target picks {picks:?}", starts[0]);
            }
            return Ok(logits);
        }
        let x = ctx.logits(&x)?;
        self.head(&x)
    }

    fn head(&self, x: &Tensor) -> Result<Tensor> {
        let mut logits = fwd(&self.output, &x.contiguous()?)?;
        if self.hp.softcap > 0.0 {
            logits = ((logits / self.hp.softcap)?.tanh()? * self.hp.softcap)?;
        }
        logits.narrow(D::Minus1, 0, self.hp.vocab_unpadded)?.contiguous()
    }

    fn forward_chunked(&self, input_ids: &Tensor, ctx: &ModelForwardContext<'_>) -> Result<Tensor> {
        let (b, total) = input_ids.dims2()?;
        let base = ctx.seqlen_offsets().to_vec();
        let base0 = base.first().copied().unwrap_or(0);
        let position_ids = ctx.position_ids_vec();
        let recurrent_metadata = ctx.recurrent_metadata().cloned();
        let kind = ctx.recurrent_batch_kind().expect("prefill");
        let chunk = prefill_chunk();
        let slot = prefix_slot(ctx);
        let rec_slot = state_slot(ctx);
        if base0 == 0 {
            if let (Some(spec), Some(slot)) = (&self.spec, rec_slot) {
                spec.reset(slot);
            }
            if let Some(slot) = slot {
                self.prefix_points.lock().expect("prefix points poisoned").remove(&slot);
            }
        }
        let last_start = (total - 1) / chunk * chunk;
        let last_lens = ctx.context_lens().iter().map(|(start, len)| (start - last_start, *len)).collect::<Vec<_>>();
        let end = base.iter().max().copied().unwrap_or(0) + total + 1;
        self.cache.hybrid().reserve_attention(end)?;

        let mut out = None;
        for (i, start) in (0..total).step_by(chunk).enumerate() {
            super::quantized_qwen35_moe::cuda_pool::between_chunks(&self.device, i, base0 + start)?;
            let len = chunk.min(total - start);
            let is_last = start + len == total;
            if is_last && start > 0 && b == 1 {
                // the last chunk boundary: a later prompt sharing this prefix resumes here (prefix cache)
                if let Some(slot) = slot {
                    self.save_prefix_point(slot, base0 + start)?;
                }
            }
            let offsets = base.iter().map(|o| o + start).collect::<Vec<_>>();
            let lens = if is_last { last_lens.clone() } else { vec![(len - 1, 1); b] };
            let mut chunk_ctx = ModelForwardContext::new(&offsets, &lens, &position_ids, None, ctx.flash_params())
                .with_recurrent_batch_kind(kind)
                .with_recurrent_metadata(recurrent_metadata.clone());
            #[cfg(feature = "cuda")]
            if mistralrs_quant::titan_cfg::flag("INKLING_MEMLOG", false) && start % (8 * chunk) == 0 {
                use candle_core::cuda::cudarc::driver::result;
                if let Ok((free, _)) = result::mem_get_info() {
                    tracing::info!("inkling2 prefill: chunk at {start} of {total}, {} MiB free", free >> 20);
                }
            }
            let capture = self.spec.is_some() && b == 1;
            let (x, taps) = self.forward_trunk(&input_ids.narrow(1, start, len)?, &offsets, &mut chunk_ctx, start == 0 && base0 == 0, capture)?;
            if let (Some(spec), Some(slot), Some(taps)) = (&self.spec, rec_slot, taps) {
                // prompt rows wait for the first draft in host memory: next to a long prompt's working set the drafter's
                // context projections would not fit, and VRAM is free again once the prompt is done
                spec.push_rows(slot, base0 + start, taps.to_device(&Device::Cpu)?);
            }
            if is_last {
                out = Some(self.head(&chunk_ctx.logits(&x)?)?);
            }
        }
        Ok(out.expect("at least one chunk"))
    }

    fn positions(&self, starts: &[usize], t: usize) -> Result<Positions> {
        let hp = &self.hp;
        let mut tau = Vec::with_capacity(starts.len() * t);
        for &s in starts {
            for i in 0..t {
                let pos = (s + i) as f64;
                tau.push((1.0 + hp.log_alpha * ((pos + 1.0) / hp.log_floor).max(1.0).ln()) as f32);
            }
        }
        Ok(Positions {
            starts: starts.to_vec(),
            t,
            tau: Tensor::from_vec(tau, (starts.len(), t, 1, 1), &self.device)?,
            bias_idx: Mutex::new(HashMap::new()),
        })
    }

    fn forward_trunk(
        &self,
        input_ids: &Tensor,
        starts: &[usize],
        ctx: &mut ModelForwardContext<'_>,
        fresh: bool,
        capture: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let hp = &self.hp;
        let t = input_ids.dim(1)?;
        let want: &[usize] = match (&self.spec, capture) {
            (Some(spec), true) => &spec.tap_visits,
            _ => &[],
        };
        let mut caught = Vec::with_capacity(want.len() + 1);
        let mut v = 0usize;
        let pos = self.positions(starts, t)?;
        let md = ctx
            .recurrent_metadata()
            .cloned()
            .ok_or_else(|| candle_core::Error::msg("inkling2: recurrent metadata is required"))?;
        let mut x = self.tok_embeddings.forward(input_ids, &self.device)?.to_dtype(DType::F32)?;
        x = self.tok_norm.forward(&x)?;
        let mut hybrid = self.cache.hybrid();
        let n_slots = hp.n_slots();
        let mut blocks: Vec<Tensor> = Vec::new();

        let mut run = |slot: usize, ip: usize, cur: Tensor, blocks: &mut Vec<Tensor>, msgs: Option<(&Tensor, &LoopLayer)>| -> Result<Tensor> {
            let (att, rec) = hybrid.caches.split_at_mut(n_slots);
            let (HybridLayerCache::Attention(kv), HybridLayerCache::Recurrent(pool)) = (&mut att[slot], &mut rec[slot]) else {
                candle_core::bail!("inkling2: slot {slot} caches are not an attention/recurrent pair");
            };
            self.layer(slot, ip, cur, blocks, msgs, kv, pool, &md, fresh, &pos)
        };

        match &hp.lp {
            None => {
                for il in 0..hp.n_phys {
                    tap(&mut caught, want, &mut v, &x);
                    x = run(il, il, x, &mut blocks, None)?;
                }
            }
            Some(lp) => {
                for il in 0..lp.start {
                    tap(&mut caught, want, &mut v, &x);
                    x = run(il, il, x, &mut blocks, None)?;
                }
                let prelude = x.clone();
                let prelude_blocks = blocks.clone();
                for pass in 0..lp.passes {
                    let mut messages = None;
                    if pass > 0 {
                        let bank: Vec<Tensor> = blocks[prelude_blocks.len() + 1..].to_vec();
                        let bank_out = x.clone();
                        x = prelude.clone();
                        blocks = prelude_blocks.clone();
                        messages = Some((bank, bank_out));
                    }
                    for ip in lp.start..lp.end {
                        let slot = if pass == 0 { ip } else { hp.n_phys + (pass - 1) * (lp.end - lp.start) + (ip - lp.start) };
                        tap(&mut caught, want, &mut v, &x);
                        x = match &messages {
                            None => run(slot, ip, x, &mut blocks, None)?,
                            Some((bank, bank_out)) => {
                                let ll = &self.loop_layers[ip - lp.start];
                                let msgs = mix(bank, bank_out, &ll.msg_query)?;
                                run(slot, ip, x, &mut blocks, Some((&msgs, ll)))?
                            }
                        };
                    }
                }
                for il in lp.end..hp.n_phys {
                    tap(&mut caught, want, &mut v, &x);
                    x = run(il, il, x, &mut blocks, None)?;
                }
            }
        }
        drop(hybrid);
        let out = take(&mix(&blocks, &x, &self.output_res_query)?, 0)?;
        let out = self.output_norm.forward(&out)?;
        if want.is_empty() {
            return Ok((out, None));
        }
        // (rows, taps, E): the inputs of the tapped visits, then the final norm output
        caught.push(out.clone());
        let taps = Tensor::stack(&caught, 2)?.squeeze(0)?.to_dtype(DType::BF16)?;
        Ok((out, Some(taps)))
    }

    /// One layer visit. `ip` is the physical layer index used for the block bookkeeping.
    fn layer(
        &self,
        slot: usize,
        ip: usize,
        cur: Tensor,
        blocks: &mut Vec<Tensor>,
        msgs: Option<(&Tensor, &LoopLayer)>,
        kv: &mut KvCache,
        pool: &mut RecurrentStatePool,
        md: &RecurrentMetadata,
        fresh: bool,
        pos: &Positions,
    ) -> Result<Tensor> {
        let hp = &self.hp;
        let mut prof = Prof::new(cur.device(), cur.dim(1)?);
        let il = hp.phys(slot);
        let layer = &self.layers[il];
        let a = &layer.attn;
        let swa = hp.is_swa[il];
        let (n, t, e) = cur.dims3()?;
        let (h, hkv, d) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let kg = hp.k_gqa();

        // convolution history of this slot: K | V | attention output | FFN output
        let indices = if md.state_indices().device().same_device(pool.device()) {
            md.state_indices().clone()
        } else {
            md.state_indices().to_device(pool.device())?
        };
        prof.mark("state");
        let mut cx = ConvCtx {
            input: if fresh { None } else { Some(pool.gather_conv_state(&indices)?.to_dtype(DType::F32)?.contiguous()?) },
            out: Tensor::zeros((n, hp.conv_channels(), hp.conv_k - 1), DType::F32, cur.device())?,
            full: self.conv_rec.lock().expect("conv record poisoned").is_some().then(Vec::new),
        };

        prof.mark("inputs");
        let inp_sa = cur.clone();
        let mut inputs = [cur.clone(), cur.clone(), cur.clone()];
        if let Some(q) = &layer.attn_res_query {
            let mixed = mix(blocks, &cur, q)?; // (n, t, 1 or 3, E)
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = take(&mixed, if swa { 0 } else { j })?;
            }
        }
        if let Some((m, ll)) = msgs {
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = control(inp, &take(m, CTRL_Q + j)?, &ll.ctrl[CTRL_Q + j])?;
            }
        }
        match (&a.norm, &a.qkv_norms) {
            (Some(norm), _) if msgs.is_some() => {
                for inp in inputs.iter_mut() {
                    *inp = norm.forward(inp)?;
                }
            }
            (Some(norm), _) => {
                let x = norm.forward(&inputs[0])?;
                inputs = [x.clone(), x.clone(), x];
            }
            (None, Some(norms)) => {
                for (inp, nm) in inputs.iter_mut().zip(norms) {
                    *inp = nm.forward(inp)?;
                }
            }
            _ => candle_core::bail!("inkling2: layer {il} has no attention input norm"),
        }

        prof.mark("proj");
        // projections and convolutions
        let q = fwd(&a.wq, &inputs[0])?;
        let k_dyn = match &a.k_conv_proj {
            Some(p) => Some(fwd(p, &inputs[1])?),
            None => None,
        };
        let v_dyn = match &a.v_conv_proj {
            Some(p) => Some(fwd(p, &inputs[2])?),
            None => None,
        };
        let k = a.k_conv.run(&fwd(&a.wk, &inputs[1])?, &mut cx, 0, k_dyn.as_ref().map(|d| (d, hkv)))?;
        let v = a.v_conv.run(&fwd(&a.wv, &inputs[2])?, &mut cx, kg, v_dyn.as_ref().map(|d| (d, hkv)))?;
        let r = fwd(&a.rel, &inputs[0])?;

        let tau = (!swa).then_some(&pos.tau);
        let q = clip_tau(&q.reshape((n, t, h, d))?, Some(&a.q_clip), hp.qk_clip, tau)?;
        let k = clip_tau(&k.reshape((n, t, hkv, d))?, None, hp.qk_clip, None)?;
        let v = rms_rows(&v.reshape((n, t, hkv, d))?, hp.rms_eps)?;
        let r = clip_tau(&r.reshape((n, t, h, hp.n_rel))?, Some(&a.rel_clip), hp.rel_clip, tau)?;
        let sinks = fwd(&a.sink, &inputs[0])?; // (n, t, H)
        // distance table per (token, head): R . bias_table - sink; the last column (past the extent) is -sink
        let table = mm_t(&r, &a.rel_bias)?.broadcast_sub(&sinks.unsqueeze(3)?)?; // (n, t, H, extent+1)

        // the fused attention kernels read an F8E4M3 cache (TITAN_KV_FP8) as stored; `append` would hand back a BF16
        // copy of the whole cache per visit (400 MB at 97k tokens, and the conversion traffic)
        let k_new = k.transpose(1, 2)?.contiguous()?.to_dtype(DType::BF16)?;
        let v_new = v.transpose(1, 2)?.contiguous()?.to_dtype(DType::BF16)?;
        let fused_attn = cfg!(feature = "cuda") && k_new.device().is_cuda() && t <= FUSED_ATTN_MAX_T && d == 128 && fused_part("ATTN");
        let (k_all, v_all) = if fused_attn { kv.append_raw(&k_new, &v_new)? } else { kv.append(&k_new, &v_new)? };
        prof.mark("attend");
        let attn = self.attend(&q, &k_all, &v_all, &table, swa, pos)?; // (n, t, H*D)
        drop((k_all, v_all));
        kv.clear_last_append_result();

        prof.mark("out");
        let gate = candle_nn::ops::sigmoid(&fwd(&a.wgate, &inputs[0])?)?;
        let o = fwd(&a.wo, &attn.mul(&gate)?)?;
        let o = a.post_conv.run(&o, &mut cx, 2 * kg, None)?;

        let mut cur = if ip % hp.res_block == 0 {
            blocks.push(inp_sa);
            o
        } else {
            (inp_sa + o)?
        };

        prof.mark("mix_ffn");
        // MoE
        let ffn_inp = cur.clone();
        let mut f = take(&mix(blocks, &cur, &layer.ffn_res_query)?, 0)?;
        if let Some((m, ll)) = msgs {
            f = control(&f, &take(m, CTRL_FFN)?, &ll.ctrl[CTRL_FFN])?;
        }
        let f = layer.ffn_norm.forward(&f)?;
        prof.mark("moe");
        let f = layer.moe.forward(&f, hp)?;
        prof.mark("conv");
        let f = layer.ffn_post_conv.run(&f, &mut cx, 2 * kg + e, None)?;
        cur = (ffn_inp + f)?;

        prof.mark("hist");
        pool.scatter_conv_state_with_host_indices(&indices, md.state_indices_host(), &cx.out.to_dtype(pool.conv_dtype())?)?;
        if let Some(full) = cx.full.take() {
            let full = Tensor::cat(&full, 1)?;
            if let Some(rec) = self.conv_rec.lock().expect("conv record poisoned").as_mut() {
                rec.push((slot, full));
            }
        }
        prof.mark("end");
        Ok(cur)
    }

    /// Attention with the relative-position bias and a zero sink. `q` `(n, t, H, D)`, `k_all`/`v_all`
    /// `(n, Hkv, L, D)` (the most recent L positions, ending at this chunk's last token), `table`
    /// `(n, t, H, extent + 1)`. Returns `(n, t, H*D)`.
    fn attend(&self, q: &Tensor, k_all: &Tensor, v_all: &Tensor, table: &Tensor, swa: bool, pos: &Positions) -> Result<Tensor> {
        let hp = &self.hp;
        let (n, t, h, d) = q.dims4()?;
        let hkv = hp.n_head_kv;
        let g = h / hkv;
        let l = k_all.dim(2)?;
        let ext = hp.rel_extent;
        let scale = 1.0 / (d as f64).sqrt();
        let dev = q.device();
        let mut rows = Vec::with_capacity(n);
        for b in 0..n {
            let end = pos.starts[b] + pos.t;
            #[cfg(feature = "cuda")]
            if dev.is_cuda() && t <= FUSED_ATTN_MAX_T && d == 128 && fused_part("ATTN") {
                let o = crate::titan_inkling::attn(
                    &q.get(b)?,
                    // views, not `get`: on the (strided) cache view `get` copied this layer's whole K and V
                    // (~200 MB at 100k tokens, per full-attention visit); the kernels take the strides
                    &k_all.narrow(0, b, 1)?.squeeze(0)?,
                    &v_all.narrow(0, b, 1)?.squeeze(0)?,
                    &table.get(b)?,
                    pos.starts[b],
                    end - l,
                    swa.then_some(hp.n_swa),
                    scale as f32,
                )?;
                check("attn", &o, || self.attend_ref_one(q, k_all, v_all, table, swa, pos, b))?;
                rows.push(o);
                continue;
            }
            rows.push(self.attend_ref_one(q, k_all, v_all, table, swa, pos, b)?);
        }
        Tensor::stack(&rows, 0)
    }

    fn attend_ref_one(&self, q: &Tensor, k_all: &Tensor, v_all: &Tensor, table: &Tensor, swa: bool, pos: &Positions, b: usize) -> Result<Tensor> {
        let hp = &self.hp;
        let (_, t, h, d) = q.dims4()?;
        let hkv = hp.n_head_kv;
        let g = h / hkv;
        let l = k_all.dim(2)?;
        let ext = hp.rel_extent;
        let scale = 1.0 / (d as f64).sqrt();
        let dev = q.device();
        {
            let kb = k_all.get(b)?.to_dtype(DType::F32)?; // (Hkv, L, D)
            let vb_t = v_all.get(b)?.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?; // (Hkv, D, L)
            let qb = q.get(b)?.transpose(0, 1)?.contiguous()?; // (H, t, D)
            let tb = table.get(b)?.transpose(0, 1)?.contiguous()?; // (H, t, ext+1)
            let end = pos.starts[b] + pos.t; // one past the last position in the cache
            let first_key = end - l;
            let block = (SCORES_BYTES / (4 * h * l)).clamp(1, t);
            let mut outs = Vec::with_capacity(t.div_ceil(block));
            for i0 in (0..t).step_by(block) {
                let lq = block.min(t - i0);
                // (Hkv, g*lq, D) . (Hkv, D, L) -> (H, lq, L)
                let qg = qb.narrow(1, i0, lq)?.reshape((hkv, g * lq, d))?;
                let scores = (qg.matmul(&kb.t()?)? * scale)?.reshape((h, lq, l))?;
                let key = (b, swa, l, i0, lq);
                let cached = pos.bias_idx.lock().expect("bias index cache poisoned").get(&key).cloned();
                let (idx, mask) = match cached {
                    Some(v) => v,
                    None => {
                        let mut idx = Vec::with_capacity(lq * l);
                        let mut mask = Vec::with_capacity(lq * l);
                        for i in 0..lq {
                            let p = pos.starts[b] + i0 + i;
                            for j in 0..l {
                                let kp = first_key + j;
                                let valid = kp <= p && (!swa || p - kp < hp.n_swa);
                                let dist = p.saturating_sub(kp);
                                idx.push(if valid && dist < ext { dist as u32 } else { ext as u32 });
                                mask.push(if valid { 0f32 } else { f32::NEG_INFINITY });
                            }
                        }
                        let idx = Tensor::from_vec(idx, (1, lq, l), dev)?.broadcast_as((h, lq, l))?.contiguous()?;
                        let mask = Tensor::from_vec(mask, (1, lq, l), dev)?;
                        pos.bias_idx.lock().expect("bias index cache poisoned").insert(key, (idx.clone(), mask.clone()));
                        (idx, mask)
                    }
                };
                let bias = tb.narrow(1, i0, lq)?.contiguous()?.gather(&idx, 2)?; // (H, lq, L)
                let logits = (scores + bias)?.broadcast_add(&mask)?;
                // softmax over the keys and one zero-logit sink
                let m = logits.max_keepdim(2)?.clamp(0f32, f32::INFINITY)?;
                let ex = logits.broadcast_sub(&m)?.exp()?;
                let denom = (ex.sum_keepdim(2)? + m.neg()?.exp()?)?;
                let p = ex.broadcast_div(&denom)?.reshape((hkv, g * lq, l))?;
                let o = p.matmul(&vb_t.t()?)?.reshape((h, lq, d))?; // (H, lq, D)
                outs.push(o);
            }
            let o = if outs.len() == 1 { outs.remove(0) } else { Tensor::cat(&outs, 1)? };
            o.transpose(0, 1)?.contiguous()?.reshape((t, h * d))
        }
    }
}

/// `INKLING_PROFILE=1`: device-synchronized wall time per section of a layer visit, printed every 2048 visits.
struct Prof {
    dev: Option<Device>,
    last: std::time::Instant,
    cur: &'static str,
    /// 0: one-row decode visits, 1: verification visits (2..=PROF_VERIFY_MAX_ROWS rows); prompt chunks are not profiled.
    kind: usize,
}

const PROF_VERIFY_MAX_ROWS: usize = 16;
static PROF_ACC: Mutex<[Option<(HashMap<&'static str, f64>, u64)>; 2]> = Mutex::new([None, None]);

impl Prof {
    fn new(dev: &Device, rows: usize) -> Self {
        let on = rows <= PROF_VERIFY_MAX_ROWS && mistralrs_quant::titan_cfg::flag("INKLING_PROFILE", false);
        if on {
            let _ = dev.synchronize();
        }
        Self { dev: on.then(|| dev.clone()), last: std::time::Instant::now(), cur: "pre", kind: usize::from(rows > 1) }
    }
    fn mark(&mut self, next: &'static str) {
        let Some(dev) = &self.dev else { return };
        let _ = dev.synchronize();
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.last).as_secs_f64();
        let mut acc = PROF_ACC.lock().expect("prof");
        let (map, visits) = acc[self.kind].get_or_insert_with(|| (HashMap::new(), 0));
        *map.entry(self.cur).or_default() += dt;
        if next == "end" {
            *visits += 1;
            if *visits % 384 == 0 {
                let mut v: Vec<_> = map.iter().map(|(k, t)| (*k, *t)).collect();
                v.sort_by(|a, b| b.1.total_cmp(&a.1));
                let total: f64 = v.iter().map(|x| x.1).sum();
                let parts: Vec<String> = v.iter().map(|(k, t)| format!("{k} {:.0}us", 1e6 * t / *visits as f64)).collect();
                tracing::info!("inkling2 profile {} ({visits} visits, {:.0}us/visit): {}", ["decode", "verify"][self.kind], 1e6 * total / *visits as f64, parts.join(", "));
            }
        }
        self.last = now;
        self.cur = next;
    }
}

/// Mix a cross-pass message into a looped layer input: `(1 - forget) * cur + gain * message`, both
/// gated on `cur` and the message.
fn control(cur: &Tensor, message: &Tensor, ctrl: &(Tensor, Tensor, Tensor)) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if cur.device().is_cuda() && fused_part("CTRL") {
        let (down, gain, forget) = ctrl;
        let y = crate::titan_inkling::control(cur, message, down, gain, forget, MIX_EPS as f32)?;
        check("ctrl", &y, || control_ref(cur, message, ctrl))?;
        return Ok(y);
    }
    control_ref(cur, message, ctrl)
}

fn control_ref(cur: &Tensor, message: &Tensor, ctrl: &(Tensor, Tensor, Tensor)) -> Result<Tensor> {
    let (down, gain, forget) = ctrl;
    let gate = mm_t(&Tensor::cat(&[rms_rows(cur, MIX_EPS)?, rms_rows(message, MIX_EPS)?], D::Minus1)?, down)?;
    let gain = mm_t(&gate, gain)?.tanh()?;
    let forget = mm_t(&gate, forget)?.tanh()?;
    (cur - forget.mul(cur)?)? + gain.mul(message)?
}

/// Prefix cache (see `PrefixCacheManagerV2::search_hybrid`): the conv states and the sliding-window rings cannot
/// rewind, so a resume point keeps both (host copies) at its length; the full-attention KV is cut to any point.
/// Points: the last chunk boundary of each prompt pass and the finished sequence's end.
impl ModelWeights {
    fn is_window_slot(&self, slot: usize) -> bool {
        self.hp.is_swa[self.hp.phys(slot)]
    }

    /// Host snapshots of the sliding-window rings among `caches` (one per layer visit), `None` unless all are at `len`.
    fn windows_host(&self, cache_at: impl Fn(usize) -> Option<KvCache>, len: usize) -> Result<Option<Vec<Option<(RotatingCacheSnapshot, RotatingCacheSnapshot)>>>> {
        let mut out = Vec::with_capacity(self.hp.n_slots());
        for s in 0..self.hp.n_slots() {
            if !self.is_window_slot(s) {
                out.push(None);
                continue;
            }
            match cache_at(s) {
                Some(KvCache::Rotating { k, v }) if k.current_seq_len() == len && v.current_seq_len() == len => {
                    out.push(Some((ring_to_host(&k)?, ring_to_host(&v)?)))
                }
                _ => {
                    // a resume point needs every window ring at `len`; one missing or at the wrong length
                    // drops the whole point silently, so say why
                    tracing::debug!(
                        "inkling2 windows_host: slot {s} unavailable (want all window slots at len {len}); dropping resume points"
                    );
                    return Ok(None);
                }
            }
        }
        Ok(Some(out))
    }

    /// Save the state of recurrent slot `slot` just after its first `len` tokens (mid prompt pass) as a resume point.
    fn save_prefix_point(&self, slot: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let hybrid = self.cache.hybrid();
        let windows = self.windows_host(
            |s| match &hybrid.caches[s] {
                HybridLayerCache::Attention(kv) => Some(kv.clone()),
                _ => None,
            },
            len,
        )?;
        let Some(windows) = windows else {
            return Ok(());
        };
        let gdn = hybrid.titan_snapshot_physical_host(slot)?;
        drop(hybrid);
        let mut points = self.prefix_points.lock().expect("prefix points poisoned");
        let v = points.entry(slot).or_default();
        v.retain(|p| p.len != len);
        v.push(Arc::new(HybridPrefixPoint { len, boundary: true, gdn, mtp_hidden: None, windows, history: Vec::new() }));
        Ok(())
    }

    /// Host copies of the caches of `seq`, which just finished: full-attention KV, the state at its end and the
    /// points saved during its prompt passes.
    pub(crate) fn prefix_export(&self, seq: &crate::sequence::Sequence) -> Result<Option<HybridPrefixEntry>> {
        if let Some(spec) = &self.spec {
            // the finished sequence no longer drafts: the export's host copies get the drafter's VRAM
            spec.park(&self.device)?;
        }
        if !crate::prefix_cacher::hybrid_prefix_cache_on() {
            return Ok(None);
        }
        let toks = seq.get_toks();
        let Some(slot) = seq.recurrent_state_idx() else {
            return Ok(None);
        };
        let n_slots = self.hp.n_slots();
        let seq_kv = seq.normal_cache_ref();
        let attention = |i: usize| seq_kv.get(i).and_then(Option::as_ref);
        let p = (0..n_slots).find(|&s| !self.is_window_slot(s)).and_then(attention).map_or(0, KvCache::current_seq_len);
        if p == 0 || p > toks.len() {
            return Ok(None);
        }
        let hybrid = self.cache.hybrid();
        let mut kv = Vec::with_capacity(hybrid.num_layers());
        for i in 0..hybrid.num_layers() {
            kv.push(if i < n_slots && !self.is_window_slot(i) {
                match attention(i).map(|layer| kv_to_host(layer, p)).transpose()?.flatten() {
                    Some(host) => Some(host),
                    None => return Ok(None),
                }
            } else {
                None
            });
        }
        let end = self.windows_host(|s| attention(s).cloned(), p)?;
        let gdn_end = hybrid.titan_snapshot_physical_host(slot)?;
        drop(hybrid);
        let mut points = self.prefix_points.lock().expect("prefix points poisoned").remove(&slot).unwrap_or_default();
        if let Some(windows) = end {
            points.push(Arc::new(HybridPrefixPoint { len: p, boundary: false, gdn: gdn_end, mtp_hidden: None, windows, history: Vec::new() }));
        }
        points.retain(|pt| pt.len <= p && pt.windows.len() == n_slots);
        if points.is_empty() {
            return Ok(None);
        }
        Ok(Some(HybridPrefixEntry { tokens: toks[..p].to_vec(), kv, mtp_kv: None, points, keys: Vec::new() }))
    }

    /// Write the first `q` positions of host `k`, `v` into `kv`'s own device buffers when they hold `need` positions
    /// and match in dtype; `false` (nothing written) otherwise.
    fn restore_in_place(kv: &mut KvCache, k: &Tensor, v: &Tensor, q: usize, need: usize) -> Result<bool> {
        let KvCache::Normal { k: kc, v: vc } = kv else {
            return Ok(false);
        };
        let fits = |c: &crate::kv_cache::SingleCache, h: &Tensor| {
            c.host_split.is_none()
                && c.capacity_seq_len >= need
                && c.all_data.as_ref().is_some_and(|d| d.device().is_cuda() && d.dtype() == h.dtype() && d.dim(c.dim).is_ok_and(|n| n >= need))
        };
        if !fits(kc, k) || !fits(vc, v) {
            return Ok(false);
        }
        for (c, h) in [(kc, k), (vc, v)] {
            let d = c.all_data.as_ref().expect("checked");
            d.slice_set(&h.narrow(c.dim, 0, q)?.contiguous()?.to_device(d.device())?, c.dim, 0)?;
            c.current_seq_len = q;
        }
        Ok(true)
    }

    /// Put a prefix-cache hit into place before the sequence's prompt step: the full-attention KV cut to the resume
    /// point (with the context's room under TITAN_KV_PREALLOC), the sliding-window rings and the conv states.
    pub(crate) fn prefix_restore(&self, seq: &mut crate::sequence::Sequence) -> Result<()> {
        let Some(resume) = seq.take_hybrid_resume() else {
            return Ok(());
        };
        let q = resume.len;
        let entry = &resume.entry;
        let slot = seq
            .recurrent_state_idx()
            .ok_or_else(|| candle_core::Error::msg("inkling2 prefix restore: sequence has no recurrent slot"))?;
        let point = entry
            .points
            .iter()
            .find(|p| p.len == q)
            .ok_or_else(|| candle_core::Error::msg("inkling2 prefix restore: no resume point"))?;
        let n_slots = self.hp.n_slots();
        // the sequence holds the prompt tokens after the resume point
        let total = q + seq.get_toks().len();
        let cap = if crate::kv_cache::cuda_kv_prealloc() { self.max_seq_len } else { total + 1 }.max(q);
        let free_before = device_free_bytes(&self.device).unwrap_or(0);
        let mut in_place = 0usize;
        let mut hybrid = self.cache.hybrid();
        let max_seq_len = hybrid.config().max_seq_len;
        let mut caches = Vec::with_capacity(entry.kv.len());
        for (i, kv) in entry.kv.iter().enumerate() {
            caches.push(if i >= n_slots {
                None
            } else if self.is_window_slot(i) {
                let Some(Some((k, v))) = point.windows.get(i) else {
                    candle_core::bail!("inkling2 prefix restore: no ring for layer visit {i}");
                };
                Some(KvCache::Rotating { k: ring_from_host(k, &self.device)?, v: ring_from_host(v, &self.device)? })
            } else {
                let Some((k, v)) = kv else {
                    candle_core::bail!("inkling2 prefix restore: no KV for layer visit {i}");
                };
                // into the layer's preallocated buffer when it has the room: a second full-context buffer per layer
                // does not fit next to the weights
                let reused = match &mut hybrid.caches[i] {
                    HybridLayerCache::Attention(kv @ KvCache::Normal { .. }) => {
                        Self::restore_in_place(kv, k, v, q, total + 1)?.then(|| kv.clone())
                    }
                    _ => None,
                };
                match reused {
                    Some(kv) => {
                        in_place += 1;
                        Some(kv)
                    }
                    None => Some(kv_from_host(k, v, q, cap, max_seq_len, &self.device)?),
                }
            });
        }
        hybrid.titan_restore_slot(slot, &point.gdn)?;
        drop(hybrid);
        if let Some(spec) = &self.spec {
            spec.reset(slot);
        }
        *seq.normal_cache() = caches;
        tracing::debug!(
            "inkling2 prefix restore at {q}: {in_place} layers in place, {} -> {} MiB free",
            free_before >> 20,
            device_free_bytes(&self.device).unwrap_or(0) >> 20
        );
        self.prefix_points
            .lock()
            .expect("prefix points poisoned")
            .insert(slot, entry.points.iter().filter(|p| p.len <= q).cloned().collect());
        Ok(())
    }
}

/// The recurrent slot of a one-sequence step.
fn state_slot(ctx: &ModelForwardContext<'_>) -> Option<usize> {
    match ctx.recurrent_metadata()?.state_indices_host()? {
        [slot] => Some(*slot as usize),
        _ => None,
    }
}

/// Keeps `x` when visit `v` is one the drafter taps, then counts the visit.
fn tap(caught: &mut Vec<Tensor>, want: &[usize], v: &mut usize, x: &Tensor) {
    if want.contains(v) {
        caught.push(x.clone());
    }
    *v += 1;
}

/// `TITAN_DFLASH=<dir>`: a DFlash2 drafter for this model (Inkling-2-Mini-DFlash2) proposes the tokens a step verifies.
fn dflash_dir() -> Option<String> {
    mistralrs_quant::titan_cfg::var("TITAN_DFLASH").ok().filter(|v| !v.trim().is_empty())
}

/// `TITAN_DFLASH_N`: draft tokens per step, at most the drafter's block size minus one (the default).
fn dflash_n() -> Option<usize> {
    mistralrs_quant::titan_cfg::var("TITAN_DFLASH_N").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0)
}

/// `TITAN_DFLASH_DEBUG=1`: log every draft and the target's picks for its verification rows.
fn dflash_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::var("TITAN_DFLASH_DEBUG").is_ok_and(|v| v == "1"))
}

/// `TITAN_DFLASH_DEBUG=time`: device-synchronized timings of drafting and verification (slows both down).
fn dflash_time() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::var("TITAN_DFLASH_DEBUG").is_ok_and(|v| v == "time"))
}

/// `TITAN_DFLASH_DUMP=<file>`: append every draft step's selector inputs (offline tree-acceptance analysis; slow).
/// Record (little endian): u32 magic 0x55425431, pos_c, anchor, n, k, hidden, ntoks, toks[ntoks], then per draft row:
/// f32 logsumexp, u32 ids[k], f32 logits[k] (descending), f32 hidden[hidden].
fn dflash_dump_path() -> Option<&'static str> {
    static P: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| mistralrs_quant::titan_cfg::var("TITAN_DFLASH_DUMP").ok().filter(|v| !v.is_empty())).as_deref()
}

fn dflash_dump_step(path: &str, toks: &[u32], pos_c: usize, anchor: u32, hidden: &Tensor, logits: &Tensor) -> Result<()> {
    use std::io::Write;
    const K: usize = 64;
    let logits = logits.to_dtype(DType::F32)?.squeeze(0)?.to_vec2::<f32>()?;
    let hidden = hidden.to_dtype(DType::F32)?.squeeze(0)?.to_vec2::<f32>()?;
    let n = logits.len();
    let h = hidden.first().map_or(0, |r| r.len());
    let mut out: Vec<u8> = Vec::with_capacity(32 + toks.len() * 4 + n * (4 + 8 * K + 4 * h));
    for v in [0x5542_5431u32, pos_c as u32, anchor, n as u32, K as u32, h as u32, toks.len() as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for t in toks {
        out.extend_from_slice(&t.to_le_bytes());
    }
    for (row, hrow) in logits.iter().zip(hidden.iter()) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + row.iter().map(|&x| ((x - max) as f64).exp()).sum::<f64>().ln() as f32;
        let mut idx: Vec<u32> = (0..row.len() as u32).collect();
        idx.select_nth_unstable_by(K, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        idx.truncate(K);
        idx.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        out.extend_from_slice(&lse.to_le_bytes());
        for &i in &idx {
            out.extend_from_slice(&i.to_le_bytes());
        }
        for &i in &idx {
            out.extend_from_slice(&row[i as usize].to_le_bytes());
        }
        for &x in hrow {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(candle_core::Error::wrap)?;
    f.write_all(&out).map_err(candle_core::Error::wrap)?;
    Ok(())
}

/// `TITAN_DFLASH_PARK_CONTEXT`: prompt steps ending at or past this position park the drafter (default 8192).
fn dflash_park_context() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| mistralrs_quant::titan_cfg::var("TITAN_DFLASH_PARK_CONTEXT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(DFLASH_PARK_CONTEXT))
}

/// `TITAN_DFLASH_PARK_ROWS`: fewest prompt rows that park the drafter (default 64).
fn dflash_park_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| mistralrs_quant::titan_cfg::var("TITAN_DFLASH_PARK_ROWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(DFLASH_PARK_ROWS))
}

const DFLASH_PARK_CONTEXT: usize = 8192;
const DFLASH_PARK_ROWS: usize = 64;

/// Context rows the drafter keeps: its sliding window plus a block.
const DRAFT_CONTEXT_ROWS: usize = 2048 + 16;
/// Verification steps between acceptance log lines.
const SPEC_LOG_EVERY: u64 = 200;

/// A running verification: its first position, rows, recurrent slot, and per layer visit the convolution
/// histories plus inputs `(1, C, taps - 1 + rows)` to take the state after any kept row from.
struct Verify {
    start: usize,
    rows: usize,
    slot: usize,
    conv: Vec<(usize, Tensor)>,
}

#[derive(Default)]
struct SpecRows {
    /// Per recurrent slot, tap rows `(first position, (rows, taps, E))` the drafter's context has not taken yet.
    pending: HashMap<usize, Vec<(usize, Tensor)>>,
    verify: Option<Verify>,
    steps: u64,
    drafted: u64,
    accepted: u64,
    /// The drafter's weights are parked (`Spec::park_for_prompt`).
    parked: bool,
    /// `TITAN_DFLASH_DEBUG=time`: synchronized wall time of drafting and of verification forwards.
    draft_secs: f64,
    verify_secs: f64,
}

impl SpecRows {
    fn pending_end(&self, slot: usize) -> Option<usize> {
        let (start, rows) = self.pending.get(&slot)?.last()?;
        Some(start + rows.dim(0).ok()?)
    }

    /// Drops the pending rows at positions `len..`.
    fn truncate(&mut self, slot: usize, len: usize) -> Result<()> {
        let Some(list) = self.pending.get_mut(&slot) else {
            return Ok(());
        };
        list.retain(|(start, _)| *start < len);
        if let Some((start, rows)) = list.last_mut() {
            let keep = len - *start;
            if rows.dim(0)? > keep {
                *rows = rows.narrow(0, 0, keep)?;
            }
        }
        Ok(())
    }
}

struct Spec {
    drafter: DFlashDraftModel,
    n_draft: usize,
    /// Layer visits whose input the drafter reads; its last tap is the final norm output.
    tap_visits: Vec<usize>,
    /// `(vocab,)`: 0 on the real vocabulary, -inf on the padding the drafter's selector must not pick.
    vocab_mask: Tensor,
    rows: Arc<Mutex<SpecRows>>,
}

impl Spec {
    fn load(hp: &Hp, device: &Device) -> Result<Option<Self>> {
        let Some(dir) = dflash_dir() else {
            return Ok(None);
        };
        let n_visits = hp.n_slots();
        let mut config = crate::speculative::MtpConfig::new(dir.clone(), None);
        // greedy drafts: the verifier keeps the target's distribution either way
        config.draft_sampling_method = crate::speculative::MtpDraftSamplingMethod::Greedy;
        let drafter = DFlashDraftModel::load(
            &config,
            DFlashLoadTarget {
                num_layers: n_visits + 1,
                hidden_size: hp.n_embd,
                yarn_rope_config: None,
                device,
                dtype: DType::BF16,
                // 206 MiB of codebooks would leave too little VRAM for a long prompt next to a 128k KV cache
                host_selector_codebooks: true,
                // and its weights step aside for long prompts (`Spec::park`)
                parkable_weights: true,
            },
            false,
        )?;
        let ids = drafter.target_layer_ids.clone();
        if ids.last() != Some(&n_visits) || ids.windows(2).any(|w| w[0] >= w[1]) {
            candle_core::bail!("inkling2 dflash: tap layers {ids:?} must be increasing and end at the final norm ({n_visits})");
        }
        let block = drafter.block_size();
        let n_draft = dflash_n().unwrap_or(block - 1).min(block - 1);
        let raw = std::fs::read_to_string(std::path::Path::new(&dir).join("config.json")).map_err(candle_core::Error::wrap)?;
        let vocab = serde_json::from_str::<serde_json::Value>(&raw)
            .map_err(candle_core::Error::wrap)?
            .get("vocab_size")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| candle_core::Error::msg("inkling2 dflash: drafter config has no vocab_size"))? as usize;
        let mask = (0..vocab).map(|i| if i < hp.vocab_unpadded { 0f32 } else { f32::NEG_INFINITY }).collect::<Vec<_>>();
        tracing::info!(
            "inkling2: DFlash drafter {dir} (block {block}, {n_draft} drafts, taps {ids:?}, selector {})",
            drafter.has_selector()
        );
        // parked from the start: the first draft brings the weights back from host memory into titan's long-lived pool
        drafter.park_weights()?;
        crate::titan_swap::trim_pool(device);
        Ok(Some(Self {
            drafter,
            n_draft,
            tap_visits: ids[..ids.len() - 1].to_vec(),
            vocab_mask: Tensor::from_vec(mask, vocab, device)?,
            rows: Arc::new(Mutex::new(SpecRows { parked: true, ..SpecRows::default() })),
        }))
    }

    /// Before a prompt step of `rows` rows ending at position `end`: past `TITAN_DFLASH_PARK_CONTEXT` (and with at least
    /// `TITAN_DFLASH_PARK_ROWS` rows), the drafter's weights and contexts give their VRAM to the prompt's working set
    /// (next to a 128k KV cache on 16 GB the two do not fit together); the first draft afterwards restores them.
    fn park_for_prompt(&self, end: usize, rows: usize, device: &Device) -> Result<()> {
        if end < dflash_park_context() || rows < dflash_park_rows() {
            return Ok(());
        }
        self.park(device)
    }

    /// Park unconditionally (between requests).
    fn park(&self, device: &Device) -> Result<()> {
        let mut st = self.rows.lock().expect("spec rows poisoned");
        if st.parked {
            return Ok(());
        }
        st.parked = true;
        drop(st);
        self.drafter.park_weights()?;
        crate::titan_swap::trim_pool(device);
        Ok(())
    }

    /// Restore parked weights (first draft after a long prompt).
    fn unpark(&self) -> Result<()> {
        let mut st = self.rows.lock().expect("spec rows poisoned");
        if !st.parked {
            return Ok(());
        }
        st.parked = false;
        drop(st);
        crate::titan_swap::trim_pool(self.drafter.device());
        self.drafter.unpark_weights()
    }

    /// A new sequence in `slot`: its rows start over.
    fn reset(&self, slot: usize) {
        self.drafter.release_seqs(&[slot]);
        let mut st = self.rows.lock().expect("spec rows poisoned");
        st.pending.remove(&slot);
        if st.verify.as_ref().is_some_and(|v| v.slot == slot) {
            st.verify = None;
        }
    }

    /// Move the pending tap rows of `slot` (which must end at `end`) into the drafter's context; a gap restarts it.
    fn feed(&self, slot: usize, end: usize) -> Result<()> {
        let drafter = &self.drafter;
        let Some(list) = self.rows.lock().expect("spec rows poisoned").pending.remove(&slot) else {
            return Ok(());
        };
        if list.iter().any(|(_, rows)| rows.device().is_cpu()) {
            // the first draft after a prompt: the prompt's scratch is still held by the stream pool
            crate::titan_swap::trim_pool(drafter.device());
            if mistralrs_quant::titan_cfg::flag("INKLING_MEMLOG", false) {
                if let Ok(Some(a)) = crate::utils::memory_usage::MemoryUsage.query_cuda_allocator(drafter.device()) {
                    let pool = a.async_pool.map(|p| (p.current.reserved >> 20, p.current.used >> 20));
                    tracing::info!("inkling2 dflash memlog: first feed after a prompt: device free {} MiB, pool (reserved, used) {pool:?} MiB", a.available >> 20);
                }
            }
        }
        let first = list.first().map(|(s, _)| *s).unwrap_or(end);
        let last = list.last().map(|(s, r)| s + r.dim(0).unwrap_or(0)).unwrap_or(end);
        if last != end {
            drafter.release_seqs(&[slot]);
            return Ok(());
        }
        let from = match drafter.ctx_next_pos(slot) {
            Some(next) if next >= first && next <= end => next,
            _ => {
                drafter.release_seqs(&[slot]);
                first
            }
        };
        if from >= end {
            return Ok(());
        }
        // one append per pushed piece (a prompt chunk at most): the context ring takes them in place, so the only
        // scratch is one piece's projections (a whole window at once needed ~150 MiB right after a long prompt)
        let dev = drafter.device().clone();
        for (start, rows) in &list {
            let len = rows.dim(0)?;
            if start + len <= from {
                continue;
            }
            let skip = from.saturating_sub(*start);
            let part = rows.narrow(0, skip, len - skip)?.to_device(&dev)?; // (R, taps, E)
            let r = part.dim(0)?;
            let taps = (0..part.dim(1)?).map(|i| part.narrow(1, i, 1)?.squeeze(1)?.unsqueeze(0)).collect::<Result<Vec<_>>>()?;
            drafter.append_ctx_batch(&taps, (0..r as u32).collect(), &[CtxAppend { seq_id: slot, rows: r, start_pos: start + skip }])?;
        }
        Ok(())
    }

    /// Tap rows `(rows, taps, E)` of positions `start..` from a forward; keeps the drafter's context window of them.
    fn push_rows(&self, slot: usize, start: usize, taps: Tensor) {
        let mut st = self.rows.lock().expect("spec rows poisoned");
        if st.pending_end(slot).is_some_and(|end| end != start) {
            st.pending.remove(&slot);
        }
        let list = st.pending.entry(slot).or_default();
        list.push((start, taps));
        let mut total: usize = list.iter().map(|(_, r)| r.dim(0).unwrap_or(0)).sum();
        while total > DRAFT_CONTEXT_ROWS && list.len() > 1 {
            total -= list.remove(0).1.dim(0).unwrap_or(0);
        }
    }
}

impl ModelWeights {
    pub(crate) fn has_dflash(&self) -> bool {
        self.spec.is_some()
    }

    pub(crate) fn dflash_draft_len(&self) -> Option<usize> {
        self.spec.as_ref().map(|s| s.n_draft)
    }

    /// Drafts after `toks` (the last one, at position `pos_c`, is the anchor the step samples from).
    pub(crate) fn speculative_draft(&self, slot: usize, toks: &[u32], pos_c: usize, max_len: usize) -> Result<Vec<u32>> {
        let Some(spec) = &self.spec else {
            return Ok(Vec::new());
        };
        let n = spec.n_draft.min(max_len).min(self.max_seq_len.saturating_sub(pos_c + 2));
        if n == 0 || toks.len() != pos_c + 1 {
            return Ok(Vec::new());
        }
        let drafter = &spec.drafter;
        let timer = dflash_time().then(|| {
            let _ = self.device.synchronize();
            std::time::Instant::now()
        });
        let memlog = mistralrs_quant::titan_cfg::flag("INKLING_MEMLOG", false);
        if memlog {
            tracing::info!("inkling2 dflash memlog: draft at {pos_c}, before feed {} MiB free", device_free_bytes(&self.device).unwrap_or(0) >> 20);
        }
        spec.unpark()?;
        spec.feed(slot, pos_c)?;
        if memlog {
            tracing::info!("inkling2 dflash memlog: draft at {pos_c}, after feed {} MiB free", device_free_bytes(&self.device).unwrap_or(0) >> 20);
        }
        if drafter.ctx_next_pos(slot) != Some(pos_c) {
            return Ok(Vec::new());
        }
        let anchor = toks[pos_c];
        let mut ids = vec![anchor];
        ids.extend(std::iter::repeat_n(drafter.mask_token_id(), n));
        let ids = Tensor::from_vec(ids, (1, n + 1), &Device::Cpu)?;
        // the drafter was trained on the target's input embeddings, which include the embedding norm
        let mut noise = self.tok_norm.forward(&self.tok_embeddings.forward(&ids, &self.device)?.to_dtype(DType::F32)?)?;
        let scale = drafter.input_embedding_scale();
        if (scale - 1.0).abs() > f64::EPSILON {
            noise = (noise * scale)?;
        }
        let hidden = drafter.draft_hidden_batch(&[slot], &noise.to_dtype(DType::BF16)?, &[pos_c])?;
        let logits = fwd(&self.output, &hidden.to_dtype(DType::F32)?.contiguous()?)?;
        let vocab = spec.vocab_mask.dim(0)?;
        let have = logits.dim(D::Minus1)?;
        let logits = if have >= vocab {
            logits.narrow(D::Minus1, 0, vocab)?
        } else {
            let pad = Tensor::zeros((1, n, vocab - have), DType::F32, logits.device())?;
            Tensor::cat(&[&logits, &pad], D::Minus1)?
        };
        let logits = logits.broadcast_add(&spec.vocab_mask)?.contiguous()?;
        if let Some(path) = dflash_dump_path() {
            dflash_dump_step(path, toks, pos_c, anchor, &hidden, &logits)?;
        }
        let mut drafts = drafter.select_greedy(&hidden, &logits, &[anchor])?.into_iter().next().unwrap_or_default();
        drafts.truncate(n);
        if let Some(t) = timer {
            self.device.synchronize()?;
            spec.rows.lock().expect("spec rows poisoned").draft_secs += t.elapsed().as_secs_f64();
        }
        if dflash_debug() {
            let plain = logits.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?;
            tracing::info!("inkling2 dflash debug: draft at {pos_c} anchor {anchor} ctx {:?} drafts {drafts:?} head argmax {plain:?}", drafter.ctx_next_pos(slot));
        }
        Ok(drafts)
    }

    /// Rollback handle for the speculative verifier (see `speculative::unpaged`).
    pub(crate) fn spec_rollback(&self) -> Option<Arc<dyn crate::speculative::unpaged::SpeculativeRollback>> {
        let spec = self.spec.as_ref()?;
        let EitherCache::Hybrid(hybrid) = &self.cache else {
            unreachable!("inkling2 always has a hybrid cache")
        };
        Some(Arc::new(SpecRollback {
            rows: spec.rows.clone(),
            hybrid: hybrid.clone(),
            n_slots: self.hp.n_slots(),
            conv_hist: self.hp.conv_k - 1,
        }))
    }
}

struct SpecRollback {
    rows: Arc<Mutex<SpecRows>>,
    hybrid: Arc<Mutex<HybridCache>>,
    n_slots: usize,
    conv_hist: usize,
}

impl crate::speculative::unpaged::SpeculativeRollback for SpecRollback {
    /// Keep the first `keep_len` positions: attention caches truncate, convolution states take the history after
    /// the last kept row, and the drafter's pending rows drop the rejected ones.
    fn keep(&self, seq_id: usize, keep_len: usize) -> Result<()> {
        let mut st = self.rows.lock().expect("spec rows poisoned");
        let Some(rec) = st.verify.take() else {
            return Ok(());
        };
        let kept = keep_len.saturating_sub(rec.start).clamp(1, rec.rows);
        st.steps += 1;
        st.drafted += (rec.rows - 1) as u64;
        st.accepted += (kept - 1) as u64;
        if st.steps.is_multiple_of(SPEC_LOG_EVERY) {
            tracing::info!(
                "inkling2 dflash: {} steps, {:.2} tokens per step, {:.1}% of drafts accepted, draft {:.2} ms, verify {:.2} ms per step",
                st.steps,
                (st.steps + st.accepted) as f64 / st.steps as f64,
                100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
                1e3 * st.draft_secs / st.steps as f64,
                1e3 * st.verify_secs / st.steps as f64
            );
        }
        st.truncate(rec.slot, rec.start + kept)?;
        drop(st);
        if kept == rec.rows {
            return Ok(());
        }
        let mut hybrid = self.hybrid.lock().expect("hybrid cache poisoned");
        for (visit, full) in &rec.conv {
            let Some(HybridLayerCache::Recurrent(pool)) = hybrid.get_mut(self.n_slots + visit) else {
                candle_core::bail!("inkling2 rollback: visit {visit} has no convolution state");
            };
            let state = full.narrow(2, kept, self.conv_hist)?.to_dtype(pool.conv_dtype())?.contiguous()?;
            pool.scatter_conv_state_for_indices(&[rec.slot as u32], &state)?;
        }
        hybrid.truncate_sequence_attention_to(seq_id, rec.start + kept)
    }
}
