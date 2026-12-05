#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! GGUF `qwen35` (dense), `qwen35moe` (Qwen3.5/3.6) and `qwen3next` (Qwen3-Next), after llama.cpp
//! `src/models/{qwen35,qwen35moe,qwen3next}.cpp` and `conversion/qwen.py`.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Result, Tensor, D};
use mistralrs_quant::ptq1_0::PrismRot;
use mistralrs_quant::{GgufMatMul, QuantMethod, QuantMethodConfig, QuantizedConfig};

use super::quantized_qwen3_moe::{load_experts, Experts};
use crate::attention::{AttentionMask, SdpaParams};
use crate::device_map::{DeviceMappedMask, DeviceMapper};
use crate::titan_gdn::{DecodeMatmuls, DecodeRowInputs, GatedDeltaNet, GdnConfig, GdnLayerCache, GdnStateStep};
use crate::gguf::Content;
use crate::kv_cache::{
    HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, HybridPrefixEntry,
    HybridPrefixPoint, SlotHistory, RecurrentLayerConfig, RecurrentStatePool, RecurrentStateSpec,
    SingleCache,
};
use crate::layers::{CausalMaskConfig, CausalMasker, QRmsNorm, RotaryEmbedding, Sdpa};
use crate::layers_masker::PastKvLenCache;
use crate::paged_attention::{AttentionImplementation, PagedAttention};
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
use crate::pipeline::{
    EitherCache, ForwardMaskCache, KvCache, ModelForwardContext, RecurrentBatchKind, RecurrentMetadata,
};
use super::qwen4exp_parts::{self as q4x, HcMix, Ple, Qsa, QsaSel};
use crate::utils::gguf_metadata::ContentMetadata;
use crate::utils::model_config as ModelConfig;
use crate::utils::progress::{new_multi_progress, NiceProgressBar};

const ARCH_DENSE: &str = "qwen35";
const ARCH_MOE: &str = "qwen35moe";
/// Same block as `qwen35moe`; its converter keeps the GDN V heads grouped and fuses in_proj_ba (`ssm_ba`).
const ARCH_NEXT: &str = "qwen3next";
const DEFAULT_MAX_SEQ_LEN: u64 = 4096;

pub(crate) struct PropsGGUF {
    pub head_count: usize,
    pub head_count_kv: usize,
    pub block_count: usize,
    pub embedding_length: usize,
    pub rms_norm_eps: f32,
    pub max_seq_len: usize,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    pub head_dim: usize,
    /// None for the dense `qwen35`
    pub expert_used_count: Option<usize>,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub full_attention_interval: usize,
}

impl TryFrom<ContentMetadata<'_>> for PropsGGUF {
    type Error = anyhow::Error;

    fn try_from(c: ContentMetadata) -> std::result::Result<Self, Self::Error> {
        c.verify_arch_any(&[ARCH_DENSE, ARCH_MOE, ARCH_NEXT, q4x::ARCH])?;
        let is_moe = c.path_prefix != ARCH_DENSE;
        if is_moe {
            c.has_required_keys(&["expert_count", "expert_used_count"])?;
        }
        let required = [
            "attention.head_count",
            "attention.head_count_kv",
            "block_count",
            "embedding_length",
            "attention.layer_norm_rms_epsilon",
            "ssm.conv_kernel",
            "ssm.state_size",
            "ssm.group_count",
            "ssm.time_step_rank",
            "ssm.inner_size",
        ];
        c.has_required_keys(&required)?;

        let u = |k: &str| c.get_value::<u32>(k).map(|v| v as usize);
        let head_count = u("attention.head_count")?;
        let embedding_length = u("embedding_length")?;
        let head_dim = c
            .get_value::<u32>("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(embedding_length / head_count);
        let value_length = c
            .get_value::<u32>("attention.value_length")
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        anyhow::ensure!(
            value_length == head_dim,
            "qwen35: expected key_length == value_length, got {head_dim} != {value_length}"
        );

        Ok(Self {
            head_count,
            head_count_kv: u("attention.head_count_kv")?,
            block_count: u("block_count")?,
            embedding_length,
            rms_norm_eps: c.get_value("attention.layer_norm_rms_epsilon")?,
            max_seq_len: c
                .get_value::<u64>("context_length")
                .unwrap_or(DEFAULT_MAX_SEQ_LEN) as usize,
            rope_freq_base: c.get_value("rope.freq_base").unwrap_or(10_000_000_f32),
            rope_dim: c
                .get_value::<u32>("rope.dimension_count")
                .map(|v| v as usize)
                .unwrap_or(head_dim / 4),
            head_dim,
            expert_used_count: is_moe.then(|| u("expert_used_count")).transpose()?,
            ssm_conv_kernel: u("ssm.conv_kernel")?,
            ssm_state_size: u("ssm.state_size")?,
            ssm_group_count: u("ssm.group_count")?,
            ssm_time_step_rank: u("ssm.time_step_rank")?,
            ssm_inner_size: u("ssm.inner_size")?,
            full_attention_interval: u("full_attention_interval").unwrap_or(4),
        })
    }
}

// llama.cpp: head_k_dim = ssm.state_size, n_k = ssm.group_count, n_v = ssm.time_step_rank
struct GdnCfg {
    hidden_size: usize,
    rms_norm_eps: f64,
    conv_kernel: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    quant: Option<QuantizedConfig>,
}

impl GdnConfig for GdnCfg {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
    fn linear_conv_kernel_dim(&self) -> usize {
        self.conv_kernel
    }
    fn linear_key_head_dim(&self) -> usize {
        self.head_k_dim
    }
    fn linear_value_head_dim(&self) -> usize {
        self.head_v_dim
    }
    fn linear_num_key_heads(&self) -> usize {
        self.num_k_heads
    }
    fn linear_num_value_heads(&self) -> usize {
        self.num_v_heads
    }
    fn quantization_config(&self) -> &Option<QuantizedConfig> {
        &self.quant
    }
}

/// The converter reorders GDN V heads grouped (kh * r + vi, what our kernels use) -> tiled (vi * n_k + kh).
fn v_head_perm(num_k_heads: usize, num_v_heads: usize) -> Vec<usize> {
    let r = num_v_heads / num_k_heads;
    (0..num_v_heads)
        .map(|h| (h % r) * num_k_heads + h / r)
        .collect()
}

/// Gather index turning a grouped-order V activation into the converter's tiled order:
/// `tiled[perm[h] * d + j] = grouped[h * d + j]`.
fn v_gather_index(perm: &[usize], d: usize) -> Vec<u32> {
    let mut src = vec![0u32; perm.len() * d];
    for (h, &slot) in perm.iter().enumerate() {
        for j in 0..d {
            src[slot * d + j] = (h * d + j) as u32;
        }
    }
    src
}

/// Unit `h` becomes unit `perm[h]`, `outer` times at `outer_stride`; raw bytes, so quant blocks move intact.
fn permute_units(
    data: &mut [u8],
    start: usize,
    outer: usize,
    outer_stride: usize,
    unit_bytes: usize,
    perm: &[usize],
) {
    let span = unit_bytes * perm.len();
    let mut tmp = vec![0u8; span];
    for o in 0..outer {
        let base = start + o * outer_stride;
        let region = &mut data[base..base + span];
        for (h, &g) in perm.iter().enumerate() {
            tmp[h * unit_bytes..(h + 1) * unit_bytes]
                .copy_from_slice(&region[g * unit_bytes..(g + 1) * unit_bytes]);
        }
        region.copy_from_slice(&tmp);
    }
}

/// llama.cpp qwen3next `mixed_ba`: per K head, `r` beta rows then `r` alpha rows. Returns the beta
/// and alpha row blocks, each in grouped V-head order (`kh * r + vi`).
fn split_ba(data: &[u8], row_bytes: usize, num_k_heads: usize, r: usize) -> (Vec<u8>, Vec<u8>) {
    let group = 2 * r * row_bytes;
    let (mut b, mut a) = (Vec::with_capacity(data.len() / 2), Vec::with_capacity(data.len() / 2));
    for kh in 0..num_k_heads {
        let g = &data[kh * group..(kh + 1) * group];
        b.extend_from_slice(&g[..r * row_bytes]);
        a.extend_from_slice(&g[r * row_bytes..]);
    }
    (b, a)
}

fn row_bytes(q: &QTensor) -> Result<usize> {
    let cols = q.shape().dims().last().copied().unwrap_or(1);
    let dt = q.dtype();
    if cols % dt.block_size() != 0 {
        candle_core::bail!("row of {cols} not a multiple of {dt:?} block size");
    }
    Ok(cols / dt.block_size() * dt.type_size())
}

enum VReorder {
    Rows { row0: usize, rows_per_head: usize },
    Cols { cols_per_head: usize },
}

fn is_identity(perm: &[usize]) -> bool {
    perm.iter().enumerate().all(|(i, &p)| i == p)
}

fn load_v_reordered<R: std::io::Seek + std::io::Read>(
    ct: &mut Content<'_, R>,
    name: &str,
    perm: &[usize],
    how: VReorder,
    device: &Device,
) -> Result<QTensor> {
    if is_identity(perm) {
        return ct.tensor(name, device);
    }
    let q = ct.tensor(name, &Device::Cpu)?;
    v_reordered(q, name, perm, how, device)
}

/// `load_v_reordered` on a weight already in host memory.
fn v_reordered(q: QTensor, name: &str, perm: &[usize], how: VReorder, device: &Device) -> Result<QTensor> {
    if is_identity(perm) {
        let shape = q.shape().clone();
        let dtype = q.dtype();
        return QTensor::new(QStorage::from_data(std::borrow::Cow::Owned(q.data()?.into_owned()), device, dtype)?, shape);
    }
    let dtype = q.dtype();
    let shape = q.shape().clone();
    // A 1-D tensor (ssm_a, ssm_dt.bias) has one head per element: each element is a row.
    let (rb, n_rows) = if shape.rank() == 1 && dtype.block_size() == 1 {
        (dtype.type_size(), shape.elem_count())
    } else {
        (row_bytes(&q)?, shape.elem_count() / shape.dims().last().copied().unwrap_or(1))
    };
    let mut data = q.data()?.into_owned();
    match how {
        VReorder::Rows {
            row0,
            rows_per_head,
        } => {
            if row0 + perm.len() * rows_per_head > n_rows {
                candle_core::bail!("{name}: V rows out of range");
            }
            permute_units(&mut data, row0 * rb, 1, 0, rows_per_head * rb, perm);
        }
        VReorder::Cols { cols_per_head } => {
            if cols_per_head % dtype.block_size() != 0 {
                candle_core::bail!(
                    "{name}: {dtype:?} blocks ({}) do not tile a V head of {cols_per_head} columns",
                    dtype.block_size()
                );
            }
            let unit = cols_per_head / dtype.block_size() * dtype.type_size();
            if unit * perm.len() != rb {
                candle_core::bail!("{name}: V columns do not span the row");
            }
            permute_units(&mut data, 0, n_rows, rb, unit, perm);
        }
    }
    QTensor::new(
        QStorage::from_data(std::borrow::Cow::Owned(data), device, dtype)?,
        shape,
    )
}

/// `name` (`<base>.weight`) as a NanoQuant factored linear when the GGUF stores `<base>.nq_*` instead.
fn load_nq_linear<R: std::io::Seek + std::io::Read>(
    ct: &mut Content<'_, R>,
    name: &str,
    rows: Option<&[usize]>,
    cols: Option<&[usize]>,
    device: &Device,
) -> Result<Option<Arc<dyn QuantMethod>>> {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    if !ct.has_tensor(&format!("{base}.nq_u")) {
        return Ok(None);
    }
    let m = super::quantized_qwen3_moe::nq_mat(ct, base, rows, cols, device)?;
    Ok(Some(mistralrs_quant::nq::NqLinear::new_from(m)))
}

/// The index map `load_v_reordered` applies to `n` rows (or columns): unit h of the span at `start` takes unit `perm[h]`.
fn v_index(n: usize, start: usize, unit: usize, perm: &[usize]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    for (h, &g) in perm.iter().enumerate() {
        for i in 0..unit {
            idx[start + h * unit + i] = start + g * unit + i;
        }
    }
    idx
}

/// A host weight `(rows, cols)` split into its first `n` rows and the rest (row-major quant blocks).
fn split_rows(q: &QTensor, n: usize) -> Result<(QTensor, QTensor)> {
    let (rows, cols) = q.shape().dims2()?;
    let data = q.data()?;
    let rb = data.len() / rows;
    let part = |r0: usize, r1: usize| -> Result<QTensor> {
        QTensor::new(QStorage::from_data(std::borrow::Cow::Owned(data[r0 * rb..r1 * rb].to_vec()), &Device::Cpu, q.dtype())?, (r1 - r0, cols))
    };
    Ok((part(0, n)?, part(n, rows)?))
}

fn gguf_linear(q: QTensor) -> Result<Arc<dyn QuantMethod>> {
    Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
        q_weight: Arc::new(q),
        b: None,
    })?))
}

/// GGUF `prism.hadamard.*` (Ternary Bonsai 2): the weights folded with a rotated input, the lookup tables
/// storing rotated rows, and one rotation per input width (llama.cpp `llama_model_base::load_hparams`).
#[derive(Default)]
struct Prism {
    folded: HashSet<String>,
    inverse: HashSet<String>,
    rots: HashMap<usize, Arc<PrismRot>>,
    gdn_v_grouped: bool,
}

fn gguf_int(v: &candle_core::quantized::gguf_file::Value) -> Result<i64> {
    use candle_core::quantized::gguf_file::Value as V;
    Ok(match v {
        V::U8(x) => *x as i64,
        V::I8(x) => *x as i64,
        V::U16(x) => *x as i64,
        V::I16(x) => *x as i64,
        V::U32(x) => *x as i64,
        V::I32(x) => *x as i64,
        V::U64(x) => *x as i64,
        V::I64(x) => *x,
        other => candle_core::bail!("prism.hadamard: expected an integer, got {other:?}"),
    })
}

impl Prism {
    fn load(md: &HashMap<String, candle_core::quantized::gguf_file::Value>, device: &Device) -> Result<Self> {
        let Some(version) = md.get("prism.hadamard.version") else {
            return Ok(Self::default());
        };
        let version = gguf_int(version)?;
        let tied = md.get("prism.hadamard.tied_output").map(|v| v.to_bool()).transpose()?.unwrap_or(false);
        if version != 1 || tied {
            candle_core::bail!("prism.hadamard version {version} (tied output {tied}): only version 1 is supported");
        }
        let get = |k: &str| md.get(&format!("prism.hadamard.{k}")).ok_or_else(|| candle_core::Error::msg(format!("prism.hadamard.{k} missing")));
        let block = gguf_int(get("block_size")?)?;
        let transform = get("transform")?.to_string()?.clone();
        let axis = get("axis")?.to_string()?.clone();
        let sign_mode = get("sign_mode")?.to_string()?.clone();
        if block != 1024 || transform != "normalized-sylvester-walsh-hadamard" || axis != "input-last-dimension" {
            candle_core::bail!("prism.hadamard: block {block} / {transform} / {axis} not supported (1024-wide normalized Sylvester WHT on the input)");
        }
        let names = |k: &str| -> Result<HashSet<String>> {
            match md.get(&format!("prism.hadamard.{k}")) {
                Some(v) => v.to_vec()?.iter().map(|n| Ok(n.to_string()?.clone())).collect(),
                None => Ok(HashSet::new()),
            }
        };
        let folded = names("weight_names")?;
        let inverse = names("inverse_weight_names")?;
        if inverse.iter().any(|n| n != "token_embd.weight") {
            candle_core::bail!("prism.hadamard: inverse tables {inverse:?} (only token_embd.weight is supported)");
        }
        let mut signs: HashMap<usize, Vec<f32>> = HashMap::new();
        match sign_mode.as_str() {
            "identity" => {}
            "explicit" => {
                let widths = get("sign_widths")?.to_vec()?.iter().map(gguf_int).collect::<Result<Vec<_>>>()?;
                let values = get("sign_values")?.to_vec()?.iter().map(gguf_int).collect::<Result<Vec<_>>>()?;
                let mut off = 0usize;
                for w in widths {
                    let w = w as usize;
                    if w == 0 || w % 1024 != 0 || off + w > values.len() {
                        candle_core::bail!("prism.hadamard: bad sign width {w}");
                    }
                    let v = &values[off..off + w];
                    if v.iter().any(|&x| x != 1 && x != -1) {
                        candle_core::bail!("prism.hadamard: sign values must be +-1");
                    }
                    signs.insert(w, v.iter().map(|&x| x as f32).collect());
                    off += w;
                }
                if off != values.len() {
                    candle_core::bail!("prism.hadamard: sign_values length mismatch");
                }
            }
            m => candle_core::bail!("prism.hadamard: sign mode {m}"),
        }
        let explicit = sign_mode == "explicit";
        let mut rots = HashMap::new();
        for w in signs.keys().copied().chain([5120usize]) {
            if !rots.contains_key(&w) && (!explicit || signs.contains_key(&w)) {
                rots.insert(w, Arc::new(PrismRot::new(w, signs.get(&w).map(|v| v.as_slice()), device)?));
            }
        }
        let gdn_v_grouped = md.get("prism.hadamard.gdn_v_grouped").map(|v| v.to_bool()).transpose()?.unwrap_or(false);
        tracing::info!(
            "prism hadamard: {} folded weights, {} inverse tables, rotations for widths {:?} ({sign_mode} signs)",
            folded.len(),
            inverse.len(),
            { let mut w: Vec<_> = rots.keys().copied().collect(); w.sort(); w }
        );
        Ok(Self { folded, inverse, rots, gdn_v_grouped })
    }

    fn rot(&self, width: usize) -> Result<Arc<PrismRot>> {
        self.rots.get(&width).cloned().ok_or_else(|| candle_core::Error::msg(format!("prism.hadamard: no rotation for width {width}")))
    }

    /// `name`'s weight as a linear layer, with its input rotation when it is folded.
    fn linear(&self, name: &str, q: QTensor) -> Result<Arc<dyn QuantMethod>> {
        let width = q.shape().dims().last().copied().unwrap_or(0);
        let m = GgufMatMul::new(QuantMethodConfig::Gguf { q_weight: Arc::new(q), b: None })?;
        let m = if self.folded.contains(name) { m.with_prism(self.rot(width)?) } else { m };
        Ok(Arc::new(m))
    }

    fn load_linear<R: std::io::Seek + std::io::Read>(&self, ct: &mut Content<'_, R>, name: &str, device: &Device) -> Result<Arc<dyn QuantMethod>> {
        if let Some(m) = load_nq_linear(ct, name, None, None, device)? {
            return Ok(m);
        }
        self.linear(name, ct.tensor(name, device)?)
    }
}

/// Quantized, in host memory: a dense F32 table would be 2 GB (248320 x 2048) of VRAM.
/// Lookups go through candle's `QTensor::embedding`, which dequantizes only the looked-up rows.
pub(crate) struct QEmbedding {
    q: QTensor,
    hidden: usize,
    /// prism Hadamard-latent rows: `S (H z)` after the lookup
    inverse: Option<Arc<PrismRot>>,
}

impl QEmbedding {
    pub(crate) fn new(q: QTensor) -> Result<Self> {
        let (_vocab, hidden) = q.shape().dims2()?;
        Ok(Self { q, hidden, inverse: None })
    }

    fn with_inverse(mut self, rot: Arc<PrismRot>) -> Self {
        self.inverse = Some(rot);
        self
    }

    pub(crate) fn forward(&self, ids: &Tensor, device: &Device) -> Result<Tensor> {
        let t = self.q.embedding(ids)?.to_device(device)?;
        match &self.inverse {
            #[cfg(feature = "cuda")]
            Some(rot) if device.is_cuda() => mistralrs_quant::ptq1_0::inverse_rows(&t, rot),
            Some(_) => candle_core::bail!("prism-latent embedding lookups need CUDA"),
            None => Ok(t),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn apply_inverse(&self, x: &Tensor) -> Result<Tensor> {
        match &self.inverse {
            #[cfg(feature = "cuda")]
            Some(rot) if x.device().is_cuda() => {
                mistralrs_quant::ptq1_0::inverse_rows(&x.contiguous()?, rot)
            }
            Some(_) => candle_core::bail!("prism rotation needs CUDA"),
            None => Ok(x.clone()),
        }
    }
}

struct FullAttention {
    wq: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    wv: Arc<dyn QuantMethod>,
    wo: Arc<dyn QuantMethod>,
    q_norm: QRmsNorm,
    k_norm: QRmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rotary: Arc<RotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    dtype: DType,
}

impl FullAttention {
    fn forward(
        &self,
        x: &Tensor,
        mask: &AttentionMask,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        sel: Option<&QsaSel>,
    ) -> Result<Tensor> {
        // IMRoPE: text uses 1D positions (t == h == w, partial NEOX); a vision prefill supplies
        // 3D [3, n] mrope positions (Qwen3-VL), applied per mrope-section in forward_with.
        let positions = match ctx.vision_positions() {
            Some(vp) => vp.clone(),
            None => ctx
                .text_positions(x.device(), x.dim(1)?)?
                .ok_or_else(|| candle_core::Error::msg("missing RoPE positions"))?
                .clone(),
        };
        let ctx = &*ctx;
        self.forward_with(x, mask, &positions, |q, k, v| match &self.paged_attn {
            Some(paged_attn) => match ctx.paged_layer(layer_idx) {
                Some(((key_cache, value_cache), input_metadata)) => paged_attn.forward(
                    q,
                    k,
                    v,
                    mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(ctx.flash_params()),
                ),
                None => {
                    let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                    assert!(!matches!(mask, AttentionMask::None));
                    paged_attn.forward(
                        q,
                        k,
                        v,
                        mask,
                        None,
                        None,
                        &input_metadata,
                        &self.sdpa_params,
                        Some(ctx.flash_params()),
                    )
                }
            },
            None => {
                let (k, v) = kv_cache.append_raw(k, v)?;
                match (kv_cache.host_parts()?, sel) {
                    (Some((hk, hv)), _) => self.attend_split(q, &k, &v, &hk, &hv),
                    (None, Some(sel)) => self.attend_sel(q, &k, &v, sel, Some(ctx.flash_params())),
                    (None, None) => self.attend(q, &k, &v, mask, Some(ctx.flash_params())),
                }
            }
        })
    }

    /// Split KV (TITAN_KV_SPILL): attention over the device part `k`, `v` (every row sees all of it) and the host part
    /// `hk`, `hv` (the newest positions, the rows' own among them): prompt chunks through the tiles that read both
    /// parts, decode-shaped rows as two partials (flash-decode on the device part, the CPU on the host part) merged by
    /// their log-sum-exp. (1, h, s, 256) in `q`'s dtype.
    fn attend_split(&self, q: &Tensor, k: &Tensor, v: &Tensor, hk: &Tensor, hv: &Tensor) -> Result<Tensor> {
        if q.dim(2)? > MTP_CATCHUP_MAX_ROWS {
            return crate::attention::flash_prefill_split_tiles(q, (k, v), (hk, hv), &self.sdpa_params, crate::titan_hostkv::tile());
        }
        let (og, lg) = crate::attention::flash_decode_partial(q, k, v, &self.sdpa_params)?;
        let (oh, lh) = crate::titan_hostkv::attend_partial(q, hk, hv, &self.sdpa_params)?;
        let m = lg.maximum(&lh)?;
        let wg = (lg - &m)?.exp()?;
        let wh = (lh - &m)?.exp()?;
        let o = (og.broadcast_mul(&wg)? + oh.broadcast_mul(&wh)?)?.broadcast_div(&(wg + wh)?)?;
        o.to_dtype(q.dtype())
    }

    /// Attention over the whole cache `k`, `v` after the append: a masked prompt chunk long enough for the
    /// flash-prefill kernel takes it, everything else `Sdpa`.
    fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &AttentionMask,
        flash_params: Option<&crate::pipeline::text_models_inputs_processor::FlashParams>,
    ) -> Result<Tensor> {
        if k.device().is_cpu() {
            return crate::titan_hostkv::attend(q, k, v, &self.sdpa_params);
        }
        let rows = q.dim(2)?;
        if k.dtype() == DType::F8E4M3 {
            // the cache as stored (TITAN_KV_FP8, `append_raw`): never widened whole
            let placeholder = matches!(mask, AttentionMask::Custom(t) if t.elem_count() == 1);
            if rows > MTP_CATCHUP_MAX_ROWS || placeholder {
                // a prompt chunk (its mask is the placeholder, or None after the first chunk), short ones included: tiles
                // of the cache widened one at a time, merged online, causal over the chunk's last rows
                return crate::attention::flash_prefill_host_tiles(q, k, v, &self.sdpa_params, crate::titan_hostkv::tile());
            }
            let past = k.dim(2)? - rows;
            if crate::attention::flash_decode_first_row(q, k, v, past, rows, &self.sdpa_params, None) == 0 {
                // decode rows past TITAN_ATTN_FLASH_MIN keys: flash-decode reads F8E4M3 (as verify rows do)
                let (b, h, m, d) = q.dims4()?;
                return crate::attention::flash_decode_rows(q, k, v, past, &self.sdpa_params)?
                    .reshape((b, m, h, d))?
                    .transpose(1, 2);
            }
            // a short cache: widen it
            let (k, v) = (k.to_dtype(q.dtype())?, v.to_dtype(q.dtype())?);
            return self.attend(q, &k, &v, mask, flash_params);
        }
        if matches!(mask, AttentionMask::Custom(_))
            && rows > MTP_CATCHUP_MAX_ROWS
            && crate::attention::flash_prefill_wanted(rows, k.dim(2)?)
            && crate::attention::flash_prefill_supported(q, k, v, &self.sdpa_params)
        {
            return crate::attention::flash_prefill(q, k, v, &self.sdpa_params);
        }
        if let AttentionMask::Custom(t) = mask {
            if rows > 1 && t.elem_count() == 1 {
                candle_core::bail!("qwen35: placeholder mask for {rows} rows but flash-prefill did not take them");
            }
        }
        Sdpa.run_attention(q, k, v, mask, flash_params, &self.sdpa_params)
    }

    /// `attend` keeping only the keys the QSA selection `sel` picks per row (`sel` covers `q`'s rows): host caches on the
    /// CPU (decode-shaped rows) or by device tiles, CUDA caches by the flash kernels' bitmap variants, anything else
    /// eagerly with the selection spelled out as a mask. (1, h, s, d) in `q`'s dtype.
    fn attend_sel(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        sel: &QsaSel,
        flash_params: Option<&crate::pipeline::text_models_inputs_processor::FlashParams>,
    ) -> Result<Tensor> {
        let (b, h, rows, d) = q.dims4()?;
        let past = k.dim(2)? - rows;
        // TITAN_QSA_EAGER=1: the selection as a dense mask on the eager path (the kernels' reference)
        let cuda_k = k.device().is_cuda();
        if mistralrs_quant::titan_cfg::flag("TITAN_QSA_EAGER", false) {
        } else if !cuda_k && rows <= crate::titan_hostkv::CPU_MAX_ROWS {
            return crate::titan_hostkv::attend_sel(q, k, v, &self.sdpa_params, &sel.host_rows()?);
        } else if !cuda_k || (rows > MTP_CATCHUP_MAX_ROWS && k.dtype() == DType::F8E4M3) {
            return crate::attention::flash_prefill_tiles_sel(q, k, v, &self.sdpa_params, crate::titan_hostkv::tile(), &sel.bits);
        } else if rows > MTP_CATCHUP_MAX_ROWS {
            if crate::attention::flash_prefill_supported(q, k, v, &self.sdpa_params) && self.n_head / self.n_kv_head == FLASH_SEL_REP {
                return crate::attention::flash_prefill_sel(q, k, v, &self.sdpa_params, &sel.bits);
            }
        } else if crate::attention::flash_decode_supported(q, k, v, &self.sdpa_params) {
            return crate::attention::flash_decode_rows_sel(q, k, v, past, &self.sdpa_params, &sel.bits)?
                .reshape((b, rows, h, d))?
                .transpose(1, 2);
        }
        let widen = |t: &Tensor| -> Result<Tensor> { t.to_device(q.device())?.to_dtype(q.dtype()) };
        let (k, v) = (widen(k)?, widen(v)?);
        let mask = AttentionMask::Custom(sel.dense_mask(k.dim(2)?, q.dtype(), q.device())?);
        Sdpa.run_attention(q, &k, &v, &mask, flash_params, &self.sdpa_params)
    }

    /// Eager attention over `kv_cache` at explicit RoPE `positions` (the MTP block, and one row of a
    /// speculative verification, which must match the decode step bit for bit).
    fn forward_eager(
        &self,
        x: &Tensor,
        mask: &AttentionMask,
        kv_cache: &mut KvCache,
        positions: &Tensor,
        flash_params: Option<&crate::pipeline::text_models_inputs_processor::FlashParams>,
    ) -> Result<Tensor> {
        self.forward_with(x, mask, positions, |q, k, v| {
            let (k, v) = kv_cache.append_raw(k, v)?;
            match kv_cache.host_parts()? {
                Some((hk, hv)) => self.attend_split(q, &k, &v, &hk, &hv),
                None => self.attend(q, &k, &v, mask, flash_params),
            }
        })
    }

    /// The rows `x` `(1, n, hidden)` of a verification at RoPE `positions` (`start..start + n`), each row
    /// bit-identical to its decode step: batched row-exact projections and RoPE, then one decode-shaped
    /// attention per row over the cache prefix it would have seen.
    fn forward_decode_rows(
        &self,
        x: &Tensor,
        kv_cache: &mut KvCache,
        positions: &Tensor,
        flash_params: Option<&crate::pipeline::text_models_inputs_processor::FlashParams>,
    ) -> Result<Tensor> {
        self.forward_decode_rows_sel(x, kv_cache, positions, flash_params, None)
    }

    /// `forward_decode_rows` with each row keeping only the keys its QSA selection row picks.
    fn forward_decode_rows_sel(
        &self,
        x: &Tensor,
        kv_cache: &mut KvCache,
        positions: &Tensor,
        flash_params: Option<&crate::pipeline::text_models_inputs_processor::FlashParams>,
        sel: Option<&QsaSel>,
    ) -> Result<Tensor> {
        let (q, k, v, gate) = self.decode_rows_qkv(x, positions)?;
        let y = match sel {
            Some(sel) => {
                let (b_sz, _, n, _) = q.dims4()?;
                let (k, v) = kv_cache.append_raw(&k, &v)?;
                self.attend_sel(&q, &k, &v, sel, flash_params)?.transpose(1, 2)?.reshape((b_sz, n, ()))?
            }
            None => self.decode_rows_attend(&q, &k, &v, kv_cache, flash_params)?,
        };
        self.decode_rows_out(&y, &gate, x.dtype())
    }

    /// `forward_decode_rows` up to the attention: `(q, k, v, gate)` at RoPE `positions`.
    fn decode_rows_qkv(&self, x: &Tensor, positions: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (b_sz, n, _) = x.dims3()?;
        let [q_gate, k, v] = <[Tensor; 3]>::try_from(lin_rows_many(&[&self.wq, &self.wk, &self.wv], x)?)
            .map_err(|_| candle_core::Error::msg("qwen35: three projections expected"))?;
        let q_gate = q_gate.reshape((b_sz, n, self.n_head, self.head_dim * 2))?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_gate
            .narrow(D::Minus1, self.head_dim, self.head_dim)?
            .reshape((b_sz, n, self.n_head * self.head_dim))?;
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k
            .reshape((b_sz, n, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, n, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let (q, k) = if positions.rank() == 2 {
            // Vision prefill: 3D mrope positions [3, n]. Reuse the rotary's cos/sin tables and the
            // same qk_rms_norm_rope op, gathering per mrope-section; text (rank 1) is unchanged.
            let (cos, sin) = self.rotary.get_cos_sin()?;
            let (cos_m, sin_m) =
                crate::models::bonsai_vision::mrope_gather(&cos, &sin, positions)?;
            let n = cos_m.dim(0)?;
            let ident = Tensor::arange(0u32, n as u32, cos_m.device())?;
            crate::layers::qk_rms_norm_rope(
                &q,
                &k,
                self.q_norm.weight(),
                self.k_norm.weight(),
                self.q_norm.eps(),
                self.k_norm.eps(),
                &cos_m,
                &sin_m,
                true,
                &ident,
            )?
        } else {
            self.rotary.forward_qk_norm(
                &q,
                &k,
                self.q_norm.weight(),
                self.k_norm.weight(),
                self.q_norm.eps(),
                self.k_norm.eps(),
                positions,
            )?
        };
        Ok((q.to_dtype(self.dtype)?, k.to_dtype(self.dtype)?, v.to_dtype(self.dtype)?, gate))
    }

    /// `forward_decode_rows`' attention: append the rows to the cache, one decode-shaped attention
    /// per row over the prefix it would have seen, `(b, n, heads * head_dim)`.
    fn decode_rows_attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        kv_cache: &mut KvCache,
        flash_params: Option<&crate::pipeline::text_models_inputs_processor::FlashParams>,
    ) -> Result<Tensor> {
        let (b_sz, _, n, _) = q.dims4()?;
        if crate::titan_hostkv::enabled() && q.device().is_cuda() {
            // the append below waits for the layer's queued GPU work: wake the CPU attention meanwhile
            crate::titan_hostkv::prewarm(kv_cache.current_seq_len() + n);
        }
        let prof = crate::titan_hostkv::prof_on() && q.device().is_cuda();
        let mut t0 = std::time::Instant::now();
        if prof {
            q.device().synchronize()?;
            crate::titan_hostkv::prof_mark(0, &mut t0);
        }
        let (k, v) = kv_cache.append_raw(k, v)?;
        if prof {
            crate::titan_hostkv::prof_mark(1, &mut t0);
        }
        if let Some((hk, hv)) = kv_cache.host_parts()? {
            // split KV (TITAN_KV_SPILL): every row against both parts
            return self.attend_split(q, &k, &v, &hk, &hv)?.transpose(1, 2)?.reshape((b_sz, n, ()));
        }
        let widen = |t: Tensor| -> Result<Tensor> { if t.dtype() == DType::F8E4M3 { t.to_dtype(q.dtype()) } else { Ok(t) } };
        if k.device().is_cpu() {
            // one pass over the host cache for all rows; each row still equals its decode step
            let y = Sdpa.run_attention(q, &k, &v, &AttentionMask::None, flash_params, &self.sdpa_params)?;
            return y.transpose(1, 2)?.reshape((b_sz, n, ()));
        }
        let past = k.dim(2)? - n;
        // rows from `first` on (their key counts at or above TITAN_ATTN_FLASH_MIN) share one
        // flash-decode call; each still equals its decode step (the kernel is row-exact)
        // wide verification is not row-exact anyway: every row on the one flash call, which reads the cache once
        let min_kv = (n > 1 && verify_mmq_wide()).then_some(1);
        let first = crate::attention::flash_decode_first_row(q, &k, &v, past, n, &self.sdpa_params, min_kv);
        let mut ys = (0..first)
            .map(|r| {
                let q = q.narrow(2, r, 1)?.contiguous()?;
                let k = widen(k.narrow(2, 0, past + r + 1)?)?;
                let v = widen(v.narrow(2, 0, past + r + 1)?)?;
                Sdpa.run_attention(&q, &k, &v, &AttentionMask::None, flash_params, &self.sdpa_params)?
                    .reshape((b_sz, 1, ()))
            })
            .collect::<Result<Vec<_>>>()?;
        if first < n {
            ys.push(crate::attention::flash_decode_rows(
                &q.narrow(2, first, n - first)?,
                &k,
                &v,
                past + first,
                &self.sdpa_params,
            )?);
        }
        Tensor::cat(&ys, 1)
    }

    /// `forward_decode_rows` of a batch whose sequences keep their own host caches `kvs`, at RoPE `positions`: the
    /// projections run batched (row-exact), then each sequence gets its batch-1 step's RoPE, append and attention.
    fn forward_decode_rows_many(
        &self,
        x: &Tensor,
        kvs: &mut [&mut KvCache],
        positions: &[Tensor],
        lin: LinRows,
    ) -> Result<Tensor> {
        let (b_sz, n, _) = x.dims3()?;
        crate::titan_hostkv::prewarm(kvs.iter().map(|kv| kv.current_seq_len()).max().unwrap_or(0) + n);
        let q_gate = lin(&self.wq, x)?.reshape((b_sz, n, self.n_head, self.head_dim * 2))?;
        let k = lin(&self.wk, x)?;
        let v = lin(&self.wv, x)?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?.transpose(1, 2)?.contiguous()?;
        let gate = q_gate
            .narrow(D::Minus1, self.head_dim, self.head_dim)?
            .reshape((b_sz, n, self.n_head * self.head_dim))?;
        let k = k.reshape((b_sz, n, self.n_kv_head, self.head_dim))?.transpose(1, 2)?;
        let v = v.reshape((b_sz, n, self.n_kv_head, self.head_dim))?.transpose(1, 2)?;
        let mut qs = Vec::with_capacity(b_sz);
        let mut ks = Vec::with_capacity(b_sz);
        for (s, positions) in positions.iter().enumerate() {
            let (q, k) = self.rotary.forward_qk_norm(
                &q.narrow(0, s, 1)?,
                &k.narrow(0, s, 1)?,
                self.q_norm.weight(),
                self.k_norm.weight(),
                self.q_norm.eps(),
                self.k_norm.eps(),
                positions,
            )?;
            qs.push(q.to_dtype(self.dtype)?);
            ks.push(k.to_dtype(self.dtype)?);
        }
        let q = Tensor::cat(&qs, 0)?;
        // the cache's own F8E4M3 conversion, once for the batch
        let host = |t: &Tensor| t.contiguous()?.to_dtype(DType::F8E4M3)?.to_device(&Device::Cpu);
        let k = host(&Tensor::cat(&ks, 0)?)?;
        let v = host(&v.to_dtype(self.dtype)?)?;
        let caches = kvs
            .iter_mut()
            .enumerate()
            .map(|(s, kv)| kv.append(&k.narrow(0, s, 1)?, &v.narrow(0, s, 1)?))
            .collect::<Result<Vec<_>>>()?;
        let y = crate::titan_hostkv::attend_many(&q, &caches, &self.sdpa_params)?;
        let y = y.transpose(1, 2)?.reshape((b_sz, n, ()))?;
        let gate = candle_nn::ops::sigmoid(&gate.to_dtype(y.dtype())?)?;
        lin(&self.wo, &y.broadcast_mul(&gate)?.to_dtype(x.dtype())?)
    }

    /// `forward_decode_rows` after the attention `y`: the output gate and `wo`.
    fn decode_rows_out(&self, y: &Tensor, gate: &Tensor, x_dtype: DType) -> Result<Tensor> {
        let gate = candle_nn::ops::sigmoid(&gate.to_dtype(y.dtype())?)?;
        let y = y.broadcast_mul(&gate)?;
        lin_rows(&self.wo, &y.to_dtype(x_dtype)?)
    }

    fn forward_with(
        &self,
        x: &Tensor,
        mask: &AttentionMask,
        positions: &Tensor,
        attend: impl FnOnce(&Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        // attn_q is [q | gate] per head, like Qwen3-Next
        let q_gate = self.wq.forward(x)?;
        let k = self.wk.forward(x)?;
        let v = self.wv.forward(x)?;

        let q_gate = q_gate.reshape((b_sz, seq_len, self.n_head, self.head_dim * 2))?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_gate
            .narrow(D::Minus1, self.head_dim, self.head_dim)?
            .reshape((b_sz, seq_len, self.n_head * self.head_dim))?;

        let (q, k, v) = if seq_len != 1 {
            let q = q.transpose(1, 2)?.contiguous()?;
            let k = k
                .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
                .transpose(1, 2)?;
            let v = v
                .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
                .transpose(1, 2)?;
            (q, k, v)
        } else {
            let q = q.reshape((b_sz, self.n_head, seq_len, self.head_dim))?;
            let k = k.reshape((b_sz, self.n_kv_head, seq_len, self.head_dim))?;
            let v = v.reshape((b_sz, self.n_kv_head, seq_len, self.head_dim))?;
            (q, k, v)
        };

        let (q, k) = if positions.rank() == 2 {
            // Vision prefill: 3D mrope positions [3, n]. Reuse the rotary's cos/sin tables and the
            // same qk_rms_norm_rope op, gathering per mrope-section; text (rank 1) is unchanged.
            let (cos, sin) = self.rotary.get_cos_sin()?;
            let (cos_m, sin_m) =
                crate::models::bonsai_vision::mrope_gather(&cos, &sin, positions)?;
            let n = cos_m.dim(0)?;
            let ident = Tensor::arange(0u32, n as u32, cos_m.device())?;
            crate::layers::qk_rms_norm_rope(
                &q,
                &k,
                self.q_norm.weight(),
                self.k_norm.weight(),
                self.q_norm.eps(),
                self.k_norm.eps(),
                &cos_m,
                &sin_m,
                true,
                &ident,
            )?
        } else {
            self.rotary.forward_qk_norm(
                &q,
                &k,
                self.q_norm.weight(),
                self.k_norm.weight(),
                self.q_norm.eps(),
                self.k_norm.eps(),
                positions,
            )?
        };
        let (q, k, v) = (
            q.to_dtype(self.dtype)?,
            k.to_dtype(self.dtype)?,
            v.to_dtype(self.dtype)?,
        );

        let y = attend(&q, &k, &v)?;

        let y = if !matches!(mask, AttentionMask::None) {
            y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?
        } else {
            y.reshape((b_sz, seq_len, ()))?
        };
        let gate = candle_nn::ops::sigmoid(&gate.to_dtype(y.dtype())?)?;
        let y = y.broadcast_mul(&gate)?;
        self.wo.forward(&y.to_dtype(x.dtype())?)
    }

    /// `forward_with` of one decode row, up to the attention: `(q, k, v, gate)`, the same ops.
    #[cfg(feature = "cuda")]
    fn decode_qkv(&self, x: &Tensor, positions: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (b_sz, seq_len, _) = x.dims3()?;
        if seq_len != 1 {
            candle_core::bail!("qwen35 decode_qkv: one row, got {seq_len}");
        }
        let q_gate = self.wq.forward(x)?;
        let k = self.wk.forward(x)?;
        let v = self.wv.forward(x)?;
        let q_gate = q_gate.reshape((b_sz, seq_len, self.n_head, self.head_dim * 2))?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_gate
            .narrow(D::Minus1, self.head_dim, self.head_dim)?
            .reshape((b_sz, seq_len, self.n_head * self.head_dim))?;
        let q = q.reshape((b_sz, self.n_head, seq_len, self.head_dim))?;
        let k = k.reshape((b_sz, self.n_kv_head, seq_len, self.head_dim))?;
        let v = v.reshape((b_sz, self.n_kv_head, seq_len, self.head_dim))?;
        let (q, k) = if positions.rank() == 2 {
            // Vision prefill: 3D mrope positions [3, n]. Reuse the rotary's cos/sin tables and the
            // same qk_rms_norm_rope op, gathering per mrope-section; text (rank 1) is unchanged.
            let (cos, sin) = self.rotary.get_cos_sin()?;
            let (cos_m, sin_m) =
                crate::models::bonsai_vision::mrope_gather(&cos, &sin, positions)?;
            let n = cos_m.dim(0)?;
            let ident = Tensor::arange(0u32, n as u32, cos_m.device())?;
            crate::layers::qk_rms_norm_rope(
                &q,
                &k,
                self.q_norm.weight(),
                self.k_norm.weight(),
                self.q_norm.eps(),
                self.k_norm.eps(),
                &cos_m,
                &sin_m,
                true,
                &ident,
            )?
        } else {
            self.rotary.forward_qk_norm(
                &q,
                &k,
                self.q_norm.weight(),
                self.k_norm.weight(),
                self.q_norm.eps(),
                self.k_norm.eps(),
                positions,
            )?
        };
        Ok((q.to_dtype(self.dtype)?, k.to_dtype(self.dtype)?, v.to_dtype(self.dtype)?, gate))
    }

    /// `forward_with` of one decode row after the attention `y`: the output gate and `wo`.
    #[cfg(feature = "cuda")]
    fn decode_out(&self, y: &Tensor, gate: &Tensor, masked: bool, x_dtype: DType) -> Result<Tensor> {
        let (b_sz, seq_len, _) = gate.dims3()?;
        let y = if masked {
            y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?
        } else {
            y.reshape((b_sz, seq_len, ()))?
        };
        let gate = candle_nn::ops::sigmoid(&gate.to_dtype(y.dtype())?)?;
        let y = y.broadcast_mul(&gate)?;
        self.wo.forward(&y.to_dtype(x_dtype)?)
    }
}

struct SharedExpert {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    /// `(hidden, 1)`; the shared expert output is scaled by sigmoid(x . w)
    gate_inp: Tensor,
}

struct MoeBlock {
    router: QMatMul,
    experts: Experts,
    shared: SharedExpert,
    top_k: usize,
}

impl MoeBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_lookahead(xs, &[])
    }

    /// `forward_grouped_stock` over a prompt chunk; a big chunk in `prefill_moe_piece` pieces, which keep the
    /// (tokens, k, hidden) temporaries at the piece size.
    #[cfg(feature = "cuda")]
    fn forward_grouped_pieces(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        let m = xs.dim(1)?;
        let piece = moe_piece(xs.device(), m);
        if piece == 0 || m <= piece {
            return self.forward_grouped_stock(xs);
        }
        let mut parts = Vec::with_capacity(m.div_ceil(piece));
        for r0 in (0..m).step_by(piece) {
            match self.forward_grouped_stock(&xs.narrow(1, r0, piece.min(m - r0))?)? {
                Some(p) => parts.push(p),
                None => return Ok(None),
            }
        }
        Ok(Some(Tensor::cat(&parts, 1)?))
    }

    /// `forward`, passing later layers' predicted routing to the experts (see `Experts::forward_lookahead`).
    fn forward_lookahead(&self, xs: &Tensor, preds: &[(&Experts, usize, Tensor)]) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if preds.is_empty() && xs.dim(0)? == 1 && xs.dim(1)? >= PREFILL_GROUPED_MIN_ROWS && prefill_moe_mmq() {
            if let Some(y) = self.forward_grouped_pieces(xs)? {
                return Ok(y);
            }
        }
        let (b, s, hidden) = xs.dims3()?;
        let dtype = xs.dtype();
        let flat = xs.reshape(((), hidden))?.to_dtype(DType::F32)?;
        let num_tokens = flat.dim(0)?;

        let topk = self.route(&flat)?;
        let piece = moe_piece(xs.device(), num_tokens);
        if preds.is_empty() && piece > 0 && num_tokens > piece {
            // a big prompt chunk: the routed outputs are weighted and summed piece by piece
            let w = &topk.values;
            let routed = self.experts.forward_reduced(
                &flat.reshape((num_tokens, 1, hidden))?,
                &topk.indices,
                piece,
                |r0, y| self.routed_sum(y, &w.narrow(0, r0, y.dim(0)?)?),
            )?;
            return (routed + self.shared_out(&flat)?)?.reshape((b, s, hidden))?.to_dtype(dtype);
        }
        let routed = self.experts.forward_lookahead(
            &flat.reshape((num_tokens, 1, hidden))?,
            &topk.indices,
            preds,
        )?;
        self.combine(&flat, &routed, &topk.values)?
            .reshape((b, s, hidden))?
            .to_dtype(dtype)
    }

    /// `forward` for the rows of a speculative verification `(1, n, hidden)`: everything is computed
    /// one row at a time exactly as a decode step would, except the routed experts, whose kernels
    /// (candle indexed MoE, titan tiered GPU slots and CPU twin) compute each (token, expert) pair
    /// independently of the batch, so all rows share one call (and one tiered miss sync).
    fn forward_rows(&self, xs: &Tensor) -> Result<Tensor> {
        if mtp_verify_rowwise() {
            return self.forward_rows_single(xs);
        }
        let (_, n, hidden) = xs.dims3()?;
        let dev = xs.device().clone();
        let mut t = std::time::Instant::now();
        let dtype = xs.dtype();
        let (flat, topk, gates) = self.route_rows(xs)?;
        prof("m.route", &dev, &mut t);
        let routed = self.experts.forward(&flat.reshape((n, 1, hidden))?, &topk.indices)?;
        prof("m.experts", &dev, &mut t);
        self.finish_rows(&flat, &routed, &topk.values, &gates, dtype)
    }

    /// `forward_rows` before the routed experts: `(flat, top-k, shared-expert gates)`.
    fn route_rows(&self, xs: &Tensor) -> Result<(Tensor, crate::ops::TopKOutput, Tensor)> {
        let (_, n, hidden) = xs.dims3()?;
        let flat = xs.reshape((n, hidden))?.to_dtype(DType::F32)?;
        // cuBLAS picks its F32 kernel by shape (a batch of m = 1 problems is not the decode kernel
        // either): the router and shared-expert gate matmuls run per row; top-k is one warp per row.
        let per_row = |f: &dyn Fn(&Tensor) -> Result<Tensor>| -> Result<Tensor> {
            Tensor::cat(&(0..n).map(|r| f(&flat.narrow(0, r, 1)?)).collect::<Result<Vec<_>>>()?, 0)
        };
        let topk = self.route_logits(&per_row(&|row| self.router.forward(row))?)?;
        let gates = candle_nn::ops::sigmoid(&per_row(&|row| row.matmul(&self.shared.gate_inp))?)?;
        Ok((flat, topk, gates))
    }

    /// `forward_rows` after the routed experts: weighted sum plus the gated shared expert, `(1, n, hidden)`.
    fn finish_rows(&self, flat: &Tensor, routed: &Tensor, weights: &Tensor, gates: &Tensor, dtype: DType) -> Result<Tensor> {
        let (n, hidden) = flat.dims2()?;
        // fast_sum reduces each output element in one block sized by the reduced length only
        let routed = routed
            .broadcast_mul(&weights.to_dtype(routed.dtype())?.unsqueeze(D::Minus1)?)?
            .sum(D::Minus2)?
            .to_dtype(DType::F32)?;
        let sh = &self.shared;
        let g = lin_rows(&sh.gate, flat)?;
        let u = lin_rows(&sh.up, flat)?;
        let shared = lin_rows(
            &sh.down,
            &crate::ops::mul_and_act(&g, &u, crate::layers::Activation::Silu)?,
        )?;
        let shared = shared.to_dtype(DType::F32)?.broadcast_mul(gates)?;
        (routed + shared)?.reshape((1, n, hidden))?.to_dtype(dtype)
    }

    /// `forward_rows` with every op but the routed experts on one row at a time (debug reference).
    fn forward_rows_single(&self, xs: &Tensor) -> Result<Tensor> {
        let (_, n, hidden) = xs.dims3()?;
        let dtype = xs.dtype();
        let mut flats = Vec::with_capacity(n);
        let mut topks = Vec::with_capacity(n);
        for r in 0..n {
            let flat = xs.narrow(1, r, 1)?.reshape(((), hidden))?.to_dtype(DType::F32)?;
            topks.push(self.route(&flat)?);
            flats.push(flat);
        }
        let routed_rows: Vec<Tensor> = if mtp_rowwise_experts() {
            flats
                .iter()
                .zip(&topks)
                .map(|(f, t)| self.experts.forward(&f.reshape((1, 1, hidden))?, &t.indices))
                .collect::<Result<_>>()?
        } else {
            let indices = Tensor::cat(&topks.iter().map(|t| &t.indices).collect::<Vec<_>>(), 0)?;
            let all = Tensor::cat(&flats, 0)?.reshape((n, 1, hidden))?;
            let routed = self.experts.forward(&all, &indices)?;
            (0..n).map(|r| routed.narrow(0, r, 1)).collect::<Result<_>>()?
        };
        let rows = (0..n)
            .map(|r| {
                self.combine(&flats[r], &routed_rows[r], &topks[r].values)?
                    .reshape((1, 1, hidden))?
                    .to_dtype(dtype)
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&rows, 1)
    }

    fn route(&self, flat: &Tensor) -> Result<crate::ops::TopKOutput> {
        self.route_logits(&self.router.forward(flat)?)
    }

    /// `forward` of a prompt chunk through fully resident (stock) experts with llama.cpp's grouped MMQ and a
    /// device-side dispatch, instead of one indexed matvec per (token, expert); `None` for other expert sets.
    #[cfg(feature = "cuda")]
    fn forward_grouped_stock(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        let Experts::Stock { gate: QMatMul::QTensor(g), up: QMatMul::QTensor(u), down: QMatMul::QTensor(d) } = &self.experts
        else {
            return Ok(None);
        };
        let fits = |w: &QTensor| w.shape().dims3().is_ok_and(|(_, _, k)| mistralrs_quant::supports_mmq_grouped_whole(w.dtype(), k));
        if !xs.device().is_cuda() || ![g, u, d].iter().all(|w| fits(w)) {
            return Ok(None);
        }
        let (b, s, hidden) = xs.dims3()?;
        let dtype = xs.dtype();
        let flat = xs.reshape(((), hidden))?.to_dtype(DType::F32)?;
        let tokens = flat.dim(0)?;
        let topk = self.route(&flat)?;
        let k = topk.indices.dim(1)?;
        let total = tokens * k;
        let experts = g.shape().dims3()?.0;
        let dev = xs.device().as_cuda_device()?;
        let ids = topk.indices.flatten_all()?.contiguous()?;
        let (bounds, by_task, by_token) = {
            let (st, layout) = ids.storage_and_layout();
            let candle_core::Storage::Cuda(c) = &*st else {
                candle_core::bail!("qwen35 grouped experts: ids not on CUDA");
            };
            if layout.start_offset() != 0 {
                candle_core::bail!("qwen35 grouped experts: ids at an offset");
            }
            mistralrs_quant::moe_dispatch_build(c.as_cuda_slice::<u32>()?, total, experts, k, dev)?
        };
        use candle_core::cuda::cudarc::driver::CudaSlice;
        let proj = |w: &QTensor, x: &Tensor, src: &CudaSlice<u32>| {
            mistralrs_quant::grouped_moe_mmq_whole(w, x, src, &by_task, &bounds, total, tokens, experts, dev)
        };
        let act = crate::ops::mul_and_act(
            &proj(&**g, &flat, &by_token)?,
            &proj(&**u, &flat, &by_token)?,
            crate::layers::Activation::Silu,
        )?;
        let routed = proj(&**d, &act, &by_task)?.reshape((tokens, k, hidden))?;
        Ok(Some(self.combine(&flat, &routed, &topk.values)?.reshape((b, s, hidden))?.to_dtype(dtype)?))
    }

    fn route_logits(&self, router_logits: &Tensor) -> Result<crate::ops::TopKOutput> {
        // llama.cpp build_moe_ffn: softmax gating, norm_w = true (HF norm_topk_prob)
        crate::ops::moe_router_topk(
            router_logits,
            crate::ops::MoeRouterTopKConfig {
                top_k: self.top_k,
                score_function: crate::ops::MoeRouterScoreFunction::Softmax,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: true,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            },
            None,
            None,
        )
    }

    /// Weighted sum of the routed experts plus the gated shared expert, `(tokens, hidden)` F32.
    fn combine(&self, flat: &Tensor, routed: &Tensor, weights: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if epilogue_fusable(routed) {
            let (shared, logit) = self.shared_parts(flat)?;
            let dims = [routed.dim(0)?, routed.dim(D::Minus1)?];
            if let Some(y) = moe_epilogue_fused(routed, weights, Some((&shared, &logit)), None, &dims)? {
                return Ok(y);
            }
        }
        let routed = self.routed_sum(routed, weights)?;
        routed + self.shared_out(flat)?
    }

    /// The routed experts' outputs `(tokens, k, hidden)` weighted and summed over k, `(tokens, hidden)` F32.
    fn routed_sum(&self, routed: &Tensor, weights: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if epilogue_fusable(routed) {
            let dims = [routed.dim(0)?, routed.dim(D::Minus1)?];
            if let Some(y) = moe_epilogue_fused(routed, weights, None, None, &dims)? {
                return Ok(y);
            }
        }
        expert_sum(&routed.broadcast_mul(&weights.to_dtype(routed.dtype())?.unsqueeze(D::Minus1)?)?)?.to_dtype(DType::F32)
    }

    /// The shared expert before its gate, `(tokens, hidden)` F32, and the gate's logit `(tokens, 1)`.
    fn shared_parts(&self, flat: &Tensor) -> Result<(Tensor, Tensor)> {
        let sh = &self.shared;
        let g = sh.gate.forward(flat)?;
        let u = sh.up.forward(flat)?;
        let shared = sh.down.forward(&crate::ops::mul_and_act(&g, &u, crate::layers::Activation::Silu)?)?;
        Ok((shared.to_dtype(DType::F32)?, flat.matmul(&sh.gate_inp)?))
    }

    /// `combine(flat, routed, weights)` reshaped like `x_attn` plus `x_attn`: the layer's output. One fused kernel
    /// (`titan_fused`, the same f32 ops in the same order as the eight candle launches it replaces) when the shapes
    /// allow it; `TITAN_FUSED=0` keeps the ops, `TITAN_FUSED_CHECK=1` runs both and compares the bytes.
    fn combine_residual(&self, flat: &Tensor, routed: &Tensor, weights: &Tensor, x_attn: &Tensor) -> Result<Tensor> {
        let unfused = |s: &Self| -> Result<Tensor> {
            let (b, sq, hidden) = x_attn.dims3()?;
            let h = s.combine(flat, routed, weights)?.reshape((b, sq, hidden))?.to_dtype(x_attn.dtype())?;
            h + x_attn
        };
        #[cfg(feature = "cuda")]
        {
            if titan_fused_on() && x_attn.dtype() == DType::F32 && routed.dtype() == DType::F32 && x_attn.device().is_cuda() {
                if let Some(y) = self.combine_residual_fused(flat, routed, weights, x_attn)? {
                    let capturing = match x_attn.device() {
                        Device::Cuda(d) => !matches!(
                            d.cuda_stream().capture_status(),
                            Ok(candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
                        ),
                        _ => false,
                    };
                    if titan_fused_check() && !capturing {
                        let want = unfused(self)?;
                        let (a, b) = (want.flatten_all()?.to_vec1::<f32>()?, y.flatten_all()?.to_vec1::<f32>()?);
                        let bad = a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if bad > 0 {
                            tracing::error!("titan fused check: moe epilogue differs in {bad} of {} values (call {n})", a.len());
                        } else if n % 512 == 0 {
                            tracing::info!("titan fused check: moe epilogue bit-identical ({} calls)", n + 1);
                        }
                    }
                    return Ok(y);
                }
            }
        }
        unfused(self)
    }

    #[cfg(feature = "cuda")]
    fn combine_residual_fused(&self, flat: &Tensor, routed: &Tensor, weights: &Tensor, x_attn: &Tensor) -> Result<Option<Tensor>> {
        if x_attn.elem_count() != routed.dim(0)? * routed.dim(D::Minus1)? {
            return Ok(None);
        }
        let (shared, logit) = self.shared_parts(flat)?;
        moe_epilogue_fused(routed, weights, Some((&shared, &logit)), Some(x_attn), x_attn.dims())
    }

    /// The gated shared expert, `(tokens, hidden)` F32.
    fn shared_out(&self, flat: &Tensor) -> Result<Tensor> {
        let sh = &self.shared;
        let g = sh.gate.forward(flat)?;
        let u = sh.up.forward(flat)?;
        let shared = sh.down.forward(&crate::ops::mul_and_act(
            &g,
            &u,
            crate::layers::Activation::Silu,
        )?)?;
        let shared_gate = candle_nn::ops::sigmoid(&flat.matmul(&sh.gate_inp)?)?;
        shared.to_dtype(DType::F32)?.broadcast_mul(&shared_gate)
    }
}

struct DenseFfn {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    /// PTQ1_0 gate/up with a folded Hadamard: their shared input rotation (fused GLU mat-vec at 1..=4 rows)
    prism: Option<Arc<PrismRot>>,
}

impl DenseFfn {
    fn load<R: std::io::Seek + std::io::Read>(ct: &mut Content<'_, R>, prefix: &str, prism: &Prism, device: &Device) -> Result<Self> {
        let gate_name = format!("{prefix}.ffn_gate.weight");
        let up_name = format!("{prefix}.ffn_up.weight");
        let gate = prism.load_linear(ct, &gate_name, device)?;
        let up = prism.load_linear(ct, &up_name, device)?;
        let fused = [&gate, &up].iter().all(|w| w.get_qtensor().is_some_and(|q| q.dtype() == GgmlDType::PTQ1_0))
            && prism.folded.contains(&gate_name) == prism.folded.contains(&up_name);
        let prism_rot = if fused && prism.folded.contains(&gate_name) {
            Some(prism.rot(gate.get_qtensor().map(|q| q.shape().dims()[1]).unwrap_or(0))?)
        } else {
            None
        };
        Ok(Self {
            gate,
            up,
            down: prism.load_linear(ct, &format!("{prefix}.ffn_down.weight"), device)?,
            prism: prism_rot,
        })
    }

    fn ptq1_0_pair(&self) -> bool {
        [&self.gate, &self.up].iter().all(|w| w.get_qtensor().is_some_and(|q| q.dtype() == GgmlDType::PTQ1_0))
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_impl(xs, false)
    }

    /// `forward` without the widening of the down projection's output to `xs`'s dtype (the decode trunk's fused
    /// residual add takes it as it comes).
    fn forward_native(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_impl(xs, true)
    }

    fn forward_impl(&self, xs: &Tensor, native: bool) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if xs.device().is_cuda() && self.ptq1_0_pair() {
            if let (Some(g), Some(u)) = (self.gate.get_qtensor(), self.up.get_qtensor()) {
                if let Some(h) = mistralrs_quant::ptq1_0::glu_forward(&g, &u, xs, self.prism.as_deref())? {
                    return self.down.forward(&h)?.to_dtype(xs.dtype());
                }
            }
        }
        let narrowed = narrow_matvec(xs);
        let xq = narrowed.as_ref().unwrap_or(xs);
        let g = self.gate.forward(xq)?;
        let u = self.up.forward(xq)?;
        #[cfg(feature = "cuda")]
        if narrowed.is_some() && g.dtype() == DType::BF16 && u.dtype() == DType::BF16 && xs.dtype() == DType::F32 && glu_fuse() {
            // bf16 gate and up straight to the bf16 down input (titan_glu_silu_bf16): the widening casts, the f32
            // SwiGLU and the narrowing below, as one kernel with the same instructions
            let h = titan_glu_silu_bf16(&g, &u)?;
            if mistralrs_quant::titan_cfg::flag("TITAN_GLU_CHECK", false) {
                let want = narrow_matvec(&crate::ops::mul_and_act(
                    &g.to_dtype(DType::F32)?,
                    &u.to_dtype(DType::F32)?,
                    crate::layers::Activation::Silu,
                )?)
                .ok_or_else(|| candle_core::Error::msg("titan glu check: no narrowing"))?;
                let (a, b) = (h.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?, want.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?);
                let bad = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                if bad > 0 {
                    tracing::warn!("titan glu check: {bad} of {} differ", a.len());
                }
            }
            let d = self.down.forward(&h)?;
            return if native { Ok(d) } else { d.to_dtype(xs.dtype()) };
        }
        // the gating widens to xs's dtype a block of rows at a time: a prompt chunk's whole f32 gate and up
        // (~36 MiB each at 512 rows) did not always fit the device next to the weights
        let k = g.dim(D::Minus1)?;
        let rows = g.elem_count() / k;
        let (g, u) = (g.reshape((rows, k))?, u.reshape((rows, k))?);
        let gated = (0..rows)
            .step_by(FFN_GATE_ROWS)
            .map(|r0| {
                let n = FFN_GATE_ROWS.min(rows - r0);
                let g = g.narrow(0, r0, n)?.to_dtype(xs.dtype())?;
                let u = u.narrow(0, r0, n)?.to_dtype(xs.dtype())?;
                let h = crate::ops::mul_and_act(&g, &u, crate::layers::Activation::Silu)?;
                Ok(narrow_matvec(&h).unwrap_or(h))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut dims = xs.dims().to_vec();
        *dims.last_mut().unwrap() = k;
        let h = Tensor::cat(&gated, 0)?.reshape(dims)?;
        self.down.forward(&h)?.to_dtype(xs.dtype())
    }

    /// Rows of a speculative verification. The three matmuls run through `lin_rows` (one launch for all rows, each
    /// row's result independent of how many rows share it); the SiLU gating is elementwise and therefore
    /// row-independent.
    fn forward_rows(&self, xs: &Tensor) -> Result<Tensor> {
        let narrowed = narrow_matvec(xs);
        let xq = narrowed.as_ref().unwrap_or(xs);
        let [g, u] = <[Tensor; 2]>::try_from(lin_rows_many(&[&self.gate, &self.up], xq)?)
            .map_err(|_| candle_core::Error::msg("qwen35: two FFN projections expected"))?;
        let (g, u) = (g.to_dtype(xs.dtype())?, u.to_dtype(xs.dtype())?);
        let h = crate::ops::mul_and_act(&g, &u, crate::layers::Activation::Silu)?;
        let hq = narrow_matvec(&h);
        lin_rows(&self.down, hq.as_ref().unwrap_or(&h))?.to_dtype(xs.dtype())
    }
}

enum Ffn {
    Moe(MoeBlock),
    Dense(DenseFfn),
}

impl Ffn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Moe(moe) => moe.forward(xs),
            Self::Dense(ffn) => ffn.forward(xs),
        }
    }

    /// `forward`, a dense FFN's output left in the down projection's dtype (see `DenseFfn::forward_native`).
    fn forward_native(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Moe(moe) => moe.forward(xs),
            Self::Dense(ffn) => ffn.forward_native(xs),
        }
    }
}

impl Ffn {
    /// Rows of a speculative verification, each bit-identical to its decode step (see `MoeBlock::forward_rows`).
    fn forward_rows(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Moe(moe) => moe.forward_rows(xs),
            // the PTQ1_0 mat-vec gives every row its single-row bits at 1..=4 rows
            Self::Dense(ffn) if ffn.ptq1_0_pair() && xs.dim(1)? <= PTQ1_0_ROWS => ffn.forward(xs),
            Self::Dense(ffn) => ffn.forward_rows(xs),
        }
    }
}

enum Mixer {
    Attention(FullAttention),
    Linear(GatedDeltaNet),
}

struct DecoderLayer {
    mixer: Mixer,
    attn_norm: QRmsNorm,
    post_attention_norm: QRmsNorm,
    ffn: Ffn,
    /// qwen4exp: the hyper-connection mixers before the mixer and before the FFN (in place of the two norms)
    hc: Option<(HcMix, HcMix)>,
    /// qwen4exp: the PLE n-gram block added to the streams before this layer's mixer
    ple: Option<Ple>,
    /// qwen4exp: the QSA indexer of a full-attention layer
    qsa: Option<Qsa>,
}

pub struct ModelWeights {
    tok_embeddings: QEmbedding,
    /// Image placeholder token id for the GGUF VL path (Bonsai). `None` = text-only; the embed
    /// splice is a no-op when either this or `ctx.image_embeds()` is absent.
    image_token_id: Option<u32>,
    layers: Vec<DecoderLayer>,
    norm: QRmsNorm,
    output: Arc<dyn QuantMethod>,
    pub device: Device,
    pub cache: EitherCache,
    pub max_seq_len: usize,
    mapper: Option<Box<dyn DeviceMapper + Send + Sync>>,
    dtype: DType,
    /// CUDA GDN kernels only take F16/BF16
    gdn_dtype: DType,
    /// The file's nextn (MTP) block, loaded when `TITAN_MTP` asks for drafts.
    mtp: Option<MtpBlock>,
    spec: Arc<Mutex<SpecState>>,
    /// Prefix cache: recurrent-state resume points of the running sequence of each recurrent slot,
    /// saved during its prompt passes (and carried over from the entry it resumed), collected with
    /// its caches when it finishes (`prefix_export`).
    prefix_points: Mutex<HashMap<usize, Vec<Arc<HybridPrefixPoint>>>>,
    /// `TITAN_CUDA_GRAPHS=1`: the captured decode segments (see `forward_trunk_graphed`).
    #[cfg(feature = "cuda")]
    graphs: super::titan_graph::SegmentGraphs,
    /// qwen4exp: the final hyper-connection mixer (it is the output norm) and the stream count
    hc_head: Option<(HcMix, usize)>,
    ub_probe: Option<super::ubtree_probe::UbProbe>,
    dflash: Option<super::qwen35_dflash::QwenDFlash>,
}

#[cfg(feature = "cuda")]
pub(crate) const TITAN_FUSED_PTX: &str = include_str!("titan_fused_oxide.ptx");

/// `TITAN_GRAPH_RUNS` (default on): consecutive GDN layers captured as one graph segment (`forward_trunk_graphed`).
fn graph_runs() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_GRAPH_RUNS", true))
}

/// `TITAN_FUSED` (default on): fused decode kernels (`titan_fused`).
pub(crate) fn titan_fused_on() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_FUSED", true))
}

/// `TITAN_FUSED_CHECK=1`: every fused call outside a graph capture (the segments' eager warm-ups) also runs the
/// unfused ops and compares the bytes.
pub(crate) fn titan_fused_check() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_FUSED_CHECK", false))
}

/// `TITAN_MTP=<n>`: draft `n` tokens per step with the GGUF's nextn (multi-token prediction) block.
/// Read at load time: the block's VRAM is planned (gguf_metadata) and it is loaded only when set.
pub(crate) fn mtp_draft_len() -> usize {
    static N: mistralrs_quant::titan_cfg::GenCell<usize> = mistralrs_quant::titan_cfg::GenCell::new();
    *N.get_or_init(|| {
        mistralrs_quant::titan_cfg::var("TITAN_MTP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
            .min(8)
    })
}

/// `TITAN_RECURRENT_SLOTS=<n>` (default 2): recurrent state slots the hybrid cache allocates at load (it doubles
/// when all are taken). Upstream's 9 (its CUDA graph batch range) cost ~1.3 GiB of VRAM on a 48-GDN-layer 27B,
/// where one sequence needs one slot.
fn recurrent_slots() -> usize {
    mistralrs_quant::titan_cfg::var("TITAN_RECURRENT_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).max(1)
}

/// `TITAN_PREFILL_CHUNK=<tokens>`: unpaged prompt passes longer than this run as consecutive chunks
/// of this many tokens (0: never chunk). Bounds the prompt pass's activations, which otherwise grow
/// with the prompt. At least `MIN_PREFILL_CHUNK`.
pub(crate) fn prefill_chunk_size() -> usize {
    static N: mistralrs_quant::titan_cfg::GenCell<usize> = mistralrs_quant::titan_cfg::GenCell::new();
    *N.get_or_init(|| {
        match mistralrs_quant::titan_cfg::var("TITAN_PREFILL_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(0) => 0,
            Some(n) => n.max(MIN_PREFILL_CHUNK),
            None => DEFAULT_PREFILL_CHUNK,
        }
    })
}

/// 512: the prompt pass's activations (MoE rows, attention scores, GDN buffers) stay small next to
/// the 1 GiB tiered reserve; 1024 was ~3% faster to prefill but failed 13k-token prompts at 16k context
/// and 30k-token prompts at 32k context once decode steps had fragmented the pool.
const DEFAULT_PREFILL_CHUNK: usize = 512;
/// qwen4exp: layers whose hyper-connection streams `TITAN_LAYER_DUMP_BIN` records (they are 4x wider).
const HC_DUMP_LAYERS: usize = 8;
/// Granularity (tokens) of the KV room a chunked prompt reserves up front (see `kv_reserve_len`; also `titan_admit`'s).
pub(crate) const KV_RESERVE_STEP: usize = 8192;
/// Device memory `kv_reserve_len` leaves for the prompt's activations before it takes a whole bucket.
const KV_BUCKET_MARGIN: usize = 512 << 20;
/// Activations a prompt forward allocates per row before its first streamed expert needs the staging ring (qwen4exp's
/// hyper-connection streams, PLE and GDN workspace took ~280 MiB of a 2048-row chunk).
const PREFILL_ROW_BYTES: usize = 192 << 10;
/// Default `TITAN_DECODE_RESERVE_MIB`: VRAM decode-shaped steps keep free next to the experts brought back after a
/// prompt (verify rows, logits, a KV bucket's per-layer copy).
const DEFAULT_DECODE_RESERVE_MIB: usize = 1024;
/// Fewest experts per layer worth bringing back to the GPU at once (each promotion syncs and uploads).
const PROMOTE_MIN_PER_LAYER: usize = 4;

/// Prompt rows from which `combine` and `routed_sum` run as one `titan_moe_epilogue_f32` (the weighted
/// `(tokens, k, hidden)` copy and its tree sum were ~1 s of a 30k prompt's 7.7 s); decode keeps the candle ops.
const EPILOGUE_FUSED_MIN_ROWS: usize = 2;
/// `titan_moe_epilogue_f32`'s per-thread slots (the kernel's `KMAX`).
const EPILOGUE_MAX_K: usize = 16;
/// The kernel's rows ride `gridDim.y`.
const EPILOGUE_MAX_ROWS: usize = 65535;

#[cfg(feature = "cuda")]
fn epilogue_fusable(routed: &Tensor) -> bool {
    titan_fused_on()
        && routed.device().is_cuda()
        && routed.dtype() == DType::F32
        && routed.dims().len() == 3
        && routed.dim(0).is_ok_and(|r| r >= EPILOGUE_FUSED_MIN_ROWS)
}

/// `titan_moe_epilogue_f32`: routed `(rows, k, hidden)` weighted by `weights` `(rows, k)` and tree-summed over k
/// (`expert_sum`'s order), plus the gated shared expert and the residual `x` when given; `None` past its limits.
#[cfg(feature = "cuda")]
fn moe_epilogue_fused(
    routed: &Tensor,
    weights: &Tensor,
    shared: Option<(&Tensor, &Tensor)>,
    x: Option<&Tensor>,
    out_dims: &[usize],
) -> Result<Option<Tensor>> {
    use candle_core::cuda::cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
    let (rows, k, hidden) = match routed.dims() {
        &[r, k, h] => (r, k, h),
        _ => return Ok(None),
    };
    if k > EPILOGUE_MAX_K || rows > EPILOGUE_MAX_ROWS || weights.dims() != [rows, k] {
        return Ok(None);
    }
    let Device::Cuda(dev) = routed.device() else {
        return Ok(None);
    };
    let c = |t: &Tensor| -> Result<Tensor> { t.to_dtype(DType::F32)?.contiguous() };
    let (routed, weights) = (c(routed)?, c(weights)?);
    let shared = shared.map(|(s, l)| Ok::<_, candle_core::Error>((c(s)?, c(l)?))).transpose()?;
    let x = x.map(c).transpose()?;
    let out = unsafe { dev.alloc::<f32>(rows * hidden)? };
    let stream = dev.cuda_stream();
    let ptr = |t: &Tensor| -> Result<u64> {
        let (st, l) = t.storage_and_layout();
        let candle_core::Storage::Cuda(cs) = &*st else {
            candle_core::bail!("titan fused: not on CUDA");
        };
        let (p, _g) = cs.as_cuda_slice::<f32>()?.device_ptr(&stream);
        Ok(p + (l.start_offset() * 4) as u64)
    };
    let (pr, pw) = (ptr(&routed)?, ptr(&weights)?);
    let (ps, pl) = match &shared {
        Some((s, l)) => (ptr(s)?, ptr(l)?),
        None => (0u64, 0u64),
    };
    let px = match &x {
        Some(x) => ptr(x)?,
        None => 0u64,
    };
    let po = out.device_ptr(&stream).0;
    let f = dev.get_or_load_custom_func("titan_moe_epilogue_f32", "titan_fused_oxide", TITAN_FUSED_PTX)?;
    let (h32, k32) = (hidden as u32, k as u32);
    let mut b = f.builder();
    b.arg(&pr).arg(&pw).arg(&ps).arg(&pl).arg(&px).arg(&po).arg(&h32).arg(&k32);
    let cfg = LaunchConfig { grid_dim: (hidden.div_ceil(256) as u32, rows as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(cfg) }.map_err(candle_core::Error::wrap)?;
    Ok(Some(Tensor::from((
        candle_core::Storage::Cuda(candle_core::cuda::CudaStorage::wrap_cuda_slice(out, dev.clone())),
        candle_core::Shape::from(out_dims),
    ))))
}

/// Free bytes on a CUDA device: unallocated device memory plus the stream-ordered pool's reserved, unused bytes.
pub(crate) fn device_free_bytes(dev: &Device) -> Option<usize> {
    #[cfg(feature = "cuda")]
    {
        let a = crate::utils::memory_usage::MemoryUsage.query_cuda_allocator(dev).ok()??;
        let slack = a.async_pool.map_or(0, |p| p.current.reserved.saturating_sub(p.current.used));
        Some(a.available + slack)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev;
        None
    }
}

/// The GDN prefill switches recurrence kernels below 64 rows (gdn::backend
/// RECURRENCE_CHUNK_THRESHOLD); every chunk stays at or above it so a chunk runs the same
/// sequential per-token warp kernel as the whole prompt.
const MIN_PREFILL_CHUNK: usize = 64;

/// `(start, len)` chunks of `c` tokens covering `0..l`; a tail shorter than `MIN_PREFILL_CHUNK` joins
/// the chunk before it.
fn prefill_chunk_bounds(l: usize, c: usize) -> Vec<(usize, usize)> {
    let mut bounds = (0..l).step_by(c).map(|s| (s, c.min(l - s))).collect::<Vec<_>>();
    if bounds.len() > 1 && bounds.last().is_some_and(|b| b.1 < MIN_PREFILL_CHUNK) {
        let (_, tail) = bounds.pop().expect("tail");
        bounds.last_mut().expect("chunk").1 += tail;
    }
    bounds
}

/// Rows from which `expert_sum` adds the top-k slices as a tree instead of calling `sum`: fast_sum gives
/// every output element its own block of top-k threads, ~2.5 ms per 512-token MoE layer.
const TREE_SUM_MIN_ROWS: usize = 64;

/// `p.sum(D::Minus2)` for weighted expert outputs `p` `(tokens, k, hidden)`: at `TREE_SUM_MIN_ROWS` rows and a
/// power-of-two k, the pairwise halving adds fast_sum's shared-memory tree does (`shr[t] += shr[t + s]` for
/// s = k/2, ..., 1), as whole-tensor adds; the same f32 sums in the same order.
fn expert_sum(p: &Tensor) -> Result<Tensor> {
    let (rows, k) = match p.dims() {
        &[rows, k, _] => (rows, k),
        _ => return p.sum(D::Minus2),
    };
    if rows < TREE_SUM_MIN_ROWS || !k.is_power_of_two() {
        return p.sum(D::Minus2);
    }
    let mut x = p.clone();
    let mut w = k;
    while w > 1 {
        w /= 2;
        x = (x.narrow(1, 0, w)? + x.narrow(1, w, w)?)?;
    }
    x.squeeze(1)
}

/// `TITAN_PREFILL_MOE_PIECE=<rows>` (default 512, 0 = off): a prompt chunk of more rows (a big chunk) runs its
/// MoE layers' down projections and expert sums in pieces of this many rows against one staged copy of the
/// experts (and the MTP block's experts piece by piece), so its MoE temporaries stay at the size of a
/// `TITAN_PREFILL_CHUNK` chunk while the expert copies are still amortised over the whole chunk.
/// Most rows a prompt chunk's MoE piece grows to (`TITAN_PREFILL_MOE_PIECE_MAX`) while VRAM allows: 512-row pieces
/// gave each of 256 experts ~16 of an MMQ tile's 128 rows (Qwen4-35B-A3B 30k prompt 16.4 -> 14.3 s at 2048).
const DEFAULT_MOE_PIECE_MAX: usize = 2048;
/// Device bytes a MoE piece takes per row (f32 routed outputs, their weighted copy, gate/up/act; 8 experts x 2048).
const MOE_PIECE_ROW_BYTES: usize = 192 << 10;
/// VRAM left free beside a grown piece's temporaries (attention, GDN and the next layer's workspaces).
const MOE_PIECE_MARGIN: usize = 512 << 20;

/// `prefill_moe_piece` doubled while the piece's temporaries fit in free VRAM, up to the chunk's rows and
/// `TITAN_PREFILL_MOE_PIECE_MAX`: a 108k-token prompt's KV left no room for 2048-row pieces.
fn moe_piece(dev: &Device, rows: usize) -> usize {
    static MAX: mistralrs_quant::titan_cfg::GenCell<usize> = mistralrs_quant::titan_cfg::GenCell::new();
    let max = *MAX.get_or_init(|| {
        mistralrs_quant::titan_cfg::var("TITAN_PREFILL_MOE_PIECE_MAX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(DEFAULT_MOE_PIECE_MAX)
    });
    let base = prefill_moe_piece();
    if base == 0 || rows <= base || max <= base {
        return base;
    }
    let free = device_free_bytes(dev).unwrap_or(0);
    let mut piece = base;
    while piece * 2 <= max && piece < rows && (piece * 2).min(rows) * MOE_PIECE_ROW_BYTES + MOE_PIECE_MARGIN <= free {
        piece *= 2;
    }
    piece
}

fn prefill_moe_piece() -> usize {
    static N: mistralrs_quant::titan_cfg::GenCell<usize> = mistralrs_quant::titan_cfg::GenCell::new();
    *N.get_or_init(|| mistralrs_quant::titan_cfg::var("TITAN_PREFILL_MOE_PIECE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512))
}

/// Rows from which a trunk prompt chunk runs fully resident (stock) experts as grouped MMQ instead of one indexed
/// matvec per (token, expert): ~45 ms per projection at 512 rows, about half of a qwen4exp prompt chunk.
const PREFILL_GROUPED_MIN_ROWS: usize = 128;

/// `TITAN_PREFILL_MOE_MMQ` (default on): `PREFILL_GROUPED_MIN_ROWS`; off keeps the indexed matvecs (bit-identical
/// to decode).
fn prefill_moe_mmq() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_PREFILL_MOE_MMQ", true))
}

/// Rows from which an MTP pass (a prompt chunk) runs its experts as grouped MMQ (`forward_grouped_stock`); drafts
/// only steer acceptance, so the MMQ rounding is free to differ from the indexed matvecs.
const MTP_GROUPED_MIN_ROWS: usize = 128;

/// Most rows an MTP catch-up pass takes through the flash-decode rows path (the row-exact matvec limit).
const MTP_CATCHUP_MAX_ROWS: usize = 8;
/// Query heads per KV head of the bitmap flash-prefill kernel (`flash_prefill_w8_sel`).
const FLASH_SEL_REP: usize = 8;

/// `TITAN_PREFILL_BIG_CHUNK=<tokens>` (a multiple of `TITAN_PREFILL_CHUNK`, default 2048; 0 = off): the bulk of a
/// chunked prompt pass runs in chunks this large, the last stretch still in `TITAN_PREFILL_CHUNK` chunks, so every
/// boundary, and the resume point saved at the last one, stays on the `TITAN_PREFILL_CHUNK` grid. Big chunks copy
/// the streamed experts once per 2048 tokens instead of per 512; `prefill_moe_piece` keeps their MoE temporaries
/// at the 512-row size. Passes ending past `TITAN_PREFILL_BIG_MAX_CTX` tokens (0 = no limit) keep small chunks.
fn prefill_big_chunk() -> usize {
    static N: mistralrs_quant::titan_cfg::GenCell<usize> = mistralrs_quant::titan_cfg::GenCell::new();
    *N.get_or_init(|| {
        let c = prefill_chunk_size();
        let b = mistralrs_quant::titan_cfg::var("TITAN_PREFILL_BIG_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(DEFAULT_BIG_CHUNK);
        if c == 0 || b <= c {
            0
        } else {
            b / c * c
        }
    })
}

const DEFAULT_BIG_CHUNK: usize = 2048;
const DEFAULT_BIG_MAX_CTX: usize = 0;

/// `TITAN_PREFILL_BIG_MAX_CTX`: see `prefill_big_chunk`.
fn prefill_big_max_ctx() -> usize {
    static N: mistralrs_quant::titan_cfg::GenCell<usize> = mistralrs_quant::titan_cfg::GenCell::new();
    *N.get_or_init(|| {
        mistralrs_quant::titan_cfg::var("TITAN_PREFILL_BIG_MAX_CTX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(DEFAULT_BIG_MAX_CTX)
    })
}

/// `prefill_chunk_bounds(l, c)` with its chunks before the last one merged into `big`-token chunks as far as
/// whole ones reach (`prefill_big_chunk`); the rest keeps `c`-token chunks.
fn prefill_grid_bounds(l: usize, c: usize, big: usize) -> Vec<(usize, usize)> {
    let small = prefill_chunk_bounds(l, c);
    if big <= c {
        return small;
    }
    let tail = small.last().map_or(0, |b| b.0);
    let mut bounds = Vec::new();
    let mut s = 0;
    while s + big <= tail {
        bounds.push((s, big));
        s += big;
    }
    bounds.extend(small.into_iter().filter(|b| b.0 >= s));
    bounds
}

/// `TITAN_PREFILL_SPLIT_AT=<pos>[,<pos>..]` (debug): a prompt pass from position 0 also splits at
/// each `pos` and restarts the chunk grid there, as a chain of prefix-cache resumes at those
/// positions runs it (the reference for comparing a resumed request with a cold one).
fn prefill_split_at() -> &'static [usize] {
    static S: mistralrs_quant::titan_cfg::GenCell<Vec<usize>> = mistralrs_quant::titan_cfg::GenCell::new();
    S.get_or_init(|| {
        let mut v: Vec<usize> = mistralrs_quant::titan_cfg::var("TITAN_PREFILL_SPLIT_AT")
            .unwrap_or_default()
            .split(',')
            .filter_map(|x| x.trim().parse().ok())
            .filter(|&x| x > 0)
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    })
}

/// The recurrent slot of a batch-1, unpaged prompt pass whose resume points the prefix cache keeps.
pub(crate) fn prefix_slot(ctx: &ModelForwardContext<'_>) -> Option<usize> {
    if ctx.is_paged()
        || !crate::prefix_cacher::hybrid_prefix_cache_on()
        || !matches!(ctx.recurrent_batch_kind(), Some(RecurrentBatchKind::Prefill))
    {
        return None;
    }
    match ctx.recurrent_metadata()?.state_indices_host()? {
        [slot] => Some(*slot as usize),
        _ => None,
    }
}

/// Host copy of the first `len` positions of a KV cache (`None` if it holds fewer).
pub(crate) fn kv_to_host(kv: &KvCache, len: usize) -> Result<Option<(Tensor, Tensor)>> {
    let KvCache::Normal { k, v } = kv else {
        return Ok(None);
    };
    let (Some(kd), Some(vd)) = (k.all_data(), v.all_data()) else {
        return Ok(None);
    };
    if len == 0 || k.current_seq_len() < len || v.current_seq_len() < len {
        return Ok(None);
    }
    // a split cache (TITAN_KV_SPILL): positions from `at` on come from its host part
    let at = k.host_split.as_ref().map_or(len, |h| h.at.min(len));
    let host = |t: &Tensor, extra: Option<Tensor>| -> Result<Tensor> {
        let d = t.narrow(2, 0, at)?.contiguous()?.to_device(&Device::Cpu)?;
        match extra {
            Some(e) if len > at => Tensor::cat(&[d, e.narrow(2, 0, len - at)?.contiguous()?], 2),
            _ => Ok(d),
        }
    };
    Ok(Some((host(kd, k.host_data()?)?, host(vd, v.host_data()?)?)))
}

/// A KV cache on `dev` holding the first `len` positions of a host copy, with room for `cap`.
pub(crate) fn kv_from_host(k: &Tensor, v: &Tensor, len: usize, cap: usize, max_seq_len: usize, dev: &Device) -> Result<KvCache> {
    // TITAN_KV_SPILL: a restored prefix within the base context goes to the GPU, a longer one to the host
    let host = crate::titan_hostkv::enabled() && (!crate::kv_cache::kv_spill() || cap > crate::kv_cache::cuda_kv_base());
    let dev = if dev.is_cuda() && host { &Device::Cpu } else { dev };
    let single = |t: &Tensor| -> Result<SingleCache> {
        let mut shape = t.dims().to_vec();
        shape[2] = cap;
        let buf = Tensor::zeros(shape, t.dtype(), dev)?;
        buf.slice_set(&t.narrow(2, 0, len)?.contiguous()?.to_device(dev)?, 2, 0)?;
        Ok(SingleCache {
            host_split: None,
            all_data: Some(buf),
            dim: 2,
            current_seq_len: len,
            capacity_seq_len: cap,
            max_seq_len,
        })
    };
    Ok(KvCache::Normal { k: single(k)?, v: single(v)? })
}

/// `forward_decode_rows`' row callback of a verification: the state after row 0 goes into the pool (where a
/// rejection of every draft leaves it) and the inputs of the later rows are kept for `GdnRollback::Replay`.
#[allow(clippy::too_many_arguments)]
fn keep_row_zero(
    pool: &mut RecurrentStatePool,
    indices: &Tensor,
    host: Option<&[u32]>,
    r: usize,
    n: usize,
    cache: &GdnLayerCache,
    inputs: DecodeRowInputs,
    rows: &mut Vec<DecodeRowInputs>,
) -> Result<()> {
    if n > 1 && r == 0 {
        pool.scatter_conv_state_with_host_indices(indices, host, &cache.conv_state)?;
        pool.scatter_recurrent_state_with_host_indices(indices, host, &cache.recurrent_state)?;
    } else if r > 0 {
        rows.push(inputs);
    }
    Ok(())
}

/// The batch's recurrent slot indices on a GDN layer's state pool device (a CPU-mapped layer keeps its pool in
/// host memory; the indices come on the main device).
fn pool_indices(indices: &Tensor, pool_device: &Device) -> Result<Tensor> {
    if indices.device().same_device(pool_device) {
        Ok(indices.clone())
    } else {
        indices.to_device(pool_device)
    }
}

/// The device's stream-ordered allocation pool around prompt chunks.
pub(crate) mod cuda_pool {
    use candle_core::{Device, Result};

    /// `TITAN_PREFILL_MEMLOG=1`: before every prompt chunk (enqueued, not synchronised), log the
    /// pool's used / reserved / peak bytes.
    #[allow(unused_variables)]
    pub(crate) fn between_chunks(dev: &Device, chunk: usize, start: usize) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(d) = dev {
            use candle_core::cuda_backend::cudarc::driver::sys;
            if !mistralrs_quant::titan_cfg::flag("TITAN_PREFILL_MEMLOG", false) {
                return Ok(());
            }
            let stream = d.cuda_stream();
            let ctx = stream.context();
            if !ctx.has_async_alloc() {
                return Ok(());
            }
            ctx.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let mut pool = std::ptr::null_mut();
            if unsafe { sys::cuDeviceGetMemPool(&mut pool, ctx.cu_device()) } != sys::CUresult::CUDA_SUCCESS {
                return Ok(());
            }
            let get = |attr| {
                let mut v = 0u64;
                unsafe { sys::cuMemPoolGetAttribute(pool, attr, (&mut v as *mut u64).cast()) };
                v >> 20
            };
            use sys::CUmemPool_attribute::*;
            tracing::info!(
                "titan prefill chunk {chunk} at {start}: pool used {} MiB, reserved {} MiB, used peak {} MiB, reserved peak {} MiB",
                get(CU_MEMPOOL_ATTR_USED_MEM_CURRENT),
                get(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT),
                get(CU_MEMPOOL_ATTR_USED_MEM_HIGH),
                get(CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)
            );
        }
        Ok(())
    }
}

/// `TITAN_TIERED_LOOKAHEAD=N`: predict the next N layers' routing during decode (P1 prefetch), 0 = off.
fn lookahead_depth() -> usize {
    static D: mistralrs_quant::titan_cfg::GenCell<usize> = mistralrs_quant::titan_cfg::GenCell::new();
    *D.get_or_init(|| {
        mistralrs_quant::titan_cfg::var("TITAN_TIERED_LOOKAHEAD").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0).min(4)
    })
}

/// `TITAN_DECODE_RESERVE_MIB` in bytes (see `DEFAULT_DECODE_RESERVE_MIB`).
fn decode_reserve() -> usize {
    mistralrs_quant::titan_cfg::var("TITAN_DECODE_RESERVE_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(DEFAULT_DECODE_RESERVE_MIB) << 20
}

/// `TITAN_MTP_PROF=1`: device-synchronised phase timings of decode / verification forwards, logged
/// with the MTP stats (the syncs slow everything down; for relative costs only).
fn mtp_prof_on() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_MTP_PROF", false))
}


/// Per-step wall accounting for `TITAN_STEP_PROF=1` (see `forward_inner`).
static STEP_PROF: std::sync::Mutex<Vec<(&'static str, std::time::Duration, u64)>> =
    std::sync::Mutex::new(Vec::new());

fn step_prof_add(tag: &'static str, d: std::time::Duration) {
    if let Ok(mut p) = STEP_PROF.lock() {
        match p.iter_mut().find(|e| e.0 == tag) {
            Some(e) => {
                e.1 += d;
                e.2 += 1;
            }
            None => p.push((tag, d, 1)),
        }
    }
}

fn step_prof_report() {
    static STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n % 64 != 0 {
        return;
    }
    if let Ok(mut p) = STEP_PROF.lock() {
        let mut line = String::new();
        for (tag, d, c) in p.iter() {
            if *c > 0 {
                line.push_str(&format!("{}={:.2}ms/step ", tag, d.as_secs_f64() * 1000.0 / *c as f64));
            }
        }
        tracing::info!("titan step prof (last {} steps, avg): {}", n, line.trim());
        for e in p.iter_mut() {
            e.1 = std::time::Duration::ZERO;
            e.2 = 0;
        }
    }
}

/// `TITAN_MTP_PROF=wall`: no syncs; wall time inside forward (`in.*`) and between forwards (`gap.*`,
/// sampling, verification, drafting and the engine loop), keyed by the forward's row count.
fn mtp_prof_wall() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::var("TITAN_MTP_PROF").is_ok_and(|v| v == "wall"))
}

static LAST_EXIT: Mutex<Option<std::time::Instant>> = Mutex::new(None);

fn prof_add(name: &'static str, d: std::time::Duration) {
    let mut p = PROF.lock().unwrap();
    match p.iter_mut().find(|e| e.0 == name) {
        Some(e) => {
            e.1 += d;
            e.2 += 1;
        }
        None => p.push((name, d, 1)),
    }
}

fn prof_wall_enter(rows: usize) -> Option<std::time::Instant> {
    if !mtp_prof_wall() {
        return None;
    }
    let now = std::time::Instant::now();
    if let Some(last) = LAST_EXIT.lock().unwrap().take() {
        let gap = now - last;
        if gap < std::time::Duration::from_millis(500) {
            prof_add(["gap.0", "gap.1", "gap.2", "gap.3", "gap.4", "gap.5", "gap.6", "gap.7", "gap.8"][rows.min(8)], gap);
        }
    }
    Some(now)
}

fn prof_wall_exit(rows: usize, t: Option<std::time::Instant>) {
    if let Some(t) = t {
        prof_add(["in.0", "in.1", "in.2", "in.3", "in.4", "in.5", "in.6", "in.7", "in.8"][rows.min(8)], t.elapsed());
        *LAST_EXIT.lock().unwrap() = Some(std::time::Instant::now());
    }
}

static PROF: Mutex<Vec<(&'static str, std::time::Duration, u64)>> = Mutex::new(Vec::new());

/// Add the time since `*t` to phase `name` (after a device sync) and restart `*t`.
fn prof(name: &'static str, dev: &Device, t: &mut std::time::Instant) {
    if !mtp_prof_on() {
        return;
    }
    let _ = dev.synchronize();
    let d = t.elapsed();
    let mut p = PROF.lock().unwrap();
    match p.iter_mut().find(|e| e.0 == name) {
        Some(e) => {
            e.1 += d;
            e.2 += 1;
        }
        None => p.push((name, d, 1)),
    }
    *t = std::time::Instant::now();
}

fn prof_report() -> String {
    let p = PROF.lock().unwrap();
    p.iter()
        .map(|(n, d, c)| format!("{n} {:.2}ms x{c}", d.as_secs_f64() * 1e3 / *c as f64))
        .collect::<Vec<_>>()
        .join(", ")
}

const VERIFY_NAMES: [&str; 9] = ["v0", "verify1", "verify2", "verify3", "verify4", "verify5", "verify6", "verify7", "verify8"];

/// Rows the PTQ1_0 mat-vec runs in one launch with each row bit-identical to its single-row result.
const PTQ1_0_ROWS: usize = 4;

/// `TITAN_MTP_VERIFY=rowwise`: debug, run every verification op (but the routed experts) per row
/// through the plain decode path instead of the row-exact batched kernels.
fn mtp_verify_rowwise() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::var("TITAN_MTP_VERIFY").is_ok_and(|v| v == "rowwise"))
}

/// `w @ x` for the rows of a verification, each row bit-identical to the decode step's matmul:
/// the batch-1 MMVQ reduction for all rows in one launch (`mistralrs_quant::mmvq_rows`), or one
/// plain forward per row where that kernel does not apply (e.g. F32 weights through cuBLAS).
/// `TITAN_DENSE_BF16_MATVEC` (default on): run a quantized decode-row matvec with
/// bf16 activations even when the residual stream is f32. Profiled on this card
/// with a Q3_K_M 27B: the f32-activation mmvq kernel costs ~107us per call where
/// its bf16 twin costs ~24us, and 48 of 64 layers here keep an f32 residual (the
/// GDN mixer returns f32). The residual add and the norms stay f32; only the
/// matvec input is narrowed. `=0` restores the old path.
/// Rows per block of the prompt FFN's gating (`DenseFfn::forward`).
/// `TITAN_ADD_NORM` (default on): the decode trunk's residual adds and the RMSNorms after them as `titan_add_rmsnorm`.
#[cfg(feature = "cuda")]
fn add_norm_on() -> bool {
    mistralrs_quant::titan_cfg::flag("TITAN_ADD_NORM", true)
}

/// `(y + r, rmsnorm(y + r))` as one `titan_add_rmsnorm_{bf16,f32}y` launch, bit-identical to
/// `(y.to_dtype(F32) + r, norm.forward(..))`; the norm's bf16 narrowing, written by the same kernel, is registered
/// for `narrow_matvec`. `TITAN_ADD_NORM_CHECK=1` compares against the separate ops.
#[cfg(feature = "cuda")]
fn add_rmsnorm(y: &Tensor, r: &Tensor, norm: &QRmsNorm) -> Result<(Tensor, Tensor)> {
    use candle_core::cuda::cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
    let Device::Cuda(dev) = r.device() else {
        candle_core::bail!("titan add-norm: not on CUDA");
    };
    if r.dtype() != DType::F32 || y.shape() != r.shape() || !matches!(y.dtype(), DType::BF16 | DType::F32) {
        let s = (y.to_dtype(r.dtype())? + r)?;
        let n = norm.forward(&s)?;
        return Ok((s, n));
    }
    let (y, r) = (y.contiguous()?, r.contiguous()?);
    let w = norm.weight().to_dtype(DType::F32)?.contiguous()?;
    let ncols = r.dim(D::Minus1)?;
    let rows = r.elem_count() / ncols;
    let n = r.elem_count();
    let sum = unsafe { dev.alloc::<f32>(n)? };
    let out = unsafe { dev.alloc::<f32>(n)? };
    let outb = unsafe { dev.alloc::<half::bf16>(n)? };
    let stream = dev.cuda_stream();
    let ptr = |t: &Tensor| -> Result<u64> {
        let (st, l) = t.storage_and_layout();
        let candle_core::Storage::Cuda(cs) = &*st else {
            candle_core::bail!("titan add-norm: not on CUDA");
        };
        let es = t.dtype().size_in_bytes() as u64;
        let p = match t.dtype() {
            DType::BF16 => cs.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0,
            _ => cs.as_cuda_slice::<f32>()?.device_ptr(&stream).0,
        };
        Ok(p + l.start_offset() as u64 * es)
    };
    let (py, pr, pw) = (ptr(&y)?, ptr(&r)?, ptr(&w)?);
    let (ps, po, pb) = (sum.device_ptr(&stream).0, out.device_ptr(&stream).0, outb.device_ptr(&stream).0);
    let name = if y.dtype() == DType::BF16 { "titan_add_rmsnorm_bf16y" } else { "titan_add_rmsnorm_f32y" };
    let f = dev.get_or_load_custom_func(name, "titan_fused_oxide", TITAN_FUSED_PTX)?;
    let block = if ncols < 1024 { 32i32 } else { 1024 };
    let (nc, eps) = (ncols as i32, norm.eps() as f32);
    let mut b = f.builder();
    b.arg(&py).arg(&pr).arg(&pw).arg(&ps).arg(&po).arg(&pb).arg(&nc).arg(&block).arg(&eps);
    let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (block as u32, 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(cfg) }.map_err(candle_core::Error::wrap)?;
    let wrap = |s: candle_core::cuda::CudaStorage| Tensor::from((candle_core::Storage::Cuda(s), r.shape().clone()));
    let sum = wrap(candle_core::cuda::CudaStorage::wrap_cuda_slice(sum, dev.clone()));
    let out = wrap(candle_core::cuda::CudaStorage::wrap_cuda_slice(out, dev.clone()));
    let outb = wrap(candle_core::cuda::CudaStorage::wrap_cuda_slice(outb, dev.clone()));
    if mistralrs_quant::titan_cfg::flag("TITAN_ADD_NORM_CHECK", false) {
        let s2 = (y.to_dtype(DType::F32)? + &r)?;
        let n2 = norm.forward(&s2)?;
        let b2 = n2.to_dtype(DType::BF16)?;
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            Ok(t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?.iter().map(|v| v.to_bits()).collect())
        };
        let d = |a: &Tensor, b: &Tensor| -> Result<usize> { Ok(bits(a)?.iter().zip(bits(b)?).filter(|(x, y)| **x != *y).count()) };
        let (ds, dn, db) = (d(&sum, &s2)?, d(&out, &n2)?, d(&outb, &b2)?);
        if ds + dn + db > 0 {
            tracing::warn!("titan add-norm check: sum {ds}, norm {dn}, bf16 {db} of {n} differ");
        }
    }
    remember_narrowed(&out, outb);
    Ok((sum, out))
}

/// `TITAN_GLU_FUSE` (default on): a dense decode FFN's SwiGLU as one `titan_glu_silu_bf16` launch.
#[cfg(feature = "cuda")]
fn glu_fuse() -> bool {
    mistralrs_quant::titan_cfg::flag("TITAN_GLU_FUSE", true)
}

/// `titan_glu_silu_bf16`: bf16(silu(g) * u) of two contiguous-able bf16 tensors of one shape, bit-identical to
/// widening both, `mul_and_act(.., Silu)` in f32 and narrowing the result (see the kernel).
#[cfg(feature = "cuda")]
fn titan_glu_silu_bf16(g: &Tensor, u: &Tensor) -> Result<Tensor> {
    use candle_core::cuda::cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
    let Device::Cuda(dev) = g.device() else {
        candle_core::bail!("titan glu: not on CUDA");
    };
    if g.shape() != u.shape() {
        candle_core::bail!("titan glu: gate {:?} vs up {:?}", g.dims(), u.dims());
    }
    let (g, u) = (g.contiguous()?, u.contiguous()?);
    let n = g.elem_count();
    let out = unsafe { dev.alloc::<half::bf16>(n)? };
    let stream = dev.cuda_stream();
    let ptr = |t: &Tensor| -> Result<u64> {
        let (st, l) = t.storage_and_layout();
        let candle_core::Storage::Cuda(cs) = &*st else {
            candle_core::bail!("titan glu: not on CUDA");
        };
        let (p, _g) = cs.as_cuda_slice::<half::bf16>()?.device_ptr(&stream);
        Ok(p + (l.start_offset() * 2) as u64)
    };
    let (pg, pu) = (ptr(&g)?, ptr(&u)?);
    let po = out.device_ptr(&stream).0;
    let f = dev.get_or_load_custom_func("titan_glu_silu_bf16", "titan_fused_oxide", TITAN_FUSED_PTX)?;
    let n32 = n as u32;
    let mut b = f.builder();
    b.arg(&pg).arg(&pu).arg(&po).arg(&n32);
    let cfg = LaunchConfig { grid_dim: (n.div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(cfg) }.map_err(candle_core::Error::wrap)?;
    Ok(Tensor::from((
        candle_core::Storage::Cuda(candle_core::cuda::CudaStorage::wrap_cuda_slice(out, dev.clone())),
        g.shape().clone(),
    )))
}

const FFN_GATE_ROWS: usize = 128;

/// Most rows (a batch's verifications) `lin_rows_as` takes through MMQ, `MAX_ROWS` per launch.
const VERIFY_MMQ_MAX_ROWS: usize = 64;

/// Verification rows through MMQ (`TITAN_VERIFY_MMQ`, default on): one x8 tile up to 8 rows, so a row's result does
/// not depend on how many rows share the launch, and 8 rows cost ~1.5x one where the rows kernels cost ~5x.
fn verify_mmq() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_VERIFY_MMQ", true))
}

/// `TITAN_VERIFY_MMQ_WIDE=1`: verification rows in one MMQ launch (each weight read once) instead of x8 tiles; rows
/// then round as a wider tile does, so they are no longer bit-identical to their decode steps.
/// `TITAN_VERIFY_KROWS=1`: wide verification runs the K-quant / Q8_0 weights on the rows kernels (`mmvq_rows`).
fn verify_krows() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_VERIFY_KROWS", false))
}

fn verify_mmq_wide() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| mistralrs_quant::titan_cfg::flag("TITAN_VERIFY_MMQ_WIDE", false))
}

/// A KV cache split between the GPU and host RAM (`TITAN_KV_SPILL`) attends without per-key selection.
fn qsa_unsupported() -> bool {
    crate::titan_hostkv::enabled() && crate::kv_cache::kv_spill()
}

/// bf16 narrowings of f32 tensors computed alongside them (`add_rmsnorm` writes the norm and its narrowing in one
/// kernel), by tensor id: `narrow_matvec` of such a tensor returns the stored copy instead of casting again. Ids are
/// unique per tensor, so a hit is always the narrowing of that very tensor.
static NARROWED: std::sync::Mutex<std::collections::VecDeque<(candle_core::TensorId, Tensor)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Drops the stored narrowings: they outlive the model that made them, and their buffers pin a pool chunk after unload.
pub(crate) fn release_narrowed() {
    NARROWED.lock().unwrap().clear();
}

fn remember_narrowed(x: &Tensor, b: Tensor) {
    let mut q = NARROWED.lock().unwrap();
    if q.len() >= 4 {
        q.pop_front();
    }
    q.push_back((x.id(), b));
}

/// `x.to_dtype(dt)`, taking the stored bf16 narrowing of `x` when one exists (`remember_narrowed`: written by the
/// kernel that produced `x`, with the same cvt.rn the cast uses).
fn to_dtype_narrowed(x: &Tensor, dt: DType) -> Result<Tensor> {
    if dt == DType::BF16 && x.dtype() == DType::F32 {
        if let Some((_, b)) = NARROWED.lock().unwrap().iter().find(|(id, _)| *id == x.id()) {
            return Ok(b.clone());
        }
    }
    x.to_dtype(dt)
}

fn narrow_matvec(x: &Tensor) -> Option<Tensor> {
    if !mistralrs_quant::titan_cfg::flag("TITAN_DENSE_BF16_MATVEC", true) {
        return None;
    }
    if x.dtype() == DType::F32 {
        if let Some((_, b)) = NARROWED.lock().unwrap().iter().find(|(id, _)| *id == x.id()) {
            return Some(b.clone());
        }
    }
    if x.dtype() == DType::F32 && x.device().is_cuda() {
        x.to_dtype(DType::BF16).ok()
    } else {
        None
    }
}

type LinRows = fn(&Arc<dyn QuantMethod>, &Tensor) -> Result<Tensor>;

fn lin_rows(w: &Arc<dyn QuantMethod>, x: &Tensor) -> Result<Tensor> {
    lin_rows_as(w, x, true)
}

/// `lin_rows` for rows that are each a sequence's lone decode step (a batch of one-token decodes): F32 rows are
/// not narrowed to BF16, so each equals `w.forward` of it alone as `lin_rows` of one row does.
fn lin_rows_decode(w: &Arc<dyn QuantMethod>, x: &Tensor) -> Result<Tensor> {
    lin_rows_as(w, x, false)
}

/// `lin_rows_as` of several weights over the same rows: the BF16 cast and the Q8_1 quantization of the rows run once
/// for all of them, each product the one `lin_rows_as` gives that weight alone.
fn lin_rows_shared(ws: &[&Arc<dyn QuantMethod>], x: &Tensor, narrow: bool) -> Result<Vec<Tensor>> {
    if narrow && verify_mmq_wide() && x.elem_count() / x.dim(D::Minus1)? > 1 {
        return ws.iter().map(|w| lin_rows_as(w, x, narrow)).collect();
    }
    #[cfg(feature = "cuda")]
    if narrow && verify_mmq() {
        if let Some(ys) = lin_rows_mmq_shared(ws, x)? {
            return Ok(ys);
        }
    }
    match lin_rows_q8(ws, x, narrow)? {
        Some(ys) => Ok(ys),
        None => ws.iter().map(|w| lin_rows_as(w, x, narrow)).collect(),
    }
}

/// `lin_rows_as`'s MMQ products of several weights, each dtype's weights sharing one quantization of the rows per
/// launch of at most `MAX_ROWS`; `None` when a weight or the row count is outside MMQ.
#[cfg(feature = "cuda")]
fn lin_rows_mmq_shared(ws: &[&Arc<dyn QuantMethod>], x: &Tensor) -> Result<Option<Vec<Tensor>>> {
    let k = x.dim(D::Minus1)?;
    let rows = x.elem_count() / k;
    if rows <= 1 || rows > VERIFY_MMQ_MAX_ROWS {
        return Ok(None);
    }
    let Some(qs) = ws
        .iter()
        .map(|w| {
            w.get_qtensor()
                .filter(|q| !w.has_bias() && q.device().is_cuda() && mistralrs_quant::supports_mmq(q.dtype()))
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let xn = narrow_matvec(x).unwrap_or_else(|| x.clone()).reshape((rows, k))?;
    let mut parts: Vec<Vec<Tensor>> = vec![Vec::new(); qs.len()];
    let tile = if verify_mmq_wide() { rows } else { mistralrs_quant::mmvq_rows::MAX_ROWS };
    for r0 in (0..rows).step_by(tile) {
        let xc = xn.narrow(0, r0, tile.min(rows - r0))?;
        let mut done = vec![false; qs.len()];
        for i in 0..qs.len() {
            if done[i] {
                continue;
            }
            let group: Vec<usize> = (i..qs.len()).filter(|&j| !done[j] && qs[j].dtype() == qs[i].dtype()).collect();
            let ys = mistralrs_quant::mmq_plain_shared(&group.iter().map(|&j| &*qs[j]).collect::<Vec<_>>(), &xc)?;
            for (j, y) in group.into_iter().zip(ys) {
                done[j] = true;
                parts[j].push(y);
            }
        }
    }
    parts
        .into_iter()
        .map(|p| {
            let mut dims = x.dims().to_vec();
            *dims.last_mut().unwrap() = p[0].dim(D::Minus1)?;
            Tensor::cat(&p, 0)?.reshape(dims)?.to_dtype(x.dtype())
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

/// The rows-kernel products of `lin_rows_shared`, `None` when a weight or the row count is outside them.
fn lin_rows_q8(ws: &[&Arc<dyn QuantMethod>], x: &Tensor, narrow: bool) -> Result<Option<Vec<Tensor>>> {
    #[cfg(feature = "cuda")]
    {
        let k = x.dim(D::Minus1)?;
        let rows = x.elem_count() / k;
        let qs: Option<Vec<_>> = ws
            .iter()
            .map(|w| {
                w.get_qtensor().filter(|q| {
                    !w.has_bias() && rows_kernel_format(q.dtype()) && mistralrs_quant::mmvq_rows::supports(q, x)
                })
            })
            .collect();
        if let (true, Some(qs)) = (rows > 1 && rows <= mistralrs_quant::mmvq_rows::MAX_ROWS && !(narrow && verify_mmq()), qs) {
            let narrowed = narrow_matvec(x).filter(|_| narrow);
            let q8 = mistralrs_quant::mmvq_rows::quantize_rows(narrowed.as_ref().unwrap_or(x))?;
            return qs
                .iter()
                .map(|q| {
                    let y = mistralrs_quant::mmvq_rows::plain_rows_q8(q, &q8)?;
                    if narrowed.is_some() { y.to_dtype(x.dtype()) } else { Ok(y) }
                })
                .collect::<Result<Vec<_>>>()
                .map(Some);
        }
    }
    Ok(None)
}

/// Each `[b, n, k]` row through `w.forward` alone, as its own one-token decode step: the rows kernels where they
/// cover the weights (per row the same product), otherwise one call per row.
fn lin_rows_lone(ws: &[&Arc<dyn QuantMethod>], x: &Tensor) -> Result<Vec<Tensor>> {
    if let Some(ys) = lin_rows_q8(ws, x, false)? {
        return Ok(ys);
    }
    let (b, n, _) = x.dims3()?;
    ws.iter()
        .map(|w| {
            let ys = (0..b)
                .flat_map(|i| (0..n).map(move |r| (i, r)))
                .map(|(i, r)| w.forward(&x.narrow(0, i, 1)?.narrow(1, r, 1)?))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&ys, 1)?.reshape((b, n, ()))
        })
        .collect()
}

fn lin_rows_many(ws: &[&Arc<dyn QuantMethod>], x: &Tensor) -> Result<Vec<Tensor>> {
    lin_rows_shared(ws, x, true)
}

fn lin_rows_many_decode(ws: &[&Arc<dyn QuantMethod>], x: &Tensor) -> Result<Vec<Tensor>> {
    lin_rows_shared(ws, x, false)
}

/// The GDN matmuls of a verification (`lin_rows`), and of a batch of one-token decodes (`lin_rows_decode`).
static VERIFY_MATMULS: DecodeMatmuls = DecodeMatmuls { lin: lin_rows, many: lin_rows_many, lone: lin_rows_lone };
static DECODE_MATMULS: DecodeMatmuls =
    DecodeMatmuls { lin: lin_rows_decode, many: lin_rows_many_decode, lone: lin_rows_lone };

/// Weight formats the rows kernels cover.
#[cfg(feature = "cuda")]
fn rows_kernel_format(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
    )
}

fn lin_rows_as(w: &Arc<dyn QuantMethod>, x: &Tensor, narrow: bool) -> Result<Tensor> {
    let k = x.dim(D::Minus1)?;
    let rows = x.elem_count() / k;
    if rows == 1 {
        // A single decode row for Q3_K goes through our own cuda-oxide rows kernel instead of the
        // nvcc twin. The rows kernel is gated bit-identical to nvcc's batch-1
        // `mmvq_gguf_*_plain_cuda1`, and it is the copy we can rebuild and tune here (the nvcc twin
        // runs Q3_K at ~370 GB/s against ~660 for Q4_K).
        // One decision for one knob: `titan_cfg::q3k_rows_enabled` (explicit TITAN_Q3K_ROWS wins,
        // else the measured route row for this device). This site used to default it off while
        // fast_mmvq defaulted it on; the 2026-10-27 A/B measured +0..3% (within noise at 1k keys,
        // +3% at 8.2k), so the row says on and both sites now agree.
        #[cfg(feature = "cuda")]
        if mistralrs_quant::titan_cfg::q3k_rows_enabled(&x.device()) {
            if let Some(q) = w.get_qtensor() {
                if q.dtype() == GgmlDType::Q3K && !w.has_bias() && mistralrs_quant::mmvq_rows::supports(&q, x) {
                    if let Some(xn) = narrow_matvec(x) {
                        return mistralrs_quant::mmvq_rows::plain_rows(&q, &xn)?.to_dtype(x.dtype());
                    }
                    return mistralrs_quant::mmvq_rows::plain_rows(&q, x);
                }
            }
        }
        return w.forward(x);
    }
    if rows <= PTQ1_0_ROWS && w.get_qtensor().is_some_and(|q| q.dtype() == GgmlDType::PTQ1_0) {
        return w.forward(x);
    }
    if narrow && verify_mmq_wide() {
        // the batched kernels, each weight read once for all rows; bf16 rows reach the IQ formats' direct mmvq
        let xn = narrow_matvec(x).unwrap_or_else(|| x.clone());
        #[cfg(feature = "cuda")]
        if verify_krows() && rows <= mistralrs_quant::mmvq_rows::MAX_ROWS && !w.has_bias() {
            if let Some(q) = w.get_qtensor().filter(|q| mistralrs_quant::mmvq_rows::supports(q, &xn)) {
                return mistralrs_quant::mmvq_rows::plain_rows(&q, &xn)?.to_dtype(x.dtype());
            }
        }
        return w.forward(&xn)?.to_dtype(x.dtype());
    }
    #[cfg(feature = "cuda")]
    if narrow && rows <= VERIFY_MMQ_MAX_ROWS && verify_mmq() && !w.has_bias() {
        if let Some(q) = w.get_qtensor().filter(|q| q.device().is_cuda() && mistralrs_quant::supports_mmq(q.dtype())) {
            let xn = narrow_matvec(x).unwrap_or_else(|| x.clone()).reshape((rows, k))?;
            // launches of at most one x8 tile: a wider one picks a wider tile, whose rows round differently
            let tile = if verify_mmq_wide() { rows } else { mistralrs_quant::mmvq_rows::MAX_ROWS };
            let ys = (0..rows)
                .step_by(tile)
                .map(|r0| mistralrs_quant::mmq_plain(&q, &xn.narrow(0, r0, tile.min(rows - r0))?))
                .collect::<Result<Vec<_>>>()?;
            let mut dims = x.dims().to_vec();
            *dims.last_mut().unwrap() = ys[0].dim(D::Minus1)?;
            return Tensor::cat(&ys, 0)?.reshape(dims)?.to_dtype(x.dtype());
        }
    }
    #[cfg(feature = "cuda")]
    if rows <= mistralrs_quant::mmvq_rows::MAX_ROWS && !w.has_bias() {
        if let Some(q) = w.get_qtensor() {
            if matches!(
                q.dtype(),
                GgmlDType::Q4_0
                    | GgmlDType::Q4_1
                    | GgmlDType::Q5_0
                    | GgmlDType::Q5_1
                    | GgmlDType::Q8_0
                    | GgmlDType::Q2K
                    | GgmlDType::Q3K
                    | GgmlDType::Q4K
                    | GgmlDType::Q5K
                    | GgmlDType::Q6K
            ) && mistralrs_quant::mmvq_rows::supports(&q, x)
            {
                if let Some(xn) = narrow_matvec(x).filter(|_| narrow) {
                    return mistralrs_quant::mmvq_rows::plain_rows(&q, &xn)?.to_dtype(x.dtype());
                }
                return mistralrs_quant::mmvq_rows::plain_rows(&q, x);
            }
        }
    }
    let mut out_dims = x.dims().to_vec();
    let x = x.reshape((1, rows, k))?;
    let outs = (0..rows)
        .map(|r| w.forward(&x.narrow(1, r, 1)?))
        .collect::<Result<Vec<_>>>()?;
    let out = Tensor::cat(&outs, 1)?;
    *out_dims.last_mut().unwrap() = out.dim(D::Minus1)?;
    out.reshape(out_dims)
}

/// `TITAN_MTP_ROWWISE_EXPERTS=1`: debug, run the routed experts of a verification one row at a time.
fn mtp_rowwise_experts() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| {
        mistralrs_quant::titan_cfg::flag("TITAN_MTP_ROWWISE_EXPERTS", false)
    })
}

/// llama.cpp `graph_mtp` (qwen35moe.cpp): `eh_proj([enorm(embed(x_p)); hnorm(h_{p-1})])` feeds one
/// full-attention MoE block with its own KV cache at the token positions; `head_norm` then the
/// trunk's LM head give the draft logits, and the head-normed hidden seeds the next draft step.
struct MtpBlock {
    /// `nextn.embed_tokens`: the head's own (unrotated) token embedding, else the trunk's
    embed: Option<QEmbedding>,
    eh_proj: Arc<dyn QuantMethod>,
    enorm: QRmsNorm,
    hnorm: QRmsNorm,
    attn_norm: QRmsNorm,
    attn: FullAttention,
    post_attention_norm: QRmsNorm,
    ffn: Ffn,
    head_norm: QRmsNorm,
    n_draft: usize,
    /// qwen4exp: the block runs on the trunk's hyper-connection streams
    hc: Option<MtpHc>,
}

/// qwen4exp MTP (llama.cpp qwen4exp graph_mtp): `[enorm(e) ; hnorm(h)_s] -> eh_proj` per stream, the layer's
/// attention and FFN between their stream mixers, the head mixer before the LM head; the next draft step reads the
/// block's streams as its `h`.
struct MtpHc {
    /// `(hc * e)` grouped RMS weight over the trunk streams
    hnorm: Tensor,
    attn: q4x::HcMix,
    ffn: q4x::HcMix,
    head: q4x::HcMix,
    hc: usize,
    eps: f64,
}

/// Speculation state shared with `speculative::unpaged` (the verifier rolls the trunk back through it).
pub(crate) struct SpecState {
    /// Final-normed trunk hidden rows of the last forward: (first position, `(rows, hidden)` F32).
    last: Option<(usize, Tensor)>,
    /// Trunk hidden at `pending.0`, needed as `h_{p-1}` for the next MTP row (after a prefill).
    pending: Option<(usize, Tensor)>,
    /// MTP KV cache and how many leading positions of it hold verified rows.
    mtp_kv: Option<KvCache>,
    mtp_len: usize,
    mtp_valid: bool,
    /// Recurrent states after each row but the last of the running verification.
    verify: Option<VerifyRecord>,
    stats: MtpStats,
    /// Context lookup tokens the next draft may add after MTP's, adapted to how many were accepted.
    lookup_budget: usize,
    /// The running verification's draft: (MTP tokens, lookup tokens after them).
    lookup_drafted: Option<(usize, usize)>,
    /// Recurrent slot of the sequence the fields above belong to (`None`: not claimed yet).
    owner: Option<usize>,
    /// The other running sequences' states, by recurrent slot.
    parked: HashMap<usize, SpecState>,
}

impl SpecState {
    fn new() -> Self {
        Self {
            last: None,
            pending: None,
            mtp_kv: None,
            mtp_len: 0,
            mtp_valid: false,
            verify: None,
            stats: MtpStats::default(),
            lookup_budget: LOOKUP_BUDGET_START,
            lookup_drafted: None,
            owner: None,
            parked: HashMap::new(),
        }
    }

    /// Make the fields those of the sequence in recurrent `slot`, parking the current owner's; the stats are
    /// the model's and stay.
    fn switch_to(&mut self, slot: usize) {
        match self.owner {
            Some(o) if o == slot => return,
            None => {
                self.owner = Some(slot);
                return;
            }
            Some(_) => {}
        }
        let mut next = self.parked.remove(&slot).unwrap_or_else(SpecState::new);
        next.owner = Some(slot);
        std::mem::swap(&mut next.stats, &mut self.stats);
        next.parked = std::mem::take(&mut self.parked);
        let prev = std::mem::replace(self, next);
        if let Some(o) = prev.owner {
            self.parked.insert(o, prev);
        }
    }
}

/// Context lookup tokens a sequence's first lookup draft may add, and the most it grows to (each fully accepted
/// lookup draft doubles the budget, a rejection cuts it to one past the accepted part).
const LOOKUP_BUDGET_START: usize = 2;
const LOOKUP_BUDGET_MAX: usize = 7;

/// Rows of a one-sequence verification whose GDN states are copied for the rollback (~150 MiB per row); longer
/// ones replay the kept rows instead.
const SNAPSHOT_MAX_ROWS: usize = 2;

struct VerifyRecord {
    start: usize,
    rows: usize,
    slot: usize,
    gdn: GdnRollback,
}

/// How a verification's GDN layers return to the state after its last kept row.
enum GdnRollback {
    /// per GDN layer: (layer, [(conv_state, recurrent_state) after row r] for r < rows - 1)
    States(Vec<(usize, Vec<(Tensor, Tensor)>)>),
    /// The pool holds the state after row 0. Per GDN layer: (layer, its state update, the inputs of rows 1..):
    /// the kept ones are replayed onto it, so no copy of the states (~150 MiB per sequence) is ever made.
    Replay(Vec<(usize, GdnStateStep, Vec<DecodeRowInputs>)>),
}

#[derive(Default)]
struct MtpStats {
    steps: u64,
    drafted: u64,
    accepted: u64,
    /// accepted[i]: steps whose draft i+1 was accepted
    by_pos: [u64; 8],
    draft_time: std::time::Duration,
}

/// A small dense tensor (norms, BF16 routers) dequantized to F32 on the host, then moved to `device`.
fn host_f32<R: std::io::Seek + std::io::Read>(
    ct: &mut Content<'_, R>,
    name: &str,
    device: &Device,
) -> Result<Tensor> {
    ct.tensor(name, &Device::Cpu)?
        .dequantize(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .to_device(device)
}

#[allow(clippy::too_many_arguments)]
fn load_full_attention<R: std::io::Seek + std::io::Read>(
    ct: &mut Content<'_, R>,
    prism: &Prism,
    prefix: &str,
    device: &Device,
    rotary: Arc<RotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    (head_count, head_count_kv, head_dim): (usize, usize, usize),
    rms_norm_eps: f32,
    dtype: DType,
) -> Result<FullAttention> {
    Ok(FullAttention {
        wq: prism.load_linear(ct, &format!("{prefix}.attn_q.weight"), device)?,
        wk: prism.load_linear(ct, &format!("{prefix}.attn_k.weight"), device)?,
        wv: prism.load_linear(ct, &format!("{prefix}.attn_v.weight"), device)?,
        wo: prism.load_linear(ct, &format!("{prefix}.attn_output.weight"), device)?,
        q_norm: QRmsNorm::new(
            ct.tensor(&format!("{prefix}.attn_q_norm.weight"), device)?,
            rms_norm_eps,
        )?,
        k_norm: QRmsNorm::new(
            ct.tensor(&format!("{prefix}.attn_k_norm.weight"), device)?,
            rms_norm_eps,
        )?,
        n_head: head_count,
        n_kv_head: head_count_kv,
        head_dim,
        rotary,
        paged_attn,
        sdpa_params: SdpaParams {
            n_kv_groups: head_count / head_count_kv,
            softcap: None,
            softmax_scale: 1.0 / (head_dim as f32).sqrt(),
            sliding_window: None,
            sinks: None,
        },
        dtype,
    })
}

fn load_shared_expert<R: std::io::Seek + std::io::Read>(
    ct: &mut Content<'_, R>,
    prefix: &str,
    device: &Device,
) -> Result<SharedExpert> {
    let name = format!("{prefix}.ffn_gate_inp_shexp.weight");
    let gate_inp = if ct.tensor_info(&name)?.ggml_dtype == GgmlDType::BF16 {
        // the MTP block stores its routers in BF16; dequantize on the host
        host_f32(ct, &name, device)?
    } else {
        ct.tensor(&name, device)?
            .dequantize(device)?
            .to_dtype(DType::F32)?
    };
    let hidden = gate_inp.elem_count();
    let mut lin = |n: &str| -> Result<Arc<dyn QuantMethod>> {
        let name = format!("{prefix}.{n}.weight");
        match load_nq_linear(ct, &name, None, None, device)? {
            Some(m) => Ok(m),
            None => gguf_linear(ct.tensor(&name, device)?),
        }
    };
    Ok(SharedExpert {
        gate: lin("ffn_gate_shexp")?,
        up: lin("ffn_up_shexp")?,
        down: lin("ffn_down_shexp")?,
        gate_inp: gate_inp.reshape((hidden, 1))?,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_gdn<R: std::io::Seek + std::io::Read>(
    ct: &mut Content<'_, R>,
    prism: &Prism,
    prefix: &str,
    cfg: &GdnCfg,
    perm: &[usize],
    device: &Device,
    gdn_dtype: DType,
) -> Result<GatedDeltaNet> {
    let key_dim = cfg.num_k_heads * cfg.head_k_dim;
    let value_dim = cfg.num_v_heads * cfg.head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let rows = |row0, rows_per_head| VReorder::Rows {
        row0,
        rows_per_head,
    };

    let qkv_name = format!("{prefix}.attn_qkv.weight");
    let z_name = format!("{prefix}.attn_gate.weight");
    let nq = ct.has_tensor(&format!("{prefix}.attn_qkv.nq_u"));
    let merged_qkvz = format!("{prefix}.attn_qkv_gate.weight");
    let (in_proj_qkv, in_proj_z) = if ct.has_tensor(&merged_qkvz) {
        // qwen4exp: one [qkv | z] weight
        let (qkv, z) = split_rows(&ct.tensor(&merged_qkvz, &Device::Cpu)?, conv_dim)?;
        let qkv = v_reordered(qkv, &qkv_name, perm, rows(2 * key_dim, cfg.head_v_dim), device)?;
        let z = v_reordered(z, &z_name, perm, rows(0, cfg.head_v_dim), device)?;
        (prism.linear(&qkv_name, qkv)?, prism.linear(&z_name, z)?)
    } else if nq {
        let qkv_rows = v_index(conv_dim, 2 * key_dim, cfg.head_v_dim, perm);
        let z_rows = v_index(value_dim, 0, cfg.head_v_dim, perm);
        let qkv = load_nq_linear(ct, &qkv_name, Some(&qkv_rows), None, device)?.expect("checked");
        let z = load_nq_linear(ct, &z_name, Some(&z_rows), None, device)?.expect("checked");
        (qkv, z)
    } else {
        let qkv = load_v_reordered(ct, &qkv_name, perm, rows(2 * key_dim, cfg.head_v_dim), device)?;
        let z = load_v_reordered(ct, &z_name, perm, rows(0, cfg.head_v_dim), device)?;
        (prism.linear(&qkv_name, qkv)?, prism.linear(&z_name, z)?)
    };
    if ct.has_tensor(&format!("{prefix}.ssm_in.weight")) {
        candle_core::bail!("{prefix}: legacy fused ssm_in (qkvz) GGUF; re-convert with a llama.cpp that writes attn_qkv / attn_gate");
    }
    // ssm_beta = in_proj_b, ssm_alpha = in_proj_a; qwen3next fuses them as ssm_ba
    let ba_name = format!("{prefix}.ssm_ba.weight");
    let beta_alpha = format!("{prefix}.ssm_beta_alpha.weight");
    let (in_proj_b, in_proj_a) = if ct.has_tensor(&beta_alpha) {
        // qwen4exp: one [beta | alpha] weight, each in the tiled V-head order
        let (b, a) = split_rows(&ct.tensor(&beta_alpha, &Device::Cpu)?, cfg.num_v_heads)?;
        (
            v_reordered(b, &format!("{prefix}.ssm_beta.weight"), perm, rows(0, 1), device)?,
            v_reordered(a, &format!("{prefix}.ssm_alpha.weight"), perm, rows(0, 1), device)?,
        )
    } else if ct.has_tensor(&ba_name) {
        if !is_identity(perm) {
            candle_core::bail!("{prefix}: ssm_ba with reordered V heads is not a layout any converter writes");
        }
        let ba = ct.tensor(&ba_name, &Device::Cpu)?;
        let (b, a) = split_ba(&ba.data()?, row_bytes(&ba)?, cfg.num_k_heads, cfg.num_v_heads / cfg.num_k_heads);
        let hidden = ba.shape().dims2()?.1;
        let qt = |bytes: Vec<u8>| {
            QTensor::new(
                QStorage::from_data(std::borrow::Cow::Owned(bytes), device, ba.dtype())?,
                (cfg.num_v_heads, hidden),
            )
        };
        (qt(b)?, qt(a)?)
    } else {
        (
            load_v_reordered(ct, &format!("{prefix}.ssm_beta.weight"), perm, rows(0, 1), device)?,
            load_v_reordered(ct, &format!("{prefix}.ssm_alpha.weight"), perm, rows(0, 1), device)?,
        )
    };
    // ssm_out's input columns are V heads in the converter's tiled order. When its quant blocks tile a
    // head, move the column blocks back to grouped order (as for the other V tensors); otherwise (e.g. a
    // 256-wide Q4_K block spans two 128-wide heads) keep the weight as stored and gather the GDN output
    // into the tiled order at run time: tiled slot perm[h] holds grouped head h.
    let ssm_out_name = format!("{prefix}.ssm_out.weight");
    let ssm_out_block = if nq { 1 } else { ct.tensor_info(&ssm_out_name)?.ggml_dtype.block_size() };
    let nq_out = if nq {
        let cols = v_index(value_dim, 0, cfg.head_v_dim, perm);
        load_nq_linear(ct, &ssm_out_name, None, Some(&cols), device)?
    } else {
        None
    };
    let (out_proj, out_perm) = if let Some(m) = nq_out {
        (m, None)
    } else if prism.folded.contains(&ssm_out_name) {
        // folded in the grouped V-head basis (our GDN's output order): no column move, no gather
        if !prism.gdn_v_grouped && !is_identity(perm) {
            candle_core::bail!("{prefix}: prism-folded ssm_out in the tiled V-head basis is not supported");
        }
        (prism.linear(&ssm_out_name, ct.tensor(&ssm_out_name, device)?)?, None)
    } else if is_identity(perm) {
        (prism.linear(&ssm_out_name, ct.tensor(&ssm_out_name, device)?)?, None)
    } else if cfg.head_v_dim % ssm_out_block == 0 {
        let w = load_v_reordered(ct, &ssm_out_name, perm, VReorder::Cols { cols_per_head: cfg.head_v_dim }, device)?;
        (prism.linear(&ssm_out_name, w)?, None)
    } else {
        let src = v_gather_index(perm, cfg.head_v_dim);
        let n = src.len();
        let index = Tensor::from_vec(src, n, device)?;
        (prism.linear(&ssm_out_name, ct.tensor(&ssm_out_name, device)?)?, Some(index))
    };

    let conv1d = load_v_reordered(
        ct,
        &format!("{prefix}.ssm_conv1d.weight"),
        perm,
        rows(2 * key_dim, cfg.head_v_dim),
        device,
    )?
    .dequantize(device)?
    .reshape((conv_dim, 1, cfg.conv_kernel))?
    .to_dtype(gdn_dtype)?;
    let dt_bias = load_v_reordered(
        ct,
        &format!("{prefix}.ssm_dt.bias"),
        perm,
        rows(0, 1),
        device,
    )?
    .dequantize(device)?
    .to_dtype(DType::F32)?;
    // converter stores ssm_a = -exp(A_log); the backend wants A_log
    let a_log = load_v_reordered(ct, &format!("{prefix}.ssm_a"), perm, rows(0, 1), device)?
        .dequantize(device)?
        .to_dtype(DType::F32)?
        .neg()?
        .log()?;
    // the only norm the converter does not bake +1 into
    let norm_weight = ct
        .tensor(&format!("{prefix}.ssm_norm.weight"), device)?
        .dequantize(device)?
        .to_dtype(gdn_dtype)?;

    let gdn = GatedDeltaNet::from_parts(
        cfg,
        in_proj_qkv,
        in_proj_z,
        prism.linear(&format!("{prefix}.ssm_beta.weight"), in_proj_b)?,
        prism.linear(&format!("{prefix}.ssm_alpha.weight"), in_proj_a)?,
        conv1d,
        dt_bias,
        a_log,
        norm_weight,
        out_proj,
    );
    Ok(match out_perm {
        Some(index) => gdn.with_out_proj_input_perm(index),
        None => gdn,
    })
}

/// `{arch}.nextn_predict_layers`: MTP blocks appended after the trunk (0 when absent).
pub(crate) fn nextn_predict_layers(
    metadata: &HashMap<String, candle_core::quantized::gguf_file::Value>,
    arch: &str,
) -> usize {
    metadata
        .get(&format!("{arch}.nextn_predict_layers"))
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(0) as usize
}

#[allow(clippy::too_many_arguments)]
fn load_mtp_block<R: std::io::Seek + std::io::Read>(
    ct: &mut Content<'_, R>,
    prism: &Prism,
    prefix: &str,
    device: &Device,
    rotary: Arc<RotaryEmbedding>,
    heads: (usize, usize, usize),
    rms_norm_eps: f32,
    top_k: usize,
    dtype: DType,
    hc: Option<(usize, usize)>,
) -> Result<MtpBlock> {
    let norm = |ct: &mut Content<'_, R>, name: &str| -> Result<QRmsNorm> {
        QRmsNorm::new(ct.tensor(&format!("{prefix}.{name}"), device)?, rms_norm_eps)
    };
    if ct.has_tensor(&format!("{prefix}.nextn.shared_head_head.weight")) {
        candle_core::bail!("{prefix}: MTP blocks with their own shared_head_head are not supported");
    }
    // llama.cpp qwen35 graph_mtp: the head's own token embedding when the file carries one (unrotated: a
    // Hadamard-latent trunk table gets the inverse only when the head uses it)
    let embed_name = format!("{prefix}.nextn.embed_tokens.weight");
    let embed = if ct.has_tensor(&embed_name) {
        let e = QEmbedding::new(ct.tensor(&embed_name, &Device::Cpu)?)?;
        let hidden = e.hidden;
        Some(if prism.inverse.contains(&embed_name) { e.with_inverse(prism.rot(hidden)?) } else { e })
    } else {
        None
    };
    let attn = load_full_attention(ct, prism, prefix, device, rotary, None, heads, rms_norm_eps, dtype)?;
    let mtp_hc = match hc {
        Some((count, rank)) => {
            let eps = rms_norm_eps as f64;
            Some(MtpHc {
                hnorm: ct.tensor(&format!("{prefix}.nextn.hnorm.weight"), device)?.dequantize(device)?.to_dtype(DType::F32)?.flatten_all()?,
                attn: q4x::HcMix::load(ct, &format!("{prefix}.hc_attn"), count, rank, eps, device)?,
                ffn: q4x::HcMix::load(ct, &format!("{prefix}.hc_ffn"), count, rank, eps, device)?,
                head: q4x::HcMix::load(ct, &format!("{prefix}.nextn.hc_head"), count, rank, eps, device)?,
                hc: count,
                eps,
            })
        }
        None => None,
    };
    let ffn = if mtp_hc.is_some() {
        // qwen4exp: tiered like the trunk's (the GPU has no room for 256 stock experts more)
        Ffn::Moe(MoeBlock {
            router: QMatMul::from_qtensor(ct.tensor(&format!("{prefix}.ffn_gate_inp.weight"), device)?)?,
            experts: load_experts(ct, prefix, device)?,
            shared: load_shared_expert(ct, prefix, device)?,
            top_k,
        })
    } else if ct.has_tensor(&format!("{prefix}.ffn_gate_exps.weight")) {
        // The MTP experts stay stock (fully on the GPU): drafting never waits for a tiered miss.
        let exps = |ct: &mut Content<'_, R>, n: &str| -> Result<QMatMul> {
            QMatMul::from_qtensor(ct.tensor(&format!("{prefix}.{n}.weight"), device)?)
        };
        let experts = Experts::Stock {
            gate: exps(ct, "ffn_gate_exps")?,
            up: exps(ct, "ffn_up_exps")?,
            down: exps(ct, "ffn_down_exps")?,
        };
        Ffn::Moe(MoeBlock {
            router: QMatMul::Tensor(host_f32(ct, &format!("{prefix}.ffn_gate_inp.weight"), device)?),
            experts,
            shared: load_shared_expert(ct, prefix, device)?,
            top_k,
        })
    } else {
        Ffn::Dense(DenseFfn::load(ct, prefix, prism, device)?)
    };
    // qwen4exp has no norms outside its stream mixers: unit ones keep the fields (unused)
    let unit = |hidden: usize| -> Result<QRmsNorm> {
        QRmsNorm::new(QTensor::quantize(&Tensor::ones(hidden, DType::F32, device)?, GgmlDType::F32)?, rms_norm_eps)
    };
    let hidden = ct.tensor(&format!("{prefix}.nextn.enorm.weight"), device)?.shape().elem_count();
    let head_norm = if mtp_hc.is_some() {
        unit(hidden)?
    } else if ct.has_tensor(&format!("{prefix}.nextn.shared_head_norm.weight")) {
        norm(ct, "nextn.shared_head_norm.weight")?
    } else {
        QRmsNorm::new(ct.tensor("output_norm.weight", device)?, rms_norm_eps)?
    };
    let block = MtpBlock {
        embed,
        eh_proj: prism.load_linear(ct, &format!("{prefix}.nextn.eh_proj.weight"), device)?,
        enorm: norm(ct, "nextn.enorm.weight")?,
        hnorm: if mtp_hc.is_some() { unit(hidden)? } else { norm(ct, "nextn.hnorm.weight")? },
        attn_norm: if mtp_hc.is_some() { unit(hidden)? } else { norm(ct, "attn_norm.weight")? },
        attn,
        post_attention_norm: if mtp_hc.is_some() { unit(hidden)? } else { norm(ct, "post_attention_norm.weight")? },
        ffn,
        head_norm,
        n_draft: mtp_draft_len(),
        hc: mtp_hc,
    };
    tracing::info!(
        "titan mtp: loaded {prefix} as the MTP draft head ({}{}), {} draft tokens per step",
        match (&block.ffn, &block.hc) {
            (Ffn::Moe(_), Some(_)) => "tiered experts, hyper-connection streams",
            (Ffn::Moe(_), None) => "stock experts on the GPU",
            _ => "dense FFN",
        },
        if block.embed.is_some() { ", own token embedding" } else { "" },
        block.n_draft
    );
    Ok(block)
}

impl ModelConfig::FromGGUF for ModelWeights {
    fn from_gguf<R: std::io::Seek + std::io::Read>(
        mut ct: Content<'_, R>,
        device: &Device,
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        attention_mechanism: AttentionImplementation,
        dtype: DType,
    ) -> Result<Self> {
        let arch = ct.arch().to_string();
        let metadata = ContentMetadata {
            path_prefix: &arch,
            metadata: ct.get_metadata(),
        };
        let PropsGGUF {
            head_count,
            head_count_kv,
            block_count,
            embedding_length,
            rms_norm_eps,
            max_seq_len,
            rope_freq_base,
            rope_dim,
            head_dim,
            expert_used_count,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            full_attention_interval,
        } = PropsGGUF::try_from(metadata).or_else(|err| candle_core::bail!("{err}"))?;
        // llama.cpp appends the nextn (MTP) blocks after the trunk and counts them in block_count
        let nextn = nextn_predict_layers(ct.get_metadata(), &arch);
        let block_count = block_count - nextn;

        let gdn_cfg = GdnCfg {
            hidden_size: embedding_length,
            rms_norm_eps: rms_norm_eps as f64,
            conv_kernel: ssm_conv_kernel,
            head_k_dim: ssm_state_size,
            head_v_dim: ssm_inner_size / ssm_time_step_rank,
            num_k_heads: ssm_group_count,
            num_v_heads: ssm_time_step_rank,
            quant: None,
        };
        let perm = if arch == ARCH_NEXT {
            (0..gdn_cfg.num_v_heads).collect()
        } else {
            v_head_perm(gdn_cfg.num_k_heads, gdn_cfg.num_v_heads)
        };
        let gdn_dtype = match (device, dtype) {
            (Device::Cuda(_) | Device::Metal(_), DType::F32) => DType::BF16,
            (_, d) => d,
        };

        let is_attn: Vec<bool> = match ct
            .get_metadata()
            .get(&format!("{arch}.attention.recurrent_layers"))
        {
            Some(v) => {
                use crate::utils::gguf_metadata::TryValueInto;
                let recr: Vec<bool> = v.clone().try_value_into()?;
                (0..block_count)
                    .map(|i| !recr.get(i).copied().unwrap_or(false))
                    .collect()
            }
            None => (0..block_count)
                .map(|i| (i + 1) % full_attention_interval == 0)
                .collect(),
        };

        let prism = Prism::load(ct.get_metadata(), device)?;
        let tok_embeddings = QEmbedding::new(ct.tensor("token_embd.weight", &Device::Cpu)?)?;
        let tok_embeddings = if prism.inverse.contains("token_embd.weight") {
            tok_embeddings.with_inverse(prism.rot(embedding_length)?)
        } else {
            tok_embeddings
        };
        let is_q4x = arch == q4x::ARCH;
        let hc_meta = |k: &str| -> Result<usize> {
            Ok(ct.get_metadata().get(&format!("{arch}.hyper_connection.{k}")).ok_or_else(|| candle_core::Error::msg(format!("{arch}: missing hyper_connection.{k}")))?.to_u32()? as usize)
        };
        let (hc_count, hc_rank) = if is_q4x { (hc_meta("count")?, hc_meta("low_rank")?) } else { (0, 0) };
        let ple_layers: Vec<usize> = match ct.get_metadata().get(&format!("{arch}.ple.layers")) {
            Some(v) if is_q4x => v.to_vec()?.iter().map(|x| q4x::int_u64(x).map(|u| u as usize)).collect::<Result<_>>()?,
            _ => Vec::new(),
        };
        // qwen4exp has no norms: the hyper-connection mixers carry them (the QRmsNorm fields stay unused ones)
        let unit_norm = |device: &Device| -> Result<QRmsNorm> {
            QRmsNorm::new(QTensor::quantize(&Tensor::ones(embedding_length, DType::F32, device)?, GgmlDType::F32)?, rms_norm_eps)
        };
        let norm = if is_q4x { unit_norm(device)? } else { QRmsNorm::new(ct.tensor("output_norm.weight", device)?, rms_norm_eps)? };
        let hc_head = if is_q4x {
            Some((HcMix::load(&mut ct, "output_hc", hc_count, hc_rank, rms_norm_eps as f64, device)?, hc_count))
        } else {
            None
        };
        let output_name = if ct.has_tensor("output.weight") { "output.weight" } else { "token_embd.weight" };
        let output = prism.linear(output_name, ct.tensor(output_name, device)?)?;

        let mut ropes = HashMap::new();
        for layer_idx in (0..block_count).filter(|&i| is_attn[i]) {
            let device = mapper.device_for(layer_idx, false).unwrap_or(device);
            if mistralrs_quant::TieredExperts::enabled() && !device.is_cuda() {
                candle_core::bail!(
                    "titan tiered experts: layer {layer_idx} was mapped to {device:?}; tiering needs every layer on the GPU. \
                     Lower TITAN_TIERED_GPU_FRACTION (or use `auto`) instead of letting the device map spill layers."
                );
            }
            if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(device.location()) {
                e.insert(Arc::new(RotaryEmbedding::new_partial(
                    rope_freq_base,
                    rope_dim,
                    max_seq_len,
                    device,
                    true,
                    DType::F32,
                )?));
            }
        }

        let mut layers = Vec::with_capacity(block_count);
        let mut qsa_off_logged = false;
        for layer_idx in NiceProgressBar::<_, 'b'>(
            0..block_count,
            "Loading repeating layers",
            &new_multi_progress(),
        ) {
            let prefix = format!("blk.{layer_idx}");
            let device = mapper.device_for(layer_idx, false).unwrap_or(device);
            if mistralrs_quant::TieredExperts::enabled() && !device.is_cuda() {
                candle_core::bail!(
                    "titan tiered experts: layer {layer_idx} was mapped to {device:?}; tiering needs every layer on the GPU. \
                     Lower TITAN_TIERED_GPU_FRACTION (or use `auto`) instead of letting the device map spill layers."
                );
            }

            let mixer = if is_attn[layer_idx] {
                let rotary = ropes
                    .get(&device.location())
                    .expect("No RoPE for device location!")
                    .clone();
                let paged_attn = match &attention_mechanism {
                    AttentionImplementation::Eager => None,
                    AttentionImplementation::PagedAttention => {
                        Some(PagedAttention::new(head_dim, device, None)?)
                    }
                };
                Mixer::Attention(load_full_attention(
                    &mut ct,
                    &prism,
                    &prefix,
                    device,
                    rotary,
                    paged_attn,
                    (head_count, head_count_kv, head_dim),
                    rms_norm_eps,
                    dtype,
                )?)
            } else {
                let gdn = load_gdn(&mut ct, &prism, &prefix, &gdn_cfg, &perm, device, gdn_dtype)?;
                Mixer::Linear(if is_q4x { gdn.with_sigmoid_gate() } else { gdn })
            };

            let ffn = if ct.has_tensor(&format!("{prefix}.ffn_gate_exps.weight")) || ct.has_tensor(&format!("{prefix}.ffn_gate_exps.nq_u")) {
                let Some(top_k) = expert_used_count else {
                    candle_core::bail!("{arch}: {prefix} has experts but no expert_used_count");
                };
                Ffn::Moe(MoeBlock {
                    router: QMatMul::from_qtensor(
                        ct.tensor(&format!("{prefix}.ffn_gate_inp.weight"), device)?,
                    )?,
                    experts: load_experts(&mut ct, &prefix, device)?,
                    shared: load_shared_expert(&mut ct, &prefix, device)?,
                    top_k,
                })
            } else {
                Ffn::Dense(DenseFfn::load(&mut ct, &prefix, &prism, device)?)
            };

            if is_q4x {
                let eps = rms_norm_eps as f64;
                let hc = (
                    HcMix::load(&mut ct, &format!("{prefix}.hc_attn"), hc_count, hc_rank, eps, device)?,
                    HcMix::load(&mut ct, &format!("{prefix}.hc_ffn"), hc_count, hc_rank, eps, device)?,
                );
                let ple = if ple_layers.contains(&layer_idx) { Some(Ple::load(&mut ct, layer_idx, hc_count, eps, device)?) } else { None };
                let qsa = if is_attn[layer_idx] && Qsa::applies(&ct, layer_idx) {
                    let q = Qsa::load(&mut ct, layer_idx, rope_dim, rope_freq_base, eps, device)?;
                    if qsa_unsupported() {
                        if !qsa_off_logged {
                            tracing::info!("qwen4exp: QSA off, a spilling KV cache attends without key selection (dense, as llama.cpp)");
                            qsa_off_logged = true;
                        }
                        None
                    } else {
                        Some(q)
                    }
                } else {
                    None
                };
                layers.push(DecoderLayer { mixer, attn_norm: unit_norm(device)?, post_attention_norm: unit_norm(device)?, ffn, hc: Some(hc), ple, qsa });
                continue;
            }
            layers.push(DecoderLayer {
                mixer,
                attn_norm: QRmsNorm::new(
                    ct.tensor(&format!("{prefix}.attn_norm.weight"), device)?,
                    rms_norm_eps,
                )?,
                post_attention_norm: QRmsNorm::new(
                    ct.tensor(&format!("{prefix}.post_attention_norm.weight"), device)?,
                    rms_norm_eps,
                )?,
                ffn,
                hc: None,
                ple: None,
                qsa: None,
            });
        }

        let mtp = if nextn > 0 && mtp_draft_len() > 0 {
            if nextn > 1 {
                tracing::warn!("{arch}: {nextn} nextn blocks, using the first only");
            }
            let rotary = ropes
                .entry(device.location())
                .or_insert_with(|| {
                    Arc::new(
                        RotaryEmbedding::new_partial(
                            rope_freq_base,
                            rope_dim,
                            max_seq_len,
                            device,
                            true,
                            DType::F32,
                        )
                        .expect("MTP RoPE"),
                    )
                })
                .clone();
            // dense qwen35 heads have no experts
            let top_k = expert_used_count.unwrap_or(0);
            #[cfg(feature = "cuda")]
            if let Device::Cuda(dev) = device {
                mistralrs_quant::mmvq_rows::warm_up(dev)?;
                mistralrs_quant::mmq_rows::warm_up(dev)?;
            }
            Some(load_mtp_block(
                &mut ct,
                &prism,
                &format!("blk.{block_count}"),
                device,
                rotary,
                (head_count, head_count_kv, head_dim),
                rms_norm_eps,
                top_k,
                dtype,
                is_q4x.then_some((hc_count, hc_rank)),
            )?)
        } else {
            if nextn > 0 {
                tracing::info!("{arch}: {nextn} nextn (MTP) block(s) present, not loaded (set TITAN_MTP=<draft tokens> to use)");
            }
            None
        };

        {
            // Nothing is gated silently: every tunable path and its state, once per load. A setting left
            // unset prints the code's own default ("default=<value>"); the graphs line said "default-on"
            // while titan_graph::enabled() is off unless exactly "1".
            let flag = |name: &str, default: &str| -> String {
                mistralrs_quant::titan_cfg::var(name).unwrap_or_else(|_| format!("default={default}"))
            };
            tracing::info!(
                "titan paths: mtp={} graphs={} dense_graphs={} host_graphs={} q3k_rows={} q3k_warps={} rows_all={} mmvq_max_batch={} mmq_small_cols={} mmq_rows={} verify_mmq={} dense_bf16_matvec={} llama_mmq={} lookup={} gdn_direct={} admit={} prefill_chunk={} lookahead={}",
                flag("TITAN_MTP", "0"),
                flag("TITAN_CUDA_GRAPHS", "0"),
                flag("TITAN_DENSE_GRAPHS", "0"),
                flag("TITAN_HOST_GRAPHS", "0"),
                flag("TITAN_Q3K_ROWS", "1"),
                flag("TITAN_Q3K_WARPS", "0"),
                flag("TITAN_ROWS_ALL", "0"),
                flag("TITAN_MMVQ_MAX_BATCH", "2"),
                flag("TITAN_MMQ_SMALL_COLS", "0"),
                flag("TITAN_MMQ_ROWS", "3"),
                flag("TITAN_VERIFY_MMQ", "1"),
                flag("TITAN_DENSE_BF16_MATVEC", "1"),
                flag("TITAN_LLAMA_MMQ", "1"),
                flag("TITAN_LOOKUP", "1"),
                flag("TITAN_GDN_DIRECT", "1"),
                flag("TITAN_ADMIT", "off"),
                prefill_chunk_size(),
                lookahead_depth()
            );
        }

        let num_attn = is_attn.iter().filter(|a| **a).count();
        tracing::info!(
            "{arch}: {num_attn} full-attention layers, {} gated-deltanet layers, GDN dtype {gdn_dtype:?}",
            block_count - num_attn
        );

        // each layer's KV / recurrent state on its own device (CPU-mapped layers keep theirs in host memory)
        let layer_devices = (0..is_attn.len())
            .map(|i| mapper.device_for(i, false).unwrap_or(device).clone())
            .collect::<Vec<_>>();
        let hybrid_cache = HybridCache::with_slots(
            HybridCacheConfig {
                layer_types: is_attn
                    .iter()
                    .map(|&a| {
                        if a {
                            HybridLayerType::Attention
                        } else {
                            HybridLayerType::Recurrent
                        }
                    })
                    .collect(),
                max_seq_len,
                recurrent: RecurrentLayerConfig {
                    conv_dim: gdn_cfg.linear_conv_dim(),
                    conv_width: gdn_cfg.conv_kernel,
                    // key-major [heads, k, v] state as the titan GDN kernels (84b53bf / oxide) keep
                    // it; v0.9.4's `Gdn` spec would pick the value-major layout on CUDA
                    state: RecurrentStateSpec::Opaque {
                        dims: vec![gdn_cfg.num_v_heads, gdn_cfg.head_k_dim, gdn_cfg.head_v_dim],
                    },
                    recurrent_dtype: Some(DType::F32),
                },
            },
            gdn_dtype,
            &layer_devices,
            recurrent_slots(),
        )?;

        let mut model = Self {
            tok_embeddings,
            image_token_id: None,
            layers,
            norm,
            output,
            device: device.clone(),
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(hybrid_cache))),
            max_seq_len,
            mapper: Some(mapper),
            dtype,
            gdn_dtype,
            mtp,
            spec: Arc::new(Mutex::new(SpecState::new())),
            prefix_points: Mutex::new(HashMap::new()),
            #[cfg(feature = "cuda")]
            graphs: Default::default(),
            hc_head,
            ub_probe: None,
            dflash: None,
        };
        let n_layers = model.layers.len();
        let embed = |ids: &Tensor| model.tok_embeddings.forward(ids, &model.device);
        let probe = super::ubtree_probe::UbProbe::load(n_layers, embedding_length, &model.device, &embed)?;
        model.ub_probe = probe;
        let dflash = super::qwen35_dflash::QwenDFlash::load(n_layers, embedding_length, &model.device, &embed)?;
        model.dflash = dflash;
        Ok(model)
    }
}

impl ModelWeights {
    pub(crate) fn set_image_token_id(&mut self, id: Option<u32>) {
        self.image_token_id = id;
    }

    /// Embed `input_ids` (to F32) and, for a vision request, scatter `ctx.image_embeds()` into the
    /// image-placeholder positions. Byte-identical to the plain embed when either `image_embeds` or
    /// `image_token_id` is absent, so the text path is unchanged.
    fn embed_with_images(&self, input_ids: &Tensor, ctx: &ModelForwardContext<'_>) -> Result<Tensor> {
        let x = self
            .tok_embeddings
            .forward(input_ids, &self.device)?
            .to_dtype(DType::F32)?;
        let (Some(img), Some(tok_id)) = (ctx.image_embeds(), self.image_token_id) else {
            return Ok(x);
        };
        let ids_host = input_ids.flatten_all()?.to_dtype(DType::U32)?.to_vec1::<u32>()?;
        let dst: Vec<u32> = ids_host
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == tok_id).then_some(i as u32))
            .collect();
        if dst.is_empty() {
            return Ok(x);
        }
        let dims = x.dims().to_vec();
        let hidden = dims[dims.len() - 1];
        let n: usize = dims[..dims.len() - 1].iter().product();
        let x_flat = x.reshape((n, hidden))?;
        let img = img.to_dtype(DType::F32)?.to_device(&self.device)?;
        if img.dim(0)? != dst.len() {
            candle_core::bail!(
                "bonsai vision: {} image embeds != {} image tokens",
                img.dim(0)?,
                dst.len()
            );
        }
        let k = dst.len();
        let dst_t = Tensor::from_vec(dst, (k,), &self.device)?;
        let scattered = x_flat.zeros_like()?.index_add(&dst_t, &img, 0)?;
        let keep_vec: Vec<f32> = ids_host
            .iter()
            .map(|&t| if t == tok_id { 0.0 } else { 1.0 })
            .collect();
        let keep = Tensor::from_vec(keep_vec, (n, 1), &self.device)?;
        let merged = (x_flat.broadcast_mul(&keep)? + scattered)?;
        merged.reshape(dims)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let rows = input_ids.dim(1)?;
        crate::titan_faults::forward_start(rows);
        let t = prof_wall_enter(rows);
        let r = self.forward_inner(input_ids, ctx);
        prof_wall_exit(rows, t);
        r
    }

    fn forward_inner(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        // `TITAN_STEP_PROF=1`: attribute a decode step's wall time to the forward (`in`) and to
        // everything between forwards (`gap`: sampling, tokenizer, engine loop). Printed every 64
        // batch-1 forwards. This is the measurement the `MTP_PROF` path cannot give — it only
        // exists inside the eager trunk, and the answer matters because a dense decode's kernels
        // are ~23 ms of a ~38 ms token.
        let prof_step = input_ids.dim(1).ok() == Some(1) && input_ids.dim(0).ok() == Some(1);
        let prof_on = prof_step
            && mistralrs_quant::titan_cfg::flag("TITAN_STEP_PROF", false);
        static STEP_PROF_LAST: std::sync::Mutex<Option<std::time::Instant>> =
            std::sync::Mutex::new(None);
        let prof_t0 = std::time::Instant::now();
        if prof_on {
            if let Ok(prev) = STEP_PROF_LAST.lock() {
                if let Some(p) = *prev {
                    step_prof_add("gap", p.elapsed());
                }
            }
        }
        let out = self.forward_inner_body(input_ids, ctx);
        if prof_on {
            step_prof_add("in", prof_t0.elapsed());
            if let Ok(mut prev) = STEP_PROF_LAST.lock() {
                *prev = Some(std::time::Instant::now());
            }
            step_prof_report();
        }
        out
    }

    fn forward_inner_body(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        if input_ids.dim(0)? > 1
            && matches!(ctx.recurrent_batch_kind(), Some(RecurrentBatchKind::Decode))
            && self.cache.hybrid().ragged.is_some()
        {
            return self.forward_ragged(input_ids, ctx);
        }
        if (self.mtp.is_some() || self.dflash.is_some()) && input_ids.dim(0)? == 1 {
            let slot = ctx.recurrent_metadata().and_then(|m| m.state_indices_host()).and_then(|h| h.first().copied());
            if let Some(slot) = slot {
                self.spec.lock().expect("spec state poisoned").switch_to(slot as usize);
            }
        }
        if input_ids.dim(1)? > 1
            && matches!(ctx.recurrent_batch_kind(), Some(RecurrentBatchKind::Decode))
        {
            // a decode step carrying staged speculative tokens
            let mut t = std::time::Instant::now();
            if self.hc_head.is_some() {
                let r = self.forward_verify_hc(input_ids, ctx);
                prof(VERIFY_NAMES[input_ids.dim(1)?.min(8)], &self.device, &mut t);
                return r;
            }
            #[cfg(feature = "cuda")]
            // each verify width is its own set of captured graphs, and their outputs (the GDN state snapshots of every
            // row, ~2 MiB x 2 per row and layer) stay allocated for good: lookup drafts reach 10 rows, and the widths
            // they brought held ~850 MiB after one long request, so the next long prompt ran out of memory. Only the
            // MTP widths (TITAN_GRAPH_VERIFY_MAX_ROWS, default MTP + 1) are captured; wider verifies run eager.
            let graph_rows = mistralrs_quant::titan_cfg::var("TITAN_GRAPH_VERIFY_MAX_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(self.dflash.as_ref().map_or(mtp_draft_len(), |d| d.n_draft).max(1) + 1);
            // DFlash taps are captured only by the host-KV segments
            let graphable = super::titan_graph::enabled()
                && (self.dflash.is_none() || self.host_graphs_ok())
                && input_ids.dim(0)? == 1
                && input_ids.dim(1)? <= graph_rows
                && !ctx.is_paged()
                && !mtp_verify_rowwise()
                && self.device.is_cuda();
            #[cfg(feature = "cuda")]
            let r = if graphable && self.host_graphs_ok() {
                self.forward_verify_graphed_host(input_ids, ctx)
            } else if graphable && self.graph_model_ok() {
                if self.all_dense() {
                    self.forward_verify_graphed_dense(input_ids, ctx)
                } else {
                    self.forward_verify_graphed(input_ids, ctx)
                }
            } else {
                self.forward_verify(input_ids, ctx)
            };
            #[cfg(not(feature = "cuda"))]
            let r = self.forward_verify(input_ids, ctx);
            prof(VERIFY_NAMES[input_ids.dim(1)?.min(8)], &self.device, &mut t);
            return r;
        }
        if let Some(bounds) = self.prefill_chunks(input_ids, ctx)? {
            return self.forward_chunked(input_ids, ctx, &bounds);
        }
        // a prompt pass continuing a resumed prefix (prefix cache) starts from its conv inputs
        let prefill = matches!(ctx.recurrent_batch_kind(), Some(RecurrentBatchKind::Prefill));
        let base = ctx.seqlen_offsets().first().copied().unwrap_or(0);
        let slot = if prefill { prefix_slot(ctx) } else { None };
        if base == 0 {
            if let Some(slot) = slot {
                self.prefix_points.lock().expect("prefix points poisoned").remove(&slot);
            }
        }
        let mut t_fwd = std::time::Instant::now();
        if let Some(probe) = &self.ub_probe {
            if !prefill && input_ids.dims2()? == (1, 1) {
                let anchor = input_ids.flatten_all()?.to_vec1::<u32>()?[0];
                let embed = |ids: &Tensor| self.tok_embeddings.forward(ids, &self.device);
                probe.draft(anchor, base, &embed, self.output.as_ref())?;
            }
        }
        #[cfg(feature = "cuda")]
        let x = if self.ub_probe.is_none() && self.dflash.is_none() && self.graphable_decode(input_ids, ctx)? {
            if self.all_dense() && Self::dense_graphs_enabled() {
                self.forward_trunk_graphed_dense(input_ids, ctx)?
            } else {
                self.forward_trunk_graphed(input_ids, ctx)?
            }
        } else {
            self.forward_trunk(input_ids, ctx, prefill && base > 0)?
        };
        #[cfg(not(feature = "cuda"))]
        let x = self.forward_trunk(input_ids, ctx, prefill && base > 0)?;
        if let Some(slot) = slot {
            self.save_prefix_point(slot, base + input_ids.dim(1)?, false)?;
        }
        let x = ctx.logits(&x)?;
        let out = self.output.forward(&x.contiguous()?);
        if input_ids.dim(1)? == 1 {
            prof("decode", &self.device, &mut t_fwd);
        }
        out
    }

    /// The `(start, len)` chunks a prompt pass is split into, or `None` to run it whole: only an
    /// unpaged prefill longer than `TITAN_PREFILL_CHUNK` whose requested logits all lie in the last
    /// chunk (not raw logits over the whole prompt).
    fn prefill_chunks(
        &self,
        input_ids: &Tensor,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Option<Vec<(usize, usize)>>> {
        let c = prefill_chunk_size();
        let l = input_ids.dim(1)?;
        let split: Vec<usize> = if ctx.seqlen_offsets().first().copied().unwrap_or(0) == 0 {
            prefill_split_at().iter().copied().filter(|&s| s < l).collect()
        } else {
            Vec::new()
        };
        if c == 0
            || (l <= c && split.is_empty())
            || ctx.is_paged()
            || crate::using_flash_attn()
            || ctx.image_embeds().is_some()
            || !matches!(ctx.recurrent_batch_kind(), Some(RecurrentBatchKind::Prefill))
        {
            return Ok(None);
        }
        let base0 = ctx.seqlen_offsets().first().copied().unwrap_or(0);
        let cap = prefill_big_max_ctx();
        let big = if cap > 0 && base0 + l > cap { 0 } else { prefill_big_chunk() };
        let bounds = if split.is_empty() {
            prefill_grid_bounds(l, c, big)
        } else {
            // debug reference for prefix-cache resumes at the split points: every segment runs the
            // chunks a prompt pass resumed at its start runs (whole up to `c` tokens)
            let mut b = Vec::new();
            let mut from = 0;
            for end in split.iter().copied().chain(std::iter::once(l)) {
                let n = end - from;
                let seg = if n > c { prefill_grid_bounds(n, c, big) } else { vec![(0, n)] };
                b.extend(seg.into_iter().map(|(st, k)| (st + from, k)));
                from = end;
            }
            b
        };
        let last = bounds.last().map_or(0, |b| b.0);
        if ctx.context_lens().iter().any(|(start, _)| *start < last) {
            return Ok(None);
        }
        Ok(Some(bounds))
    }

    /// A prompt pass as consecutive chunks, each a prompt pass continuing the caches of the one before:
    /// attention appends to the KV cache (the causal mask and RoPE positions start at the chunk's
    /// offset), the GDN layers start from the recurrent state and the conv inputs the previous chunk
    /// left, and the MTP block catches up chunk by chunk. Only the last chunk's logits are computed.
    fn forward_chunked(
        &self,
        input_ids: &Tensor,
        ctx: &ModelForwardContext<'_>,
        bounds: &[(usize, usize)],
    ) -> Result<Tensor> {
        let b = input_ids.dim(0)?;
        let base = ctx.seqlen_offsets().to_vec();
        let position_ids = ctx.position_ids_vec();
        let (last_start, _) = *bounds.last().expect("at least one chunk");
        let last_lens = ctx
            .context_lens()
            .iter()
            .map(|(start, len)| (start - last_start, *len))
            .collect::<Vec<_>>();
        let recurrent_metadata = ctx.recurrent_metadata().cloned();
        let kind = ctx.recurrent_batch_kind().expect("prefill");
        let base0 = base.first().copied().unwrap_or(0);
        let slot = prefix_slot(ctx);
        if base0 == 0 {
            if let Some(slot) = slot {
                self.prefix_points.lock().expect("prefix points poisoned").remove(&slot);
            }
        }
        // KV room for the whole prompt and the start of its reply (`kv_reserve_len`): the buffers are
        // allocated once, not regrown per chunk
        let end = self.kv_reserve_len(base.iter().max().copied().unwrap_or(0) + input_ids.dim(1)? + 1);
        self.cache.hybrid().reserve_attention(end)?;
        #[cfg(feature = "cuda")]
        mistralrs_quant::TieredExperts::set_prefill_context(end);
        let mut out = None;
        let tf_tokens: Option<Vec<u32>> = if mistralrs_quant::titan_cfg::var_os("TITAN_TF_DUMP").is_some() && b == 1 {
            Some(input_ids.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?)
        } else {
            None
        };
        for (i, &(start, len)) in bounds.iter().enumerate() {
            cuda_pool::between_chunks(&self.device, i, start)?;
            if i == 1 {
                // the MTP block's KV cache starts with the first chunk
                if let Some(kv) = self.spec.lock().expect("spec state poisoned").mtp_kv.as_mut() {
                    kv.reserve(end)?;
                }
            }
            let is_last = i + 1 == bounds.len();
            if is_last && i > 0 {
                // the last chunk boundary: the chunk grid a later prompt with this prefix runs too
                if let Some(slot) = slot {
                    self.save_prefix_point(slot, base0 + start, true)?;
                }
            }
            crate::titan_monitor::prefill_progress(base0 + start);
            let ids = input_ids.narrow(1, start, len)?;
            let offsets = base.iter().map(|o| o + start).collect::<Vec<_>>();
            let lens = if is_last { last_lens.clone() } else { vec![(len - 1, 1); b] };
            let mut cctx = ModelForwardContext::new(&offsets, &lens, &position_ids, None, ctx.flash_params())
                .with_recurrent_batch_kind(kind)
                .with_recurrent_metadata(recurrent_metadata.clone());
            let x = self.forward_trunk(&ids, &mut cctx, i > 0 || base0 > 0)?;
            if let Some(toks) = &tf_tokens {
                tf_dump(&self.output, &x, toks, start)?;
            }
            if is_last {
                let x = cctx.logits(&x)?;
                out = Some(self.output.forward(&x.contiguous()?)?);
            }
        }
        if let Some(slot) = slot {
            self.save_prefix_point(slot, base0 + input_ids.dim(1)?, false)?;
        }
        Ok(out.expect("last chunk"))
    }

    /// Embedding, the decoder layers and the final norm over `input_ids` (the MTP block runs on the
    /// result too); `conv_carry` marks a prompt chunk continuing the previous one.
    /// qwen4exp: the trunk on `hc` hyper-connection streams. Each layer mixes its mixer and FFN inputs from the streams
    /// (in place of the norms) and scatters their outputs back; PLE adds its n-gram features first; the final mixer is
    /// the output norm. One sequence per pass (PLE keeps per-slot history).
    fn forward_trunk_hc(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>, conv_carry: bool) -> Result<Tensor> {
        let (head, hc) = self.hc_head.as_ref().expect("checked by the caller");
        let x0 = self.embed_with_images(input_ids, ctx)?;
        let out_dtype = x0.dtype();
        let mut x = q4x::hc_init(&x0, *hc)?;
        let mut hybrid_cache = self.cache.hybrid();
        let recurrent_metadata = ctx
            .recurrent_metadata()
            .cloned()
            .ok_or_else(|| candle_core::Error::msg("qwen4exp: hybrid recurrent metadata is required"))?;
        let mask = self.trunk_mask(input_ids, ctx, &hybrid_cache)?;
        let ids_host: Vec<u32> = if self.layers.iter().any(|l| l.ple.is_some()) { input_ids.flatten_all()?.to_vec1()? } else { Vec::new() };
        let slot = recurrent_metadata.state_indices_host().and_then(|h| h.first().copied()).unwrap_or(0) as usize;
        let pos = ctx.seqlen_offsets().first().copied().unwrap_or(0);
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(mapper) = &self.mapper {
                x = mapper.map(x, i)?;
            }
            let (hc_attn, hc_ffn) = layer.hc.as_ref().expect("qwen4exp layers carry hyper-connections");
            if let Some(ple) = &layer.ple {
                x = ple.forward(&x, &ids_host, slot, pos)?;
                if i < HC_DUMP_LAYERS {
                    layer_dump_bin(2000 + i, pos, &x)?;
                }
            }
            let (h, inject) = hc_attn.mix(&x)?;
            let h = h.to_dtype(out_dtype)?;
            let sel = match &layer.qsa {
                Some(qsa) => qsa.select(&h, slot, pos)?,
                None => None,
            };
            let h = self.run_mixer(layer, i, &h, hybrid_cache.get_mut(i), &recurrent_metadata, &mask.get(h.device()), ctx, conv_carry, sel.as_ref())?;
            x = q4x::hc_combine(&x, &h, &inject.expect("layer mixers inject"))?;
            if i < HC_DUMP_LAYERS {
                layer_dump_bin(1000 + i, pos, &x)?;
            }
            let (h, inject) = hc_ffn.mix(&x)?;
            let h = layer.ffn.forward(&h.to_dtype(out_dtype)?)?;
            x = q4x::hc_combine(&x, &h, &inject.expect("layer mixers inject"))?;
            if i < HC_DUMP_LAYERS {
                layer_dump_bin(i, pos, &x)?;
            }
        }
        drop(hybrid_cache);
        let x = x.to_device(&self.device)?;
        if self.mtp.is_some() {
            // the MTP head reads the streams before the final mixer
            self.mtp_after_trunk(input_ids, &x, ctx)?;
        }
        let (out, _) = head.mix(&x)?;
        out.to_dtype(out_dtype)
    }

    fn forward_trunk(
        &self,
        input_ids: &Tensor,
        ctx: &mut ModelForwardContext<'_>,
        conv_carry: bool,
    ) -> Result<Tensor> {
        if self.hc_head.is_some() {
            return self.forward_trunk_hc(input_ids, ctx, conv_carry);
        }
        let mut x = self.embed_with_images(input_ids, ctx)?;

        let mut hybrid_cache = self.cache.hybrid();
        let recurrent_metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            candle_core::Error::msg(
                "qwen35: hybrid recurrent metadata is required for the linear-attention layers",
            )
        })?;

        let mask = self.trunk_mask(input_ids, ctx, &hybrid_cache)?;

        let look = lookahead_depth();
        // decode: each residual add and the RMSNorm after it as one kernel (titan_add_rmsnorm), the next layer's input
        // norm carried over in `pending`
        #[cfg(feature = "cuda")]
        // prompt rows too (TITAN_ADD_NORM_PREFILL, default on): the kernel runs one block per row with rmsnorm_f32's
        // per-row order, and a prompt chunk's unfused cast_bf16_f32 + badd + rmsnorm + cast_f32_bf16 took ~0.55 ms of
        // each 2048-row layer, twice per layer
        let fuse = (x.dim(1)? == 1 || mistralrs_quant::titan_cfg::flag("TITAN_ADD_NORM_PREFILL", true))
            && x.device().is_cuda()
            && add_norm_on()
            && (0..self.layers.len()).all(|i| self.layer_device(i).same_device(&self.device));
        #[cfg(feature = "cuda")]
        if fuse {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::info!("titan trunk: fused residual add + RMSNorm (titan_add_rmsnorm) on"));
        }
        #[cfg(not(feature = "cuda"))]
        let fuse = false;
        let mut pending: Option<Tensor> = None;
        let nl = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(mapper) = &self.mapper {
                x = mapper.map(x, i)?;
            }
            let mut t = std::time::Instant::now();
            let residual = &x;
            let h = match pending.take() {
                Some(h) => h,
                None => layer.attn_norm.forward(&x)?,
            };
            let h = self.run_mixer(layer, i, &h, hybrid_cache.get_mut(i), &recurrent_metadata, &mask.get(h.device()), ctx, conv_carry, None)?;
            if h.dim(1)? == 1 {
                prof(if matches!(layer.mixer, Mixer::Attention(_)) { "d.attn" } else { "d.gdn" }, &self.device, &mut t);
            }
            let decode_row = h.dim(1)? == 1;
            let lookahead = matches!(layer.ffn, Ffn::Moe(_)) && look > 0 && decode_row;
            #[cfg(feature = "cuda")]
            if fuse && !lookahead {
                let (x_attn, h) = add_rmsnorm(&h, residual, &layer.post_attention_norm)?;
                let d = layer.ffn.forward_native(&h)?;
                if i + 1 < nl {
                    let (xn, hn) = add_rmsnorm(&d, &x_attn, &self.layers[i + 1].attn_norm)?;
                    x = xn;
                    pending = Some(hn);
                } else {
                    x = (d.to_dtype(x_attn.dtype())? + x_attn)?;
                }
                prof("d.moe", &self.device, &mut t);
                self.tap(i, &x)?;
                continue;
            }
            let x_attn = (h + residual)?;
            if x_attn.dim(1)? > 1 {
                // mixer (attention / GDN) output, before the FFN: record 1000 + layer
                layer_dump_bin(1000 + i, ctx.seqlen_offsets().first().copied().unwrap_or(0), &x_attn)?;
            }
            let h = layer.post_attention_norm.forward(&x_attn)?;
            let h = match &layer.ffn {
                Ffn::Moe(moe) if lookahead => {
                    let preds = self.lookahead_preds(i, &x_attn, look)?;
                    prof("d.look", &self.device, &mut t);
                    moe.forward_lookahead(&h, &preds)?
                }
                _ => layer.ffn.forward(&h)?,
            };
            x = (h + x_attn)?;
            if x.dim(1)? == 1 {
                prof("d.moe", &self.device, &mut t);
            }
            if x.dim(1)? > 1 {
                layer_dump(i, &x)?;
                layer_dump_bin(i, ctx.seqlen_offsets().first().copied().unwrap_or(0), &x)?;
            }
            self.tap(i, &x)?;
        }

        drop(hybrid_cache);
        let base = ctx.seqlen_offsets().first().copied().unwrap_or(0);
        if let Some(probe) = &self.ub_probe {
            probe.after_trunk(base)?;
        }
        if let Some(d) = &self.dflash {
            match recurrent_metadata.state_indices_host().filter(|h| h.len() == 1) {
                Some(h) => d.finish_pass(h[0] as usize, base, true)?,
                None => d.discard(),
            }
        }
        if mtp_prof_on() && self.mtp.is_none() && x.dim(1)? == 1 {
            static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 256 == 255 {
                tracing::info!("titan prof: {}", prof_report());
            }
        }
        let x = x.to_device(&self.device)?;
        let x = self.norm.forward(&x)?;
        if self.mtp.is_some() {
            self.mtp_after_trunk(input_ids, &x, ctx)?;
        }
        Ok(x)
    }

    /// One layer's token mixer on its (normed) input `h`: full attention against its KV cache, or the GDN with its
    /// recurrent pool row(s) (zero-copy for a single decode slot).
    #[allow(clippy::too_many_arguments)]
    fn run_mixer(
        &self,
        layer: &DecoderLayer,
        i: usize,
        h: &Tensor,
        cache: Option<&mut HybridLayerCache>,
        recurrent_metadata: &RecurrentMetadata,
        mask: &AttentionMask,
        ctx: &mut ModelForwardContext<'_>,
        conv_carry: bool,
        sel: Option<&QsaSel>,
    ) -> Result<Tensor> {
        let h = h.clone();
        Ok(match (&layer.mixer, cache) {
            (Mixer::Attention(attn), Some(HybridLayerCache::Attention(kv_cache))) => {
                attn.forward(&h, mask, kv_cache, ctx, i, sel)?
            }
            (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                // Zero-copy decode: with one recurrent slot and one row, the pool row *is* the
                // state the GDN kernels update in place, so gathering it out and scattering it
                // back (a copy of the whole conv + recurrent state, per layer, per token) is
                // pure overhead. TITAN_GDN_DIRECT=0 restores the copy path.
                let direct_slot = if matches!(recurrent_metadata.batch_kind(), RecurrentBatchKind::Decode)
                    && mistralrs_quant::titan_cfg::flag("TITAN_GDN_DIRECT", true)
                {
                    recurrent_metadata
                        .state_indices_host()
                        .filter(|h| h.len() == 1)
                        .map(|h| h[0] as usize)
                } else {
                    None
                };
                if let Some(slot) = direct_slot {
                    let mut gdn_cache = GdnLayerCache {
                        conv_state: pool.conv_state_row(slot)?,
                        recurrent_state: pool.recurrent_state_row(slot)?,
                    };
                    let out = gdn.forward_with_conv_carry(
                        &to_dtype_narrowed(&h, self.gdn_dtype)?,
                        &mut gdn_cache,
                        recurrent_metadata.batch_kind(),
                        conv_carry,
                    )?;
                    out.to_dtype(DType::F32)?
                } else {
                    let indices = &pool_indices(recurrent_metadata.state_indices(), pool.device())?;
                    let mut gdn_cache = GdnLayerCache {
                        conv_state: pool.gather_conv_state(indices)?,
                        recurrent_state: pool.gather_recurrent_state(indices)?,
                    };
                    let out = gdn.forward_with_conv_carry(
                        &to_dtype_narrowed(&h, self.gdn_dtype)?,
                        &mut gdn_cache,
                        recurrent_metadata.batch_kind(),
                        conv_carry,
                    )?;
                    pool.scatter_conv_state_with_host_indices(
                        indices,
                        recurrent_metadata.state_indices_host(),
                        &gdn_cache.conv_state,
                    )?;
                    pool.scatter_recurrent_state_with_host_indices(
                        indices,
                        recurrent_metadata.state_indices_host(),
                        &gdn_cache.recurrent_state,
                    )?;
                    out.to_dtype(DType::F32)?
                }
            }
            _ => candle_core::bail!("qwen35: layer {i} cache kind does not match its mixer"),
        })
    }

    /// The causal mask of a trunk pass, mapped to the layer devices.
    fn trunk_mask(&self, input_ids: &Tensor, ctx: &ModelForwardContext<'_>, hybrid: &HybridCache) -> Result<DeviceMappedMask> {
        let fp8_tiles = self.device.is_cuda() && crate::kv_cache::cuda_kv_fp8();
        let mask = if input_ids.dim(1)? > 1 && (crate::titan_hostkv::enabled() || fp8_tiles) {
            // host-RAM KV attends positionally, and so does an F8E4M3 CUDA cache (tiled flash-prefill, causal over the
            // chunk's last rows); a (rows, keys) mask would cost 1 KiB of device memory per cached token
            AttentionMask::Custom(Tensor::zeros((1, 1), self.dtype, &self.device)?)
        } else if ctx.is_paged() {
            let cache = ForwardMaskCache::Paged(ctx.seqlen_offsets());
            CausalMasker.make_causal_mask(
                input_ids,
                &cache,
                self.dtype,
                &CausalMaskConfig::default(),
            )?
        } else {
            CausalMasker.make_causal_mask(
                input_ids,
                hybrid as &dyn PastKvLenCache,
                self.dtype,
                &CausalMaskConfig::default(),
            )?
        };
        let mask = if ctx.is_first_prompt_chunk() {
            mask
        } else {
            AttentionMask::None
        };
        let mask = match &self.mapper {
            Some(mapper) => DeviceMappedMask::new(mask, &**mapper)?,
            None => DeviceMappedMask::from_single(mask),
        };
        Ok(mask)
    }

    /// P1: the routing of layers `i + 1 ..= i + depth` predicted from layer `i`'s residual (after its
    /// mixer), each through that layer's own norm and router.
    fn lookahead_preds(&self, i: usize, x_attn: &Tensor, depth: usize) -> Result<Vec<(&Experts, usize, Tensor)>> {
        let mut out = Vec::new();
        for d in 1..=depth {
            let Some(next) = self.layers.get(i + d) else {
                break;
            };
            let Ffn::Moe(moe) = &next.ffn else {
                continue;
            };
            let h = next.post_attention_norm.forward(x_attn)?;
            let hidden = h.dim(D::Minus1)?;
            let flat = h.reshape(((), hidden))?.to_dtype(DType::F32)?;
            out.push((&moe.experts, d, moe.route(&flat)?.indices));
        }
        Ok(out)
    }

    /// qwen4exp `forward_verify`: a decode step plus its drafts `(1, n)` through the hyper-connection trunk. Attention
    /// rows take the verification path (flash-decode, no QSA mask, as the decode step past the threshold); the QSA
    /// indexer only appends its keys; PLE and QSA states rewind on their own after a rejection. GDN rows record their
    /// inputs for `SpecRollback` to replay.
    fn forward_verify_hc(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let (head, hc) = self.hc_head.as_ref().expect("checked by the caller");
        let (b, n) = input_ids.dims2()?;
        if b != 1 || n > q4x::STATE_REWIND {
            candle_core::bail!("qwen4exp: verification runs one sequence of at most {} rows, got {b} x {n}", q4x::STATE_REWIND);
        }
        let start = ctx.seqlen_offsets().first().copied().ok_or_else(|| candle_core::Error::msg("qwen4exp verify: missing seqlen offset"))?;
        let recurrent_metadata = ctx
            .recurrent_metadata()
            .cloned()
            .ok_or_else(|| candle_core::Error::msg("qwen4exp: hybrid recurrent metadata is required"))?;
        let slot = recurrent_metadata
            .state_indices_host()
            .and_then(|h| h.first().copied())
            .ok_or_else(|| candle_core::Error::msg("qwen4exp verify: missing recurrent slot"))? as usize;
        let flash_params = ctx.flash_params();
        let rows_positions = crate::pipeline::text_positions_tensor(&[start], n, &self.device)?;
        // replay only: state snapshots (gather + copies per row) ran out of memory beside the tiered experts
        let replay = true;
        let x0 = self.tok_embeddings.forward(input_ids, &self.device)?;
        let out_dtype = x0.dtype();
        let ids_host: Vec<u32> = input_ids.flatten_all()?.to_vec1()?;
        let mut x = q4x::hc_init(&x0, *hc)?;
        let mut hybrid_cache = self.cache.hybrid();
        let mut gdn_states = Vec::new();
        let mut gdn_replay = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(mapper) = &self.mapper {
                x = mapper.map(x, i)?;
            }
            let (hc_attn, hc_ffn) = layer.hc.as_ref().expect("qwen4exp layers carry hyper-connections");
            if let Some(ple) = &layer.ple {
                x = ple.forward(&x, &ids_host, slot, start)?;
            }
            let (h, inject) = hc_attn.mix(&x)?;
            let h = h.to_dtype(out_dtype)?;
            let sel = match &layer.qsa {
                Some(qsa) => qsa.select(&h, slot, start)?,
                None => None,
            };
            let h = match (&layer.mixer, hybrid_cache.get_mut(i)) {
                (Mixer::Attention(attn), Some(HybridLayerCache::Attention(kv_cache))) => {
                    attn.forward_decode_rows_sel(&h, kv_cache, &rows_positions, Some(flash_params), sel.as_ref())?
                }
                (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                    let indices = &pool_indices(recurrent_metadata.state_indices(), pool.device())?;
                    let host = recurrent_metadata.state_indices_host();
                    let mut gdn_cache = GdnLayerCache {
                        conv_state: pool.gather_conv_state(indices)?,
                        recurrent_state: pool.gather_recurrent_state(indices)?,
                    };
                    let input = to_dtype_narrowed(&h, self.gdn_dtype)?;
                    let out = if replay {
                        let mut rows = Vec::new();
                        let out = gdn.forward_decode_rows_tail(&input, &mut gdn_cache, &VERIFY_MATMULS, &mut |r, c, inputs| {
                            keep_row_zero(pool, indices, host, r, n, c, inputs, &mut rows)
                        })?;
                        gdn_replay.push((i, gdn.state_step(self.gdn_dtype), rows));
                        out
                    } else {
                        let mut snaps = Vec::with_capacity(n - 1);
                        let out = gdn.forward_decode_rows(&input, &mut gdn_cache, &VERIFY_MATMULS, &mut |r, c, _| {
                            if r + 1 < n {
                                snaps.push((c.conv_state.copy()?, c.recurrent_state.copy()?));
                            }
                            Ok(())
                        })?;
                        pool.scatter_conv_state_with_host_indices(indices, host, &gdn_cache.conv_state)?;
                        pool.scatter_recurrent_state_with_host_indices(indices, host, &gdn_cache.recurrent_state)?;
                        gdn_states.push((i, snaps));
                        out
                    };
                    out.to_dtype(DType::F32)?
                }
                _ => candle_core::bail!("qwen4exp: layer {i} cache kind does not match its mixer"),
            };
            x = q4x::hc_combine(&x, &h, &inject.expect("layer mixers inject"))?;
            let (h, inject) = hc_ffn.mix(&x)?;
            let h = layer.ffn.forward_rows(&h.to_dtype(out_dtype)?)?;
            x = q4x::hc_combine(&x, &h, &inject.expect("layer mixers inject"))?;
        }
        drop(hybrid_cache);
        let x = x.to_device(&self.device)?;
        let (out, _) = head.mix(&x)?;
        let logits = lin_rows(&self.output, &out.to_dtype(out_dtype)?.contiguous()?)?;
        let mut st = self.spec.lock().expect("spec state poisoned");
        st.last = Some((start, x.squeeze(0)?));
        let gdn = if replay { GdnRollback::Replay(gdn_replay) } else { GdnRollback::States(gdn_states) };
        st.verify = Some(VerifyRecord { start, rows: n, slot, gdn });
        Ok(logits)
    }

    /// Target forward of a decode step plus its staged drafts, `(1, n)` tokens at positions
    /// `start..start + n`. Every row reproduces the plain decode step bit for bit: each op runs on one
    /// row with the decode kernels (so the mmvq/cuBLAS/GDN kernel choice is the one-token choice),
    /// except the routed experts, which are row-independent and run batched. Leaves every row appended
    /// to the caches and records the GDN states after each row so that `SpecRollback` can keep any
    /// accepted prefix.
    fn forward_verify(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let (b, n) = input_ids.dims2()?;
        if b != 1 {
            candle_core::bail!("qwen35: speculative verification runs one sequence per step, got {b}");
        }
        let start = ctx
            .seqlen_offsets()
            .first()
            .copied()
            .ok_or_else(|| candle_core::Error::msg("qwen35 verify: missing seqlen offset"))?;
        let recurrent_metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            candle_core::Error::msg(
                "qwen35: hybrid recurrent metadata is required for the linear-attention layers",
            )
        })?;
        let slot = recurrent_metadata
            .state_indices_host()
            .and_then(|h| h.first().copied())
            .ok_or_else(|| candle_core::Error::msg("qwen35 verify: missing recurrent slot"))?
            as usize;
        let flash_params = ctx.flash_params();
        // one upload per step: a host-to-device copy waits for the stream, so a per-layer one drained the GPU queue
        // ahead of every attention layer's projections
        let rows_positions = crate::pipeline::text_positions_tensor(&[start], n, &self.device)?;
        let positions = if mtp_verify_rowwise() {
            (0..n).map(|r| rows_positions.narrow(0, r, 1)).collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let gdn_direct = mistralrs_quant::titan_cfg::flag("TITAN_GDN_DIRECT", true);

        let mut x = self
            .tok_embeddings
            .forward(input_ids, &self.device)?
            .to_dtype(DType::F32)?;
        let mut hybrid_cache = self.cache.hybrid();
        let mut gdn_states = Vec::new();
        // longer verifications (context lookup drafts) keep row inputs to replay: their state copies do not fit
        let replay = n > SNAPSHOT_MAX_ROWS;
        let mut gdn_replay = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(mapper) = &self.mapper {
                x = mapper.map(x, i)?;
            }
            if !mtp_verify_rowwise() {
                let mut t = std::time::Instant::now();
                let h = layer.attn_norm.forward(&x)?;
                let h = match (&layer.mixer, hybrid_cache.get_mut(i)) {
                    (Mixer::Attention(attn), Some(HybridLayerCache::Attention(kv_cache))) => {
                        attn.forward_decode_rows(&h, kv_cache, &rows_positions, Some(flash_params))?
                    }
                    (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                        let indices = &pool_indices(recurrent_metadata.state_indices(), pool.device())?;
                        // the slot's pool rows themselves, as the decode step takes them (TITAN_GDN_DIRECT): the
                        // kernels update them in place, where a gather and a scatter copied ~3 MiB each per layer
                        let mut gdn_cache = if gdn_direct && !replay {
                            GdnLayerCache {
                                conv_state: pool.conv_state_row(slot)?,
                                recurrent_state: pool.recurrent_state_row(slot)?,
                            }
                        } else {
                            GdnLayerCache {
                                conv_state: pool.gather_conv_state(indices)?,
                                recurrent_state: pool.gather_recurrent_state(indices)?,
                            }
                        };
                        let host = recurrent_metadata.state_indices_host();
                        if replay {
                            let mut rows = Vec::new();
                            let out = gdn.forward_decode_rows_tail(
                                &to_dtype_narrowed(&h, self.gdn_dtype)?,
                                &mut gdn_cache,
                                &VERIFY_MATMULS,
                                &mut |r, c, inputs| keep_row_zero(pool, indices, host, r, n, c, inputs, &mut rows),
                            )?;
                            gdn_replay.push((i, gdn.state_step(self.gdn_dtype), rows));
                            out.to_dtype(DType::F32)?
                        } else {
                            // one sequence copies its states (~150 MiB in all, the fastest rollback); a batch
                            // replays rows instead (forward_ragged), where the copies do not fit next to a prefill
                            let mut snaps = Vec::with_capacity(n - 1);
                            let out = gdn.forward_decode_rows(
                                &to_dtype_narrowed(&h, self.gdn_dtype)?,
                                &mut gdn_cache,
                                &VERIFY_MATMULS,
                                &mut |r, c, _| {
                                    if r + 1 < n {
                                        // the recurrent state is updated in place by the next row: copy it
                                        snaps.push((c.conv_state.copy()?, c.recurrent_state.copy()?));
                                    }
                                    Ok(())
                                },
                            )?;
                            if !gdn_direct {
                                pool.scatter_conv_state_with_host_indices(indices, host, &gdn_cache.conv_state)?;
                                pool.scatter_recurrent_state_with_host_indices(indices, host, &gdn_cache.recurrent_state)?;
                            }
                            gdn_states.push((i, snaps));
                            out.to_dtype(DType::F32)?
                        }
                    }
                    _ => candle_core::bail!("qwen35: layer {i} cache kind does not match its mixer"),
                };
                prof(
                    if matches!(layer.mixer, Mixer::Attention(_)) { "v.attn" } else { "v.gdn" },
                    &self.device,
                    &mut t,
                );
                let x_attn = (h + &x)?;
                let h = layer.post_attention_norm.forward(&x_attn)?;
                let h = layer.ffn.forward_rows(&h)?;
                x = (h + x_attn)?;
                prof("v.moe", &self.device, &mut t);
                self.tap(i, &x)?;
                continue;
            }
            let mut x_attn_rows = Vec::with_capacity(n);
            match (&layer.mixer, hybrid_cache.get_mut(i)) {
                (Mixer::Attention(attn), Some(HybridLayerCache::Attention(kv_cache))) => {
                    for (r, pos) in positions.iter().enumerate() {
                        let residual = x.narrow(1, r, 1)?;
                        let h = layer.attn_norm.forward(&residual)?;
                        let pos = pos.to_device(h.device())?;
                        let h = attn.forward_eager(
                            &h,
                            &AttentionMask::None,
                            kv_cache,
                            &pos,
                            Some(flash_params),
                        )?;
                        x_attn_rows.push((h + &residual)?);
                    }
                }
                (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                    let indices = &pool_indices(recurrent_metadata.state_indices(), pool.device())?;
                    let mut gdn_cache = GdnLayerCache {
                        conv_state: pool.gather_conv_state(indices)?,
                        recurrent_state: pool.gather_recurrent_state(indices)?,
                    };
                    let mut snaps = Vec::with_capacity(n - 1);
                    for r in 0..n {
                        let residual = x.narrow(1, r, 1)?;
                        let h = layer.attn_norm.forward(&residual)?;
                        let out = gdn.forward(
                            &to_dtype_narrowed(&h, self.gdn_dtype)?,
                            &mut gdn_cache,
                            RecurrentBatchKind::Decode,
                        )?;
                        if r + 1 < n {
                            // the recurrent state is updated in place by the next row: copy it
                            snaps.push((gdn_cache.conv_state.copy()?, gdn_cache.recurrent_state.copy()?));
                        }
                        x_attn_rows.push((out.to_dtype(DType::F32)? + &residual)?);
                    }
                    pool.scatter_conv_state_with_host_indices(
                        indices,
                        recurrent_metadata.state_indices_host(),
                        &gdn_cache.conv_state,
                    )?;
                    pool.scatter_recurrent_state_with_host_indices(
                        indices,
                        recurrent_metadata.state_indices_host(),
                        &gdn_cache.recurrent_state,
                    )?;
                    gdn_states.push((i, snaps));
                }
                _ => candle_core::bail!("qwen35: layer {i} cache kind does not match its mixer"),
            }
            let h = x_attn_rows
                .iter()
                .map(|row| layer.post_attention_norm.forward(row))
                .collect::<Result<Vec<_>>>()?;
            let h = layer.ffn.forward_rows(&Tensor::cat(&h, 1)?)?;
            x = (h + Tensor::cat(&x_attn_rows, 1)?)?;
            self.tap(i, &x)?;
        }
        drop(hybrid_cache);
        if let Some(d) = &self.dflash {
            d.finish_pass(slot, start, false)?;
        }

        let x = x.to_device(&self.device)?;
        let (normed, logits) = if mtp_verify_rowwise() {
            let mut normed = Vec::with_capacity(n);
            let mut logits = Vec::with_capacity(n);
            for r in 0..n {
                let row = self.norm.forward(&x.narrow(1, r, 1)?)?;
                logits.push(self.output.forward(&row.contiguous()?)?);
                normed.push(row);
            }
            (Tensor::cat(&normed, 1)?, Tensor::cat(&logits, 1)?)
        } else {
            let normed = self.norm.forward(&x)?;
            let logits = lin_rows(&self.output, &normed.contiguous()?)?;
            (normed, logits)
        };
        {
            let mut st = self.spec.lock().expect("spec state poisoned");
            st.last = Some((start, normed.squeeze(0)?));
            let gdn = if replay { GdnRollback::Replay(gdn_replay) } else { GdnRollback::States(gdn_states) };
            st.verify = Some(VerifyRecord { start, rows: n, slot, gdn });
        }
        Ok(logits)
    }

    /// A decode step of several sequences whose host attention caches are kept apart (`HybridCache::ragged`):
    /// each sequence's `n` rows (its last token, then any staged drafts) equal its own batch-1 step row for row,
    /// while the weight matmuls run once for the batch. Leaves every sequence's MTP rows and, for a
    /// verification, its recurrent states per row for the rollback.
    fn forward_ragged(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let (b, n) = input_ids.dims2()?;
        let starts = ctx.seqlen_offsets().to_vec();
        let recurrent_metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            candle_core::Error::msg("qwen35: hybrid recurrent metadata is required for the linear-attention layers")
        })?;
        let slots: Vec<usize> = recurrent_metadata
            .state_indices_host()
            .ok_or_else(|| candle_core::Error::msg("qwen35 batched decode: missing recurrent slots"))?
            .iter()
            .map(|&s| s as usize)
            .collect();
        if starts.len() != b || slots.len() != b {
            candle_core::bail!("qwen35 batched decode: {b} rows, {} offsets, {} slots", starts.len(), slots.len());
        }
        let mut x = self.embed_with_images(input_ids, ctx)?;
        let mut hybrid_cache = self.cache.hybrid();
        let hc = &mut *hybrid_cache;
        let ragged = hc
            .ragged
            .as_mut()
            .ok_or_else(|| candle_core::Error::msg("qwen35 batched decode: no per-sequence caches"))?;
        if ragged.len() != b {
            candle_core::bail!("qwen35 batched decode: {b} rows over {} sequence caches", ragged.len());
        }
        // one-token rows match the batch-1 decode step's matmuls, verification rows its verification's
        let (lin, mm): (LinRows, &DecodeMatmuls) =
            if n == 1 { (lin_rows_decode, &DECODE_MATMULS) } else { (lin_rows, &VERIFY_MATMULS) };
        // every sequence's RoPE positions in one upload per step (an upload waits for the stream)
        let all_positions = crate::pipeline::text_positions_tensor(&starts, n, &self.device)?;
        let positions = (0..b).map(|s| all_positions.narrow(0, s * n, n)).collect::<Result<Vec<_>>>()?;
        let mut gdn_record = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(mapper) = &self.mapper {
                x = mapper.map(x, i)?;
            }
            let h = layer.attn_norm.forward(&x)?;
            let h = match (&layer.mixer, hc.caches.get_mut(i)) {
                (Mixer::Attention(attn), Some(HybridLayerCache::Attention(_))) => {
                    let mut kvs = ragged
                        .iter_mut()
                        .map(|(id, kv)| {
                            kv[i].as_mut().ok_or_else(|| {
                                candle_core::Error::msg(format!("qwen35: sequence {id} has no cache for layer {i}"))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    attn.forward_decode_rows_many(&h, &mut kvs, &positions, lin)?
                }
                (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                    let indices = &pool_indices(recurrent_metadata.state_indices(), pool.device())?;
                    let mut gdn_cache = GdnLayerCache {
                        conv_state: pool.gather_conv_state(indices)?,
                        recurrent_state: pool.gather_recurrent_state(indices)?,
                    };
                    let host = recurrent_metadata.state_indices_host();
                    let mut rows = Vec::with_capacity(n - 1);
                    let out = gdn.forward_decode_rows_tail(
                        &to_dtype_narrowed(&h, self.gdn_dtype)?,
                        &mut gdn_cache,
                        mm,
                        &mut |r, c, inputs| keep_row_zero(pool, indices, host, r, n, c, inputs, &mut rows),
                    )?;
                    if n == 1 {
                        pool.scatter_conv_state_with_host_indices(indices, host, &gdn_cache.conv_state)?;
                        pool.scatter_recurrent_state_with_host_indices(indices, host, &gdn_cache.recurrent_state)?;
                    }
                    gdn_record.push((i, gdn.state_step(self.gdn_dtype), rows));
                    out.to_dtype(DType::F32)?
                }
                _ => candle_core::bail!("qwen35: layer {i} cache kind does not match its mixer"),
            };
            let x_attn = (h + &x)?;
            let h = layer.post_attention_norm.forward(&x_attn)?;
            // every FFN row is independent: the sequences' rows go through as one batch-1 verification's
            let h = layer.ffn.forward_rows(&h.reshape((1, b * n, ()))?)?.reshape((b, n, ()))?;
            x = (h + x_attn)?;
        }
        drop(hybrid_cache);

        let x = x.to_device(&self.device)?;
        let normed = self.norm.forward(&x)?;
        let logits = lin(&self.output, &normed.reshape((1, b * n, ()))?.contiguous()?)?.reshape((b, n, ()))?;
        if self.mtp.is_some() {
            let mut st = self.spec.lock().expect("spec state poisoned");
            for (s, &slot) in slots.iter().enumerate() {
                st.switch_to(slot);
                st.last = Some((starts[s], normed.narrow(0, s, 1)?.squeeze(0)?));
                st.verify = if n > 1 {
                    let gdn = gdn_record
                        .iter()
                        .map(|(layer, step, rows)| {
                            let rows = rows.iter().map(|r| r.batch_row(s)).collect::<Result<Vec<_>>>()?;
                            Ok((*layer, step.clone(), rows))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Some(VerifyRecord { start: starts[s], rows: n, slot, gdn: GdnRollback::Replay(gdn) })
                } else {
                    None
                };
            }
        }
        Ok(logits)
    }

    /// After a trunk forward: keep the final-normed hidden rows for the MTP head and, for a prompt
    /// chunk, run the MTP block over it so its KV cache covers every prompt position (llama.cpp's
    /// draft-mtp `process()` hook: MTP position p pairs token x_p with trunk hidden h_{p-1}).
    fn mtp_after_trunk(
        &self,
        input_ids: &Tensor,
        normed: &Tensor,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<()> {
        let Some(mtp) = &self.mtp else {
            return Ok(());
        };
        let mut st = self.spec.lock().expect("spec state poisoned");
        let (b, n) = input_ids.dims2()?;
        let start = ctx.seqlen_offsets().first().copied().unwrap_or(0);
        if b != 1 {
            st.last = None;
            st.mtp_valid = false;
            return Ok(());
        }
        let hidden = normed.squeeze(0)?.to_dtype(DType::F32)?;
        st.last = Some((start, hidden.clone()));
        if matches!(ctx.recurrent_batch_kind(), Some(RecurrentBatchKind::Decode)) {
            return Ok(()); // the draft step catches the MTP cache up with the accepted rows
        }
        if start == 0 {
            if st.stats.steps > 0 || mtp_prof_wall() || mtp_prof_on() {
                log_mtp_stats(&st.stats);
            }
            st.mtp_kv = Some(KvCache::new_normal(
                2,
                self.max_seq_len,
                crate::kv_cache::NormalCache::CACHE_GROW_SIZE,
            ));
            st.mtp_len = 0;
            st.pending = None;
            st.mtp_valid = true;
        }
        let h_prev0 = match &st.pending {
            _ if start == 0 => Tensor::zeros((1, hidden.dim(1)?), DType::F32, hidden.device())?,
            Some((pos, h)) if *pos + 1 == start => h.clone(),
            _ => {
                st.mtp_valid = false;
                return Ok(());
            }
        };
        if !st.mtp_valid || st.mtp_len != start {
            st.mtp_valid = false;
            return Ok(());
        }
        let h_prev = if n > 1 {
            Tensor::cat(&[h_prev0, hidden.narrow(0, 0, n - 1)?], 0)?
        } else {
            h_prev0
        };
        let mut kv = st.mtp_kv.take().expect("mtp kv");
        let len0 = kv.current_seq_len();
        let mut res = self.mtp_forward(mtp, &mut kv, input_ids, &h_prev, start, false);
        // the head runs last in a prompt step, at its fullest (most fragmented) pool: retry once on freed workspaces,
        // then give up only this sequence's drafts (until its next prompt), not the request, whose trunk output is done
        if res.as_ref().is_err_and(crate::titan_swap::is_oom) {
            kv.set_len(len0)?;
            crate::titan_swap::release_workspaces_and_trim(&self.device);
            res = self.mtp_forward(mtp, &mut kv, input_ids, &h_prev, start, false);
            if res.is_ok() {
                tracing::info!("titan mtp: draft head caught up at {start} ({n} rows) after releasing workspaces");
            }
        }
        st.mtp_kv = Some(kv);
        if let Err(e) = res {
            if !crate::titan_swap::is_oom(&e) {
                return Err(e);
            }
            tracing::warn!("titan mtp: out of memory catching the draft head up at {start} ({n} rows); drafts off for this sequence");
            st.mtp_valid = false;
            return Ok(());
        }
        st.mtp_len = start + n;
        st.pending = Some((start + n - 1, hidden.narrow(0, n - 1, 1)?));
        Ok(())
    }

    /// One MTP block pass over `tokens` `(1, m)` at positions `start..start + m`, `h_prev` `(m, hidden)`
    /// the trunk (or previous MTP step) hidden paired with each token. Returns the last row's draft
    /// logits (when asked) and its head-normed hidden `(1, hidden)`.
    fn mtp_forward(
        &self,
        mtp: &MtpBlock,
        kv: &mut KvCache,
        tokens: &Tensor,
        h_prev: &Tensor,
        start: usize,
        want_logits: bool,
    ) -> Result<(Option<Tensor>, Tensor)> {
        if let Some(q) = &mtp.hc {
            return self.mtp_forward_hc(mtp, q, kv, tokens, h_prev, start, want_logits);
        }
        let m = tokens.dim(1)?;
        let e = mtp
            .embed
            .as_ref()
            .unwrap_or(&self.tok_embeddings)
            .forward(tokens, &self.device)?
            .to_dtype(DType::F32)?;
        let e = mtp.enorm.forward(&e)?;
        let h = mtp.hnorm.forward(&h_prev.unsqueeze(0)?.to_dtype(DType::F32)?)?;
        let x = mtp.eh_proj.forward(&Tensor::cat(&[e, h], D::Minus1)?.contiguous()?)?;

        let past = [kv.current_seq_len()];
        let past: &[usize] = &past;
        // a prompt chunk that flash-prefill takes needs no mask tensor: at 2048 rows and 37k keys the
        // (rows, keys) mask would hold 150 MiB through the MTP layer; `attend` checks the placeholder is unused
        let mask = if m > MTP_CATCHUP_MAX_ROWS && crate::attention::flash_prefill_wanted(m, past[0] + m) {
            AttentionMask::Custom(Tensor::zeros((1, 1), self.dtype, &self.device)?)
        } else {
            CausalMasker.make_causal_mask(
                tokens,
                &past as &dyn PastKvLenCache,
                self.dtype,
                &CausalMaskConfig::default(),
            )?
        };
        let positions = crate::pipeline::text_positions_tensor(&[start], m, &self.device)?;
        let h = mtp.attn_norm.forward(&x)?;
        // catch-up over accepted tokens (2..=MTP_CATCHUP_MAX_ROWS rows, not a prompt chunk) at or above the
        // flash-decode threshold: the rows path instead of the masked eager attention; a draft only steers acceptance
        let h = if (2..=MTP_CATCHUP_MAX_ROWS).contains(&m)
            && crate::attention::flash_decode_min_kv().is_some_and(|t| past[0] + m >= t)
        {
            mtp.attn.forward_decode_rows(&h, kv, &positions, None)?
        } else {
            mtp.attn.forward_eager(&h, &mask, kv, &positions, None)?
        };
        let x_attn = (h + x)?;
        let h = mtp.post_attention_norm.forward(&x_attn)?;
        #[cfg(feature = "cuda")]
        let grouped = match &mtp.ffn {
            Ffn::Moe(moe) if m >= MTP_GROUPED_MIN_ROWS => moe.forward_grouped_pieces(&h)?,
            _ => None,
        };
        #[cfg(not(feature = "cuda"))]
        let grouped = None;
        let h = match grouped {
            Some(h) => h,
            None => mtp.ffn.forward(&h)?,
        };
        let x = (h + x_attn)?;
        let last = mtp.head_norm.forward(&x.narrow(1, m - 1, 1)?)?;
        let logits = if want_logits {
            Some(self.output.forward(&last.contiguous()?)?.flatten_all()?)
        } else {
            None
        };
        Ok((logits, last.squeeze(0)?))
    }

    /// The MTP block's attention over `kv` for `h` `(1, m, hidden)` at `start..start + m` (causal; a prompt chunk
    /// that flash-prefill takes gets the placeholder mask, catch-up rows past the flash-decode threshold the rows path).
    fn mtp_attend(&self, mtp: &MtpBlock, kv: &mut KvCache, tokens: &Tensor, h: &Tensor, start: usize) -> Result<Tensor> {
        let m = tokens.dim(1)?;
        let past = [kv.current_seq_len()];
        let past: &[usize] = &past;
        let mask = if m > MTP_CATCHUP_MAX_ROWS && crate::attention::flash_prefill_wanted(m, past[0] + m) {
            AttentionMask::Custom(Tensor::zeros((1, 1), self.dtype, &self.device)?)
        } else {
            CausalMasker.make_causal_mask(tokens, &past as &dyn PastKvLenCache, self.dtype, &CausalMaskConfig::default())?
        };
        let positions = crate::pipeline::text_positions_tensor(&[start], m, &self.device)?;
        if (2..=MTP_CATCHUP_MAX_ROWS).contains(&m) && crate::attention::flash_decode_min_kv().is_some_and(|t| past[0] + m >= t) {
            mtp.attn.forward_decode_rows(h, kv, &positions, None)
        } else {
            mtp.attn.forward_eager(h, &mask, kv, &positions, None)
        }
    }

    /// qwen4exp `mtp_forward`: `h_prev` `(m, hc * hidden)` are trunk (or previous MTP step) streams; returns the last
    /// row's draft logits (when asked) and its streams `(1, hc * hidden)`. Attention is dense causal, as the trunk's
    /// decode and verification rows run it (flash-decode past the threshold takes no QSA mask).
    #[allow(clippy::too_many_arguments)]
    fn mtp_forward_hc(
        &self,
        mtp: &MtpBlock,
        q: &MtpHc,
        kv: &mut KvCache,
        tokens: &Tensor,
        h_prev: &Tensor,
        start: usize,
        want_logits: bool,
    ) -> Result<(Option<Tensor>, Tensor)> {
        let m = tokens.dim(1)?;
        let raw = mtp.embed.as_ref().unwrap_or(&self.tok_embeddings).forward(tokens, &self.device)?;
        let dt = raw.dtype();
        let e = mtp.enorm.forward(&raw.to_dtype(DType::F32)?)?;
        let width = e.dim(D::Minus1)?;
        let hn = q4x::grouped_rms(&h_prev.unsqueeze(0)?.to_dtype(DType::F32)?, &q.hnorm, q.hc, q.eps)?;
        let cat = Tensor::cat(&[e.unsqueeze(2)?.repeat((1, 1, q.hc, 1))?, hn.reshape((1, m, q.hc, width))?], D::Minus1)?;
        let proj = mtp.eh_proj.forward(&cat.reshape((1, m * q.hc, 2 * width))?.contiguous()?)?;
        let mut x = proj.to_dtype(DType::F32)?.reshape((1, m, q.hc * width))?;
        let (h, inject) = q.attn.mix(&x)?;
        let a = self.mtp_attend(mtp, kv, tokens, &h.to_dtype(dt)?, start)?;
        x = q4x::hc_combine(&x, &a, &inject.expect("hc_attn injects"))?;
        let (h, inject) = q.ffn.mix(&x)?;
        let f = mtp.ffn.forward(&h.to_dtype(dt)?)?;
        x = q4x::hc_combine(&x, &f, &inject.expect("hc_ffn injects"))?;
        let last = x.narrow(1, m - 1, 1)?;
        let logits = if want_logits {
            let (o, _) = q.head.mix(&last)?;
            Some(self.output.forward(&o.to_dtype(dt)?.contiguous()?)?.flatten_all()?)
        } else {
            None
        };
        Ok((logits, last.squeeze(0)?))
    }

    /// Whether this forward runs as piecewise CUDA graphs: `TITAN_CUDA_GRAPHS=1`, one decode row of one
    /// sequence, unpaged attention, one device, MoE in every layer, no router lookahead.
    #[cfg(feature = "cuda")]
    fn graphable_decode(&self, input_ids: &Tensor, ctx: &ModelForwardContext<'_>) -> Result<bool> {
        if self.hc_head.is_some() || !super::titan_graph::enabled() || input_ids.dims2()? != (1, 1) || !self.device.is_cuda() {
            return Ok(false);
        }
        if !matches!(ctx.recurrent_batch_kind(), Some(RecurrentBatchKind::Decode)) || ctx.is_paged() {
            return Ok(false);
        }
        Ok(self.graph_model_ok())
    }

    /// CUDA OOM recovery: destroy the captured decode segments.
    #[cfg(feature = "cuda")]
    pub(crate) fn reset_graphs(&self) {
        self.graphs.clear();
    }

    /// The step-invariant part of `graphable_decode` (checked once).
    #[cfg(feature = "cuda")]
    fn graph_model_ok(&self) -> bool {
        static STATIC_OK: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
        *STATIC_OK.get_or_init(|| {
            let one_device = self.mapper.as_ref().is_none_or(|m| m.get_unique_devices().len() == 1);
            // A dense qwen35 has no router and no experts: its FFN is captureable too (see
            // forward_trunk_graphed_dense). A model that mixes the two is not supported.
            let mixers_ok = self.layers.iter().all(|l| match &l.mixer {
                Mixer::Attention(a) => a.paged_attn.is_none(),
                Mixer::Linear(_) => true,
            });
            let layers_ok = mixers_ok && (self.all_moe() || (self.all_dense() && Self::dense_graphs_enabled()));
            // host-RAM KV attends on the CPU between segments, outside any capture: the dense graphed paths
            // (`forward_trunk_graphed_dense`, `forward_verify_graphed_dense`) run every attention eagerly between their
            // segments (append, then the device, split or host attend), so only the MoE paths exclude it
            let host_ok = !crate::titan_hostkv::enabled() || self.all_dense();
            let ok = one_device && layers_ok && lookahead_depth() == 0 && host_ok;
            if ok {
                tracing::info!("titan graphs: piecewise CUDA graphs for batch-1 decode on");
            } else {
                // say which condition failed: "unsupported model setup" left the audit tracing code
                let mut why = Vec::new();
                if !one_device {
                    why.push("layers span more than one device");
                }
                if !mixers_ok {
                    why.push("paged attention");
                }
                if mixers_ok && !self.all_moe() && !self.all_dense() {
                    why.push("mixed MoE and dense layers");
                }
                if self.all_dense() && !Self::dense_graphs_enabled() {
                    why.push("a dense model needs TITAN_DENSE_GRAPHS=1");
                }
                if lookahead_depth() != 0 {
                    why.push("TITAN_TIERED_LOOKAHEAD is set");
                }
                if !host_ok {
                    why.push("host-RAM KV (TITAN_KV_HOST; TITAN_HOST_GRAPHS covers verification only)");
                }
                tracing::warn!("titan graphs: TITAN_CUDA_GRAPHS=1 but batch-1 decode graphs are off: {}", why.join("; "));
            }
            ok
        })
    }

    /// The previous layer's MoE output added to its residual (`MoeBlock::forward_lookahead` after the
    /// routed experts, then the trunk's residual add): `carry` = `[x_attn, flat, routed, weights]`, or
    /// `[x]` before the first layer.
    #[cfg(feature = "cuda")]
    fn graph_layer_input(&self, i: usize, carry: &[Tensor]) -> Result<Tensor> {
        if i == 0 {
            return Ok(carry[0].clone());
        }
        let Ffn::Moe(moe) = &self.layers[i - 1].ffn else {
            candle_core::bail!("qwen35 graphs: layer {} is not MoE", i - 1);
        };
        let (x_attn, flat, routed, weights) = (&carry[0], &carry[1], &carry[2], &carry[3]);
        moe.combine_residual(flat, routed, weights, x_attn)
    }

    /// After a mixer: the residual add, the FFN norm and the router, `[x_attn, flat, ids, weights]`.
    #[cfg(feature = "cuda")]
    fn graph_route(&self, i: usize, mixer_out: Tensor, residual: &Tensor) -> Result<Vec<Tensor>> {
        let layer = &self.layers[i];
        let Ffn::Moe(moe) = &layer.ffn else {
            candle_core::bail!("qwen35 graphs: layer {i} is not MoE");
        };
        let x_attn = (mixer_out + residual)?;
        let h = layer.post_attention_norm.forward(&x_attn)?;
        let hidden = h.dim(D::Minus1)?;
        let flat = h.reshape(((), hidden))?.to_dtype(DType::F32)?;
        let topk = moe.route(&flat)?;
        Ok(vec![x_attn, flat, topk.indices, topk.values])
    }

    /// `forward_trunk` of one decode row as piecewise CUDA graphs (`titan_graph`): per layer, one
    /// graph from the previous layer's combine through this layer's router top-k (full-attention
    /// layers: one up to q/k/v, the KV append and attention eager, one after), the routed experts
    /// eager in between (their routing-id sync and CPU misses cannot be captured), and a last graph for
    /// the final combine and norm. The same ops as `forward_trunk`, so the output is bit-identical.
    #[cfg(feature = "cuda")]
    fn forward_trunk_graphed(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        use super::titan_graph::{dptr, SegKey};
        let g = &self.graphs;
        let x = self
            .tok_embeddings
            .forward(input_ids, &self.device)?
            .to_dtype(DType::F32)?;
        let mut hybrid_cache = self.cache.hybrid();
        let recurrent_metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            candle_core::Error::msg("qwen35: hybrid recurrent metadata is required for the linear-attention layers")
        })?;
        let mask = CausalMasker.make_causal_mask(
            input_ids,
            &*hybrid_cache as &dyn PastKvLenCache,
            self.dtype,
            &CausalMaskConfig::default(),
        )?;
        let mask = if ctx.is_first_prompt_chunk() { mask } else { AttentionMask::None };
        let masked = !matches!(mask, AttentionMask::None);
        let positions = ctx
            .text_positions(&self.device, 1)?
            .ok_or_else(|| candle_core::Error::msg("missing RoPE positions"))?
            .clone();
        let flash_params = ctx.flash_params();
        let indices = recurrent_metadata.state_indices().clone();
        let slot = recurrent_metadata
            .state_indices_host()
            .and_then(|h| h.first().copied())
            .ok_or_else(|| candle_core::Error::msg("qwen35 graphs: missing recurrent slot"))? as u64;

        let mut carry = vec![x];
        let mut skip_until = 0usize;
        for (i, layer) in self.layers.iter().enumerate() {
            if i < skip_until {
                continue;
            }
            let Ffn::Moe(moe) = &layer.ffn else {
                candle_core::bail!("qwen35 graphs: layer {i} is not MoE");
            };
            // the routed experts inside the layer's segment when they run on the stream alone (doorbell): one graph per
            // layer instead of a graph, the eager expert launches and another graph
            let in_graph = moe.experts.graph_capturable();
            // TITAN_GRAPH_RUNS (default on): consecutive GDN layers with captured experts are one segment, so the
            // layers between two attention layers launch as one graph without the per-segment output and input copies
            if in_graph && graph_runs() && matches!(layer.mixer, Mixer::Linear(_)) {
                let mut j = i + 1;
                while j < self.layers.len()
                    && matches!(self.layers[j].mixer, Mixer::Linear(_))
                    && matches!(&self.layers[j].ffn, Ffn::Moe(m) if m.experts.graph_capturable())
                {
                    j += 1;
                }
                if j - i > 1 {
                    let mut extra = vec![slot, j as u64];
                    let mut pools = Vec::with_capacity(j - i);
                    for c in hybrid_cache.caches[i..j].iter_mut() {
                        let HybridLayerCache::Recurrent(p) = c else {
                            candle_core::bail!("qwen35 graphs: GDN layer without a recurrent cache");
                        };
                        extra.push(dptr(&p.conv_state)?);
                        extra.push(dptr(&p.recurrent_state)?);
                        pools.push(p);
                    }
                    let mut inputs: Vec<&Tensor> = carry.iter().collect();
                    inputs.push(&indices);
                    let batch_kind = recurrent_metadata.batch_kind();
                    let host = recurrent_metadata.state_indices_host();
                    let out = g.run(SegKey { tag: "gdn.run", layer: i, extra }, &inputs, |ins| {
                        let (carry_in, idx) = ins.split_at(ins.len() - 1);
                        let mut c: Vec<Tensor> = carry_in.to_vec();
                        for (k, pool) in (i..j).zip(pools.iter_mut()) {
                            let lk = &self.layers[k];
                            let (Mixer::Linear(gdn), Ffn::Moe(mk)) = (&lk.mixer, &lk.ffn) else {
                                candle_core::bail!("qwen35 graphs: layer {k} is not a GDN MoE layer");
                            };
                            let x = self.graph_layer_input(k, &c)?;
                            let h = lk.attn_norm.forward(&x)?;
                            let mut gdn_cache = GdnLayerCache {
                                conv_state: pool.gather_conv_state(&idx[0])?,
                                recurrent_state: pool.gather_recurrent_state(&idx[0])?,
                            };
                            let o = gdn.forward_with_conv_carry(&to_dtype_narrowed(&h, self.gdn_dtype)?, &mut gdn_cache, batch_kind, false)?;
                            pool.scatter_conv_state_with_host_indices(&idx[0], host, &gdn_cache.conv_state)?;
                            pool.scatter_recurrent_state_with_host_indices(&idx[0], host, &gdn_cache.recurrent_state)?;
                            let r = self.graph_route(k, o.to_dtype(DType::F32)?, &x)?;
                            let (flat, ids) = (&r[1], &r[2]);
                            let (rows, hidden) = flat.dims2()?;
                            let routed = mk.experts.forward_lookahead(&flat.reshape((rows, 1, hidden))?, ids, &[])?;
                            c = vec![r[0].clone(), flat.clone(), routed, r[3].clone()];
                        }
                        Ok(c)
                    })?;
                    carry = out;
                    skip_until = j;
                    continue;
                }
            }
            let experts_in = |r: Vec<Tensor>| -> Result<Vec<Tensor>> {
                if !in_graph {
                    return Ok(r);
                }
                let (flat, ids) = (&r[1], &r[2]);
                let (rows, hidden) = flat.dims2()?;
                let routed = moe.experts.forward_lookahead(&flat.reshape((rows, 1, hidden))?, ids, &[])?;
                Ok(vec![r[0].clone(), flat.clone(), routed, r[3].clone()])
            };
            let routed_in = match (&layer.mixer, hybrid_cache.get_mut(i)) {
                (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                    let key = SegKey {
                        tag: "gdn",
                        layer: i,
                        extra: vec![slot, dptr(&pool.conv_state)?, dptr(&pool.recurrent_state)?],
                    };
                    let mut inputs: Vec<&Tensor> = carry.iter().collect();
                    inputs.push(&indices);
                    let batch_kind = recurrent_metadata.batch_kind();
                    let host = recurrent_metadata.state_indices_host();
                    g.run(key, &inputs, |ins| {
                        let (carry_in, idx) = ins.split_at(ins.len() - 1);
                        let x = self.graph_layer_input(i, carry_in)?;
                        let h = layer.attn_norm.forward(&x)?;
                        let mut gdn_cache = GdnLayerCache {
                            conv_state: pool.gather_conv_state(&idx[0])?,
                            recurrent_state: pool.gather_recurrent_state(&idx[0])?,
                        };
                        let out = gdn.forward_with_conv_carry(&to_dtype_narrowed(&h, self.gdn_dtype)?, &mut gdn_cache, batch_kind, false)?;
                        pool.scatter_conv_state_with_host_indices(&idx[0], host, &gdn_cache.conv_state)?;
                        pool.scatter_recurrent_state_with_host_indices(&idx[0], host, &gdn_cache.recurrent_state)?;
                        experts_in(self.graph_route(i, out.to_dtype(DType::F32)?, &x)?)
                    })?
                }
                (Mixer::Attention(attn), Some(HybridLayerCache::Attention(kv_cache))) => {
                    let mut inputs: Vec<&Tensor> = carry.iter().collect();
                    inputs.push(&positions);
                    let pre = g.run(SegKey { tag: "attn.pre", layer: i, extra: vec![] }, &inputs, |ins| {
                        let (carry_in, pos) = ins.split_at(ins.len() - 1);
                        let x = self.graph_layer_input(i, carry_in)?;
                        let h = layer.attn_norm.forward(&x)?;
                        let (q, k, v, gate) = attn.decode_qkv(&h, &pos[0])?;
                        Ok(vec![x, q, k, v, gate])
                    })?;
                    let (x, q, k, v, gate) = (&pre[0], &pre[1], &pre[2], &pre[3], &pre[4]);
                    let (k, v) = kv_cache.append_raw(k, v)?;
                    let y = match kv_cache.host_parts()? {
                        Some((hk, hv)) => attn.attend_split(q, &k, &v, &hk, &hv)?,
                        None => attn.attend(q, &k, &v, &mask, Some(flash_params))?,
                    };
                    let y = y.contiguous()?;
                    g.run(
                        SegKey { tag: "attn.post", layer: i, extra: vec![masked as u64] },
                        &[&y, gate, x],
                        |ins| {
                            let out = attn.decode_out(&ins[0], &ins[1], masked, ins[2].dtype())?;
                            experts_in(self.graph_route(i, out, &ins[2])?)
                        },
                    )?
                }
                _ => candle_core::bail!("qwen35: layer {i} cache kind does not match its mixer"),
            };
            if in_graph {
                carry = routed_in;
                continue;
            }
            let (x_attn, flat, ids, weights) = (&routed_in[0], &routed_in[1], &routed_in[2], &routed_in[3]);
            let hidden = flat.dim(D::Minus1)?;
            let num_tokens = flat.dim(0)?;
            let routed = moe.experts.forward_lookahead(&flat.reshape((num_tokens, 1, hidden))?, ids, &[])?;
            carry = vec![x_attn.clone(), flat.clone(), routed, weights.clone()];
        }
        drop(hybrid_cache);

        let n = self.layers.len();
        let inputs: Vec<&Tensor> = carry.iter().collect();
        let out = g.run(SegKey { tag: "final", layer: n, extra: vec![] }, &inputs, |ins| {
            let x = self.graph_layer_input(n, ins)?;
            Ok(vec![self.norm.forward(&x)?])
        })?;
        // detach from the graph's output buffer: the MTP state keeps the trunk hidden past this step
        let x = out[0].copy()?;
        static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 1024 == 2 {
            tracing::info!("titan graphs: {}", g.report(&self.device));
        }
        if self.mtp.is_some() {
            self.mtp_after_trunk(input_ids, &x, ctx)?;
        }
        Ok(x)
    }

    /// Verify-path twin of `graph_layer_input`: `carry` = `[x_attn, flat, routed, weights, gates]` or `[x]`.
    #[cfg(feature = "cuda")]
    fn graph_rows_input(&self, i: usize, carry: &[Tensor]) -> Result<Tensor> {
        if i == 0 {
            return Ok(carry[0].clone());
        }
        let Ffn::Moe(moe) = &self.layers[i - 1].ffn else {
            candle_core::bail!("qwen35 graphs: layer {} is not MoE", i - 1);
        };
        let x_attn = &carry[0];
        let h = moe.finish_rows(&carry[1], &carry[2], &carry[3], &carry[4], x_attn.dtype())?;
        h + x_attn
    }

    /// Verify-path twin of `graph_route`: `[x_attn, flat, ids, weights, gates]`.
    #[cfg(feature = "cuda")]
    /// `TITAN_DENSE_GRAPHS=1`: capture the dense trunk as piecewise graphs. Measured on the optim
    /// 27B Q3_K_M: 145 segments captured and replayed cleanly, decode 26.4 tok/s against 26.9
    /// eager — no win, so this is off unless asked for. The per-token cost it was meant to remove
    /// (launch gaps) turns out to follow the *number of graph launches* just as it followed the
    /// number of kernel launches; the remaining lever is fewer, larger segments.
    fn dense_graphs_enabled() -> bool {
        mistralrs_quant::titan_cfg::flag("TITAN_DENSE_GRAPHS", false)
    }

    /// Every layer dense (no experts)? Then the dense graphed trunk can run.
    fn all_dense(&self) -> bool {
        self.layers.iter().all(|l| matches!(l.ffn, Ffn::Dense(_)))
    }

    /// Every layer MoE? The condition `graph_model_ok` was written for.
    fn all_moe(&self) -> bool {
        self.layers.iter().all(|l| matches!(l.ffn, Ffn::Moe(_)))
    }

    /// `forward_trunk` of one dense decode row as piecewise CUDA graphs (`titan_graph`): per layer
    /// one segment from the layer input through the mixer and its residual add, one through the
    /// post-attention norm, the dense FFN and the second residual add; a last segment for the final
    /// norm. Same ops as `forward_trunk`, so the output is bit-identical. The MoE path keeps the
    /// routed experts eager (routing-id sync and CPU misses cannot be captured); a dense FFN has
    /// nothing host-dependent, so it is captured like the rest — that is the whole point: an eager
    /// dense decode issues ~1600 kernel launches per token, and ~40% of its wall time is the gaps
    /// between them.
    #[cfg(feature = "cuda")]
    fn forward_trunk_graphed_dense(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        use super::titan_graph::{dptr, SegKey};
        let g = &self.graphs;
        let mut x = self
            .tok_embeddings
            .forward(input_ids, &self.device)?
            .to_dtype(DType::F32)?;
        let mut hybrid_cache = self.cache.hybrid();
        let recurrent_metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            candle_core::Error::msg("qwen35: hybrid recurrent metadata is required for the linear-attention layers")
        })?;
        let mask = CausalMasker.make_causal_mask(
            input_ids,
            &*hybrid_cache as &dyn PastKvLenCache,
            self.dtype,
            &CausalMaskConfig::default(),
        )?;
        let mask = if ctx.is_first_prompt_chunk() { mask } else { AttentionMask::None };
        let masked = !matches!(mask, AttentionMask::None);
        let positions = ctx
            .text_positions(&self.device, 1)?
            .ok_or_else(|| candle_core::Error::msg("missing RoPE positions"))?
            .clone();
        let flash_params = ctx.flash_params();
        let indices = recurrent_metadata.state_indices().clone();
        let slot = recurrent_metadata
            .state_indices_host()
            .and_then(|h| h.first().copied())
            .ok_or_else(|| candle_core::Error::msg("qwen35 graphs: missing recurrent slot"))? as u64;
        let batch_kind = recurrent_metadata.batch_kind();
        let host_indices = recurrent_metadata.state_indices_host();

        for (i, layer) in self.layers.iter().enumerate() {
            let x_attn = match (&layer.mixer, hybrid_cache.get_mut(i)) {
                (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                    let key = SegKey {
                        tag: "d.gdn",
                        layer: i,
                        extra: vec![slot, dptr(&pool.conv_state)?, dptr(&pool.recurrent_state)?],
                    };
                    let inputs: Vec<&Tensor> = vec![&x, &indices];
                    let out = g.run(key, &inputs, |ins| {
                        let (xin, idx) = ins.split_at(ins.len() - 1);
                        let h = layer.attn_norm.forward(&xin[0])?;
                        let mut gdn_cache = GdnLayerCache {
                            conv_state: pool.gather_conv_state(&idx[0])?,
                            recurrent_state: pool.gather_recurrent_state(&idx[0])?,
                        };
                        let mixer = gdn.forward_with_conv_carry(
                            &to_dtype_narrowed(&h, self.gdn_dtype)?,
                            &mut gdn_cache,
                            batch_kind,
                            false,
                        )?;
                        pool.scatter_conv_state_with_host_indices(&idx[0], host_indices, &gdn_cache.conv_state)?;
                        pool.scatter_recurrent_state_with_host_indices(&idx[0], host_indices, &gdn_cache.recurrent_state)?;
                        Ok(vec![(mixer.to_dtype(DType::F32)? + &xin[0])?])
                    })?;
                    out[0].clone()
                }
                (Mixer::Attention(attn), Some(HybridLayerCache::Attention(kv_cache))) => {
                    let pre = g.run(
                        SegKey { tag: "d.attn.pre", layer: i, extra: vec![] },
                        &[&x, &positions],
                        |ins| {
                            let h = layer.attn_norm.forward(&ins[0])?;
                            let (q, k, v, gate) = attn.decode_qkv(&h, &ins[1])?;
                            Ok(vec![q, k, v, gate])
                        },
                    )?;
                    let (q, k, v, gate) = (&pre[0], &pre[1], &pre[2], &pre[3]);
                    let (k, v) = kv_cache.append_raw(k, v)?;
                    let y = match kv_cache.host_parts()? {
                        Some((hk, hv)) => attn.attend_split(q, &k, &v, &hk, &hv)?,
                        None => attn.attend(q, &k, &v, &mask, Some(flash_params))?,
                    }
                    .contiguous()?;
                    let post = g.run(
                        SegKey { tag: "d.attn.post", layer: i, extra: vec![masked as u64] },
                        &[&y, gate, &x],
                        |ins| {
                            let out = attn.decode_out(&ins[0], &ins[1], masked, ins[2].dtype())?;
                            Ok(vec![(out + &ins[2])?])
                        },
                    )?;
                    post[0].clone()
                }
                _ => candle_core::bail!("qwen35: layer {i} cache kind does not match its mixer"),
            };
            let out = g.run(
                SegKey { tag: "d.ffn", layer: i, extra: vec![] },
                &[&x_attn],
                |ins| {
                    let h = layer.post_attention_norm.forward(&ins[0])?;
                    let h = match &layer.ffn {
                        Ffn::Dense(ffn) => ffn.forward(&h)?,
                        Ffn::Moe(_) => candle_core::bail!("qwen35 dense graphs: layer {i} has experts"),
                    };
                    Ok(vec![(h + &ins[0])?])
                },
            )?;
            x = out[0].clone();
        }
        drop(hybrid_cache);

        let n = self.layers.len();
        let out = g.run(SegKey { tag: "final", layer: n, extra: vec![] }, &[&x], |ins| {
            Ok(vec![self.norm.forward(&ins[0])?])
        })?;
        static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 1024 == 2 {
            tracing::info!("titan graphs (dense): {}", g.report(&self.device));
        }
        // The drafter needs the trunk hidden of the row just decoded. The eager decode records it and
        // this graphed one did not, so MTP stopped after the first draft ("no trunk hidden for
        // position N") and the step silently dropped from 1.73 tokens to 1. `out` is a graph-owned
        // buffer, so copy before keeping it.
        let normed = out[0].copy()?;
        if let Some(start) = ctx.seqlen_offsets().first().copied() {
            let mut st = self.spec.lock().expect("spec state poisoned");
            st.last = Some((start, normed.squeeze(0)?));
        }
        Ok(normed)
    }

    fn graph_route_rows(&self, i: usize, mixer_out: Tensor, residual: &Tensor) -> Result<Vec<Tensor>> {
        let layer = &self.layers[i];
        let Ffn::Moe(moe) = &layer.ffn else {
            candle_core::bail!("qwen35 graphs: layer {i} is not MoE");
        };
        let x_attn = (mixer_out + residual)?;
        let h = layer.post_attention_norm.forward(&x_attn)?;
        let (flat, topk, gates) = moe.route_rows(&h)?;
        Ok(vec![x_attn, flat, topk.indices, topk.values, gates])
    }

    /// `forward_verify` (batched rows, not `TITAN_MTP_VERIFY=rowwise`) as piecewise CUDA graphs, cut
    /// like `forward_trunk_graphed`; segments are keyed by the row count. The GDN state snapshots taken
    /// for rollback are graph outputs: `SpecRollback::keep` consumes them before the next verification.
    #[cfg(feature = "cuda")]
    /// `forward_verify` (batched rows, not `TITAN_MTP_VERIFY=rowwise`) as piecewise CUDA graphs, cut
    /// like `forward_trunk_graphed`; segments are keyed by the row count. The GDN state snapshots taken
    /// for rollback are graph outputs: `SpecRollback::keep` consumes them before the next verification.
    #[cfg(feature = "cuda")]
    fn forward_verify_graphed(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        use super::titan_graph::{dptr, SegKey};
        let g = &self.graphs;
        let n = input_ids.dim(1)?;
        let start = ctx
            .seqlen_offsets()
            .first()
            .copied()
            .ok_or_else(|| candle_core::Error::msg("qwen35 verify: missing seqlen offset"))?;
        let recurrent_metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            candle_core::Error::msg("qwen35: hybrid recurrent metadata is required for the linear-attention layers")
        })?;
        let slot = recurrent_metadata
            .state_indices_host()
            .and_then(|h| h.first().copied())
            .ok_or_else(|| candle_core::Error::msg("qwen35 verify: missing recurrent slot"))? as usize;
        let flash_params = ctx.flash_params();
        let positions = crate::pipeline::text_positions_tensor(&[start], n, &self.device)?;
        let indices = recurrent_metadata.state_indices().clone();
        let host = recurrent_metadata.state_indices_host();

        let x = self
            .tok_embeddings
            .forward(input_ids, &self.device)?
            .to_dtype(DType::F32)?;
        let mut hybrid_cache = self.cache.hybrid();
        let mut gdn_record = Vec::new();
        let mut carry = vec![x];
        for (i, layer) in self.layers.iter().enumerate() {
            let Ffn::Moe(moe) = &layer.ffn else {
                candle_core::bail!("qwen35 graphs: layer {i} is not MoE");
            };
            let routed_in = match (&layer.mixer, hybrid_cache.get_mut(i)) {
                (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                    let key = SegKey {
                        tag: "v.gdn",
                        layer: i,
                        extra: vec![n as u64, slot as u64, dptr(&pool.conv_state)?, dptr(&pool.recurrent_state)?],
                    };
                    let mut inputs: Vec<&Tensor> = carry.iter().collect();
                    inputs.push(&indices);
                    let mut outs = g.run(key, &inputs, |ins| {
                        let (carry_in, idx) = ins.split_at(ins.len() - 1);
                        let x = self.graph_rows_input(i, carry_in)?;
                        let h = layer.attn_norm.forward(&x)?;
                        let mut gdn_cache = GdnLayerCache {
                            conv_state: pool.gather_conv_state(&idx[0])?,
                            recurrent_state: pool.gather_recurrent_state(&idx[0])?,
                        };
                        let mut snaps = Vec::with_capacity(2 * (n - 1));
                        let out = gdn.forward_decode_rows(
                            &to_dtype_narrowed(&h, self.gdn_dtype)?,
                            &mut gdn_cache,
                            &VERIFY_MATMULS,
                            &mut |r, c, _| {
                                if r + 1 < n {
                                    snaps.push(c.conv_state.copy()?);
                                    snaps.push(c.recurrent_state.copy()?);
                                }
                                Ok(())
                            },
                        )?;
                        pool.scatter_conv_state_with_host_indices(&idx[0], host, &gdn_cache.conv_state)?;
                        pool.scatter_recurrent_state_with_host_indices(&idx[0], host, &gdn_cache.recurrent_state)?;
                        let mut o = self.graph_route_rows(i, out.to_dtype(DType::F32)?, &x)?;
                        o.extend(snaps);
                        Ok(o)
                    })?;
                    let snaps = outs.split_off(5);
                    gdn_record.push((i, snaps.chunks(2).map(|c| (c[0].clone(), c[1].clone())).collect::<Vec<_>>()));
                    outs
                }
                (Mixer::Attention(attn), Some(HybridLayerCache::Attention(kv_cache))) => {
                    let mut inputs: Vec<&Tensor> = carry.iter().collect();
                    inputs.push(&positions);
                    let pre = g.run(SegKey { tag: "v.attn.pre", layer: i, extra: vec![n as u64] }, &inputs, |ins| {
                        let (carry_in, pos) = ins.split_at(ins.len() - 1);
                        let x = self.graph_rows_input(i, carry_in)?;
                        let h = layer.attn_norm.forward(&x)?;
                        let (q, k, v, gate) = attn.decode_rows_qkv(&h, &pos[0])?;
                        Ok(vec![x, q, k, v, gate])
                    })?;
                    let (x, q, k, v, gate) = (&pre[0], &pre[1], &pre[2], &pre[3], &pre[4]);
                    let y = attn.decode_rows_attend(q, k, v, kv_cache, Some(flash_params))?.contiguous()?;
                    g.run(SegKey { tag: "v.attn.post", layer: i, extra: vec![n as u64] }, &[&y, gate, x], |ins| {
                        let out = attn.decode_rows_out(&ins[0], &ins[1], ins[2].dtype())?;
                        self.graph_route_rows(i, out, &ins[2])
                    })?
                }
                _ => candle_core::bail!("qwen35: layer {i} cache kind does not match its mixer"),
            };
            let (flat, ids) = (&routed_in[1], &routed_in[2]);
            let (rows, hidden) = flat.dims2()?;
            let routed = moe.experts.forward(&flat.reshape((rows, 1, hidden))?, ids)?;
            carry = vec![routed_in[0].clone(), flat.clone(), routed, routed_in[3].clone(), routed_in[4].clone()];
        }
        drop(hybrid_cache);

        let nl = self.layers.len();
        let inputs: Vec<&Tensor> = carry.iter().collect();
        let out = g.run(SegKey { tag: "v.final", layer: nl, extra: vec![n as u64] }, &inputs, |ins| {
            let x = self.graph_rows_input(nl, ins)?;
            Ok(vec![self.norm.forward(&x)?])
        })?;
        // detach from the graph's output buffer: `st.last` keeps the normed rows past this step
        let normed = out[0].copy()?;
        static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 256 == 2 {
            tracing::info!("titan graphs: {}", g.report(&self.device));
        }
        let logits = lin_rows(&self.output, &normed.contiguous()?)?;
        {
            let mut st = self.spec.lock().expect("spec state poisoned");
            st.last = Some((start, normed.squeeze(0)?));
            st.verify = Some(VerifyRecord {
                start,
                rows: n,
                slot,
                gdn: GdnRollback::States(gdn_record),
            });
        }
        Ok(logits)
    }

    /// Verify-path twin of `graph_route` for a dense trunk: the FFN is captureable as it stands, so
    /// the carry is just `[x_attn, ff_out]`.
    #[cfg(feature = "cuda")]
    fn graph_dense_route_rows(&self, i: usize, mixer_out: Tensor, residual: &Tensor) -> Result<Vec<Tensor>> {
        let layer = &self.layers[i];
        let Ffn::Dense(dense) = &layer.ffn else {
            candle_core::bail!("qwen35 graphs: layer {i} is not dense");
        };
        let x_attn = (mixer_out + residual)?;
        let h = layer.post_attention_norm.forward(&x_attn)?;
        let ff = dense.forward_rows(&h)?;
        Ok(vec![x_attn, ff])
    }

    #[cfg(feature = "cuda")]
    fn graph_dense_rows_input(&self, i: usize, carry: &[Tensor]) -> Result<Tensor> {
        if i == 0 {
            return Ok(carry[0].clone());
        }
        Ok((&carry[1] + &carry[0])?)
    }

    fn forward_verify_graphed_dense(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        use super::titan_graph::{dptr, SegKey};
        let g = &self.graphs;
        let n = input_ids.dim(1)?;
        let start = ctx
            .seqlen_offsets()
            .first()
            .copied()
            .ok_or_else(|| candle_core::Error::msg("qwen35 verify: missing seqlen offset"))?;
        let recurrent_metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            candle_core::Error::msg("qwen35: hybrid recurrent metadata is required for the linear-attention layers")
        })?;
        let slot = recurrent_metadata
            .state_indices_host()
            .and_then(|h| h.first().copied())
            .ok_or_else(|| candle_core::Error::msg("qwen35 verify: missing recurrent slot"))? as usize;
        let flash_params = ctx.flash_params();
        let positions = crate::pipeline::text_positions_tensor(&[start], n, &self.device)?;
        let indices = recurrent_metadata.state_indices().clone();
        let host = recurrent_metadata.state_indices_host();

        let x = self
            .tok_embeddings
            .forward(input_ids, &self.device)?
            .to_dtype(DType::F32)?;
        let mut hybrid_cache = self.cache.hybrid();
        let mut gdn_record = Vec::new();
        let mut carry = vec![x];
        for (i, layer) in self.layers.iter().enumerate() {
            if !matches!(layer.ffn, Ffn::Dense(_)) {
                candle_core::bail!("qwen35 graphs: layer {i} is not dense");
            }
            let routed_in = match (&layer.mixer, hybrid_cache.get_mut(i)) {
                (Mixer::Linear(gdn), Some(HybridLayerCache::Recurrent(pool))) => {
                    let key = SegKey {
                        tag: "v.gdn",
                        layer: i,
                        extra: vec![n as u64, slot as u64, dptr(&pool.conv_state)?, dptr(&pool.recurrent_state)?],
                    };
                    let mut inputs: Vec<&Tensor> = carry.iter().collect();
                    inputs.push(&indices);
                    let mut outs = g.run(key, &inputs, |ins| {
                        let (carry_in, idx) = ins.split_at(ins.len() - 1);
                        let x = self.graph_dense_rows_input(i, carry_in)?;
                        let h = layer.attn_norm.forward(&x)?;
                        let mut gdn_cache = GdnLayerCache {
                            conv_state: pool.gather_conv_state(&idx[0])?,
                            recurrent_state: pool.gather_recurrent_state(&idx[0])?,
                        };
                        let mut snaps = Vec::with_capacity(2 * (n - 1));
                        let out = gdn.forward_decode_rows(
                            &to_dtype_narrowed(&h, self.gdn_dtype)?,
                            &mut gdn_cache,
                            &VERIFY_MATMULS,
                            &mut |r, c, _| {
                                if r + 1 < n {
                                    snaps.push(c.conv_state.copy()?);
                                    snaps.push(c.recurrent_state.copy()?);
                                }
                                Ok(())
                            },
                        )?;
                        pool.scatter_conv_state_with_host_indices(&idx[0], host, &gdn_cache.conv_state)?;
                        pool.scatter_recurrent_state_with_host_indices(&idx[0], host, &gdn_cache.recurrent_state)?;
                        let mut o = self.graph_dense_route_rows(i, out.to_dtype(DType::F32)?, &x)?;
                        o.extend(snaps);
                        Ok(o)
                    })?;
                    let snaps = outs.split_off(2);
                    gdn_record.push((i, snaps.chunks(2).map(|c| (c[0].clone(), c[1].clone())).collect::<Vec<_>>()));
                    outs
                }
                (Mixer::Attention(attn), Some(HybridLayerCache::Attention(kv_cache))) => {
                    let mut inputs: Vec<&Tensor> = carry.iter().collect();
                    inputs.push(&positions);
                    let pre = g.run(SegKey { tag: "v.attn.pre", layer: i, extra: vec![n as u64] }, &inputs, |ins| {
                        let (carry_in, pos) = ins.split_at(ins.len() - 1);
                        let x = self.graph_dense_rows_input(i, carry_in)?;
                        let h = layer.attn_norm.forward(&x)?;
                        let (q, k, v, gate) = attn.decode_rows_qkv(&h, &pos[0])?;
                        Ok(vec![x, q, k, v, gate])
                    })?;
                    let (x, q, k, v, gate) = (&pre[0], &pre[1], &pre[2], &pre[3], &pre[4]);
                    let y = attn.decode_rows_attend(q, k, v, kv_cache, Some(flash_params))?.contiguous()?;
                    g.run(SegKey { tag: "v.attn.post", layer: i, extra: vec![n as u64] }, &[&y, gate, x], |ins| {
                        let out = attn.decode_rows_out(&ins[0], &ins[1], ins[2].dtype())?;
                        self.graph_dense_route_rows(i, out, &ins[2])
                    })?
                }
                _ => candle_core::bail!("qwen35: layer {i} cache kind does not match its mixer"),
            };
            carry = routed_in;
        }
        drop(hybrid_cache);

        let nl = self.layers.len();
        let inputs: Vec<&Tensor> = carry.iter().collect();
        let out = g.run(SegKey { tag: "v.final", layer: nl, extra: vec![n as u64] }, &inputs, |ins| {
            let x = self.graph_dense_rows_input(nl, ins)?;
            Ok(vec![self.norm.forward(&x)?])
        })?;
        // detach from the graph's output buffer: `st.last` keeps the normed rows past this step
        let normed = out[0].copy()?;
        static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 256 == 2 {
            tracing::info!("titan graphs: {}", g.report(&self.device));
        }
        let logits = lin_rows(&self.output, &normed.contiguous()?)?;
        {
            let mut st = self.spec.lock().expect("spec state poisoned");
            st.last = Some((start, normed.squeeze(0)?));
            st.verify = Some(VerifyRecord {
                start,
                rows: n,
                slot,
                gdn: GdnRollback::States(gdn_record),
            });
        }
        Ok(logits)
    }

    /// `TITAN_HOST_GRAPHS=1` (with `TITAN_CUDA_GRAPHS=1`, the host-RAM KV cache, a dense model on one device;
    /// checked once): verification steps run as `forward_verify_graphed_host`. Measured on the Q4_K_M 27B, MTP 1:
    /// 17 segments, no failed capture, bit-identical tokens, 39.7 tok/s against 39.4 eager - no win, as with the
    /// per-layer segments: the GPU waits on the 16 host attentions per step, not on launches. The segments' buffers
    /// and graph memory also take the ~300 MiB a prompt pass needs next to two recurrent slots (prompt OOMs), so
    /// it is off unless asked for.
    #[cfg(feature = "cuda")]
    fn host_graphs_ok(&self) -> bool {
        static OK: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
        *OK.get_or_init(|| {
            if !mistralrs_quant::titan_cfg::flag("TITAN_HOST_GRAPHS", false) {
                return false;
            }
            let one_device = self.mapper.as_ref().is_none_or(|m| m.get_unique_devices().len() == 1);
            let unpaged = self.layers.iter().all(|l| match &l.mixer {
                Mixer::Attention(a) => a.paged_attn.is_none(),
                Mixer::Linear(_) => true,
            });
            let ok = crate::titan_hostkv::enabled() && one_device && unpaged && self.all_dense() && lookahead_depth() == 0;
            if ok {
                tracing::info!("titan graphs: host-KV verification, one graph per stretch between attention layers");
            }
            ok
        })
    }

    /// `forward_verify_graphed_dense` over the host-RAM KV cache. Attention runs on the CPU between graphs, so a
    /// segment is all of the trunk between two attention layers: the previous one's output projection and FFN, the
    /// GDN layers in between and the next one's norm and q/k/v. That is 17 graph launches per step on the 64-layer
    /// 27B, where one segment per layer took 81 and saved nothing. GDN rows roll back by `GdnRollback::Replay`, so a
    /// segment's extra outputs are its rows' inputs rather than ~150 MiB of state copies. The same kernels on the
    /// same arguments as `forward_verify`, so the same rows.
    #[cfg(feature = "cuda")]
    fn forward_verify_graphed_host(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        use super::titan_graph::{dptr, SegKey};
        let g = &self.graphs;
        let n = input_ids.dim(1)?;
        let start = ctx
            .seqlen_offsets()
            .first()
            .copied()
            .ok_or_else(|| candle_core::Error::msg("qwen35 verify: missing seqlen offset"))?;
        let recurrent_metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            candle_core::Error::msg("qwen35: hybrid recurrent metadata is required for the linear-attention layers")
        })?;
        let host = recurrent_metadata.state_indices_host();
        let slot = host
            .and_then(|h| h.first().copied())
            .ok_or_else(|| candle_core::Error::msg("qwen35 verify: missing recurrent slot"))? as usize;
        let flash_params = ctx.flash_params();
        let positions = crate::pipeline::text_positions_tensor(&[start], n, &self.device)?;
        let indices = recurrent_metadata.state_indices().clone();
        let nl = self.layers.len();

        let x = self.embed_with_images(input_ids, ctx)?;
        let mut hybrid_cache = self.cache.hybrid();
        let mut caches: Vec<Option<&mut HybridLayerCache>> = hybrid_cache.caches.iter_mut().map(Some).collect();
        let ends: Vec<Option<usize>> = (0..nl)
            .filter(|&i| matches!(self.layers[i].mixer, Mixer::Attention(_)))
            .map(Some)
            .chain([None])
            .collect();
        let mut carry = vec![x];
        // the attention layer before the segment, with its (y, gate, residual)
        let mut prev: Option<(usize, Tensor, Tensor, Tensor)> = None;
        let mut gdn_record = Vec::new();
        let mut first = 0;
        let mut normed = None;
        for end in ends {
            let last = end.unwrap_or(nl);
            let mut gdns = Vec::with_capacity(last - first);
            let mut extra = vec![n as u64, slot as u64];
            for i in first..last {
                let (Mixer::Linear(gdn), Some(Some(HybridLayerCache::Recurrent(pool)))) =
                    (&self.layers[i].mixer, caches.get_mut(i).map(Option::take))
                else {
                    candle_core::bail!("qwen35 graphs: layer {i} between attention layers is not a GDN layer");
                };
                extra.push(dptr(&pool.conv_state)?);
                extra.push(dptr(&pool.recurrent_state)?);
                gdns.push((i, gdn, pool));
            }
            let prev_attn = prev.as_ref().map(|(p, ..)| *p);
            let seg_taps: Vec<usize> = match &self.dflash {
                Some(d) => prev_attn.into_iter().chain(first..last).filter(|&j| d.is_tap(j)).collect(),
                None => Vec::new(),
            };
            let nc = carry.len();
            let mut inputs: Vec<&Tensor> = carry.iter().collect();
            if let Some((_, y, gate, residual)) = &prev {
                inputs.extend([y, gate, residual]);
            }
            inputs.push(&indices);
            inputs.push(&positions);
            let outs = g.run(SegKey { tag: "h.seg", layer: last, extra }, &inputs, |ins| {
                let mut k = nc;
                let mut cur = ins[..nc].to_vec();
                let mut taps_out = Vec::with_capacity(seg_taps.len());
                if let Some(p) = prev_attn {
                    let Mixer::Attention(attn) = &self.layers[p].mixer else {
                        candle_core::bail!("qwen35 graphs: layer {p} is not an attention layer");
                    };
                    let out = attn.decode_rows_out(&ins[k], &ins[k + 1], ins[k + 2].dtype())?;
                    cur = self.graph_dense_route_rows(p, out, &ins[k + 2])?;
                    if seg_taps.contains(&p) {
                        taps_out.push(self.graph_dense_rows_input(p + 1, &cur)?);
                    }
                    k += 3;
                }
                let (idx, pos) = (&ins[k], &ins[k + 1]);
                let mut rows_out = Vec::new();
                for (i, gdn, pool) in gdns.iter_mut() {
                    let x = self.graph_dense_rows_input(*i, &cur)?;
                    let h = self.layers[*i].attn_norm.forward(&x)?;
                    let mut gdn_cache = GdnLayerCache {
                        conv_state: pool.gather_conv_state(idx)?,
                        recurrent_state: pool.gather_recurrent_state(idx)?,
                    };
                    let mut rows = Vec::with_capacity(n - 1);
                    let out = gdn.forward_decode_rows_tail(
                        &to_dtype_narrowed(&h, self.gdn_dtype)?,
                        &mut gdn_cache,
                        &VERIFY_MATMULS,
                        &mut |r, c, inputs| keep_row_zero(pool, idx, host, r, n, c, inputs, &mut rows),
                    )?;
                    if n == 1 {
                        pool.scatter_conv_state_with_host_indices(idx, host, &gdn_cache.conv_state)?;
                        pool.scatter_recurrent_state_with_host_indices(idx, host, &gdn_cache.recurrent_state)?;
                    }
                    cur = self.graph_dense_route_rows(*i, out.to_dtype(DType::F32)?, &x)?;
                    if seg_taps.contains(i) {
                        taps_out.push(self.graph_dense_rows_input(*i + 1, &cur)?);
                    }
                    for r in rows {
                        rows_out.extend([r.mixed_qkv, r.b, r.a]);
                    }
                }
                let mut o = match end {
                    Some(a) => {
                        let Mixer::Attention(attn) = &self.layers[a].mixer else {
                            candle_core::bail!("qwen35 graphs: layer {a} is not an attention layer");
                        };
                        let x = self.graph_dense_rows_input(a, &cur)?;
                        let h = self.layers[a].attn_norm.forward(&x)?;
                        let (q, k, v, gate) = attn.decode_rows_qkv(&h, pos)?;
                        vec![x, q, k, v, gate]
                    }
                    None => vec![self.norm.forward(&self.graph_dense_rows_input(nl, &cur)?)?],
                };
                o.extend(rows_out);
                o.extend(taps_out);
                Ok(o)
            })?;
            let head = if end.is_some() { 5 } else { 1 };
            // detach: the drafter keeps tap rows past the next replay of this segment
            for (j, t) in seg_taps.iter().zip(&outs[outs.len() - seg_taps.len()..]) {
                self.tap(*j, &t.copy()?)?;
            }
            let mut row_outs = outs[head..].chunks(3);
            for (i, gdn, _) in &gdns {
                let rows = (1..n)
                    .map(|_| match row_outs.next() {
                        Some([mixed_qkv, b, a]) => {
                            Ok(DecodeRowInputs { mixed_qkv: mixed_qkv.clone(), b: b.clone(), a: a.clone() })
                        }
                        _ => candle_core::bail!("qwen35 graphs: segment {last} returned too few row inputs"),
                    })
                    .collect::<Result<Vec<_>>>()?;
                gdn_record.push((*i, gdn.state_step(self.gdn_dtype), rows));
            }
            match end {
                Some(a) => {
                    let (Mixer::Attention(attn), Some(Some(HybridLayerCache::Attention(kv_cache)))) =
                        (&self.layers[a].mixer, caches.get_mut(a).map(Option::take))
                    else {
                        candle_core::bail!("qwen35: layer {a} cache kind does not match its mixer");
                    };
                    let y = attn.decode_rows_attend(&outs[1], &outs[2], &outs[3], kv_cache, Some(flash_params))?;
                    prev = Some((a, y.contiguous()?, outs[4].clone(), outs[0].clone()));
                    carry = Vec::new();
                    first = a + 1;
                }
                // detach from the graph's output buffer: `st.last` keeps the normed rows past this step
                None => normed = Some(outs[0].copy()?),
            }
        }
        drop(caches);
        drop(hybrid_cache);

        let normed = normed.ok_or_else(|| candle_core::Error::msg("qwen35 graphs: no final segment"))?;
        if let Some(d) = &self.dflash {
            d.finish_pass(slot, start, false)?;
        }
        static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 256 == 2 {
            tracing::info!("titan graphs: {}", g.report(&self.device));
        }
        let logits = lin_rows(&self.output, &normed.contiguous()?)?;
        let mut st = self.spec.lock().expect("spec state poisoned");
        st.last = Some((start, normed.squeeze(0)?));
        st.verify = Some(VerifyRecord { start, rows: n, slot, gdn: GdnRollback::Replay(gdn_record) });
        Ok(logits)
    }

    /// A speculative proposer: the file's MTP block or a DFlash drafter.
    pub(crate) fn has_mtp(&self) -> bool {
        self.mtp.is_some() || self.dflash.is_some()
    }

    pub(crate) fn mtp_draft_len(&self) -> Option<usize> {
        match &self.dflash {
            Some(d) => Some(d.n_draft),
            None => self.mtp.as_ref().map(|m| m.n_draft),
        }
    }

    fn tap(&self, i: usize, x: &Tensor) -> Result<()> {
        if let Some(probe) = &self.ub_probe {
            probe.capture(i, x)?;
        }
        if let Some(d) = &self.dflash {
            d.capture(i, x)?;
        }
        Ok(())
    }

    /// Final-normed trunk hidden of `(batch index, row)` of the last forward; one sequence only.
    pub(crate) fn mtp_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        if self.mtp.is_none() || rows.len() != 1 || rows[0].0 != 0 {
            return Ok(None);
        }
        let st = self.spec.lock().expect("spec state poisoned");
        let Some((_, last)) = &st.last else {
            return Ok(None);
        };
        if rows[0].1 >= last.dim(0)? {
            return Ok(None);
        }
        Ok(Some(last.narrow(0, rows[0].1, 1)?))
    }

    /// Draft `n_draft` tokens after `toks` of the sequence in recurrent `slot` (whose last token, at position
    /// `pos_c`, was just sampled by the trunk): catch the MTP KV cache up with the verified rows `mtp_len..=pos_c`,
    /// then run the block recurrently on its own greedy drafts.
    pub(crate) fn mtp_propose(&self, slot: usize, toks: &[u32], pos_c: usize) -> Result<Option<Vec<u32>>> {
        let Some(mtp) = &self.mtp else {
            return Ok(None);
        };
        if mistralrs_quant::titan_cfg::flag("TITAN_MTP_NODRAFT", false) {
            return Ok(None); // A/B: MTP block loaded (same VRAM plan), plain decoding
        }
        let t0 = std::time::Instant::now();
        let mut st = self.spec.lock().expect("spec state poisoned");
        st.switch_to(slot);
        if !st.mtp_valid
            || toks.len() != pos_c + 1
            || st.mtp_len > pos_c
            || pos_c + mtp.n_draft + 1 >= self.max_seq_len
        {
            return Ok(None);
        }
        let Some((start, last)) = st.last.clone() else {
            return Ok(None);
        };
        // h_{p-1} for every MTP row p in mtp_len..=pos_c
        let mut h_rows = Vec::with_capacity(pos_c + 1 - st.mtp_len);
        for p in st.mtp_len..=pos_c {
            let q = p.checked_sub(1);
            let h = match q {
                Some(q) if q >= start && q < start + last.dim(0)? => last.narrow(0, q - start, 1)?,
                Some(q) if st.pending.as_ref().is_some_and(|(pp, _)| *pp == q) => {
                    st.pending.as_ref().unwrap().1.clone()
                }
                None => Tensor::zeros((1, last.dim(1)?), DType::F32, last.device())?,
                _ => {
                    tracing::warn!("titan mtp: no trunk hidden for position {p}, drafting stops for this sequence");
                    st.mtp_valid = false;
                    return Ok(None);
                }
            };
            h_rows.push(h);
        }
        let mut kv = st.mtp_kv.take().expect("mtp kv");
        let res = (|| -> Result<Vec<u32>> {
            kv.set_len(st.mtp_len)?;
            let tokens = Tensor::new(&toks[st.mtp_len..=pos_c], &self.device)?.unsqueeze(0)?;
            let (logits, mut h) =
                self.mtp_forward(mtp, &mut kv, &tokens, &Tensor::cat(&h_rows, 0)?, st.mtp_len, true)?;
            let mut draft = logits.expect("logits").argmax(D::Minus1)?.to_scalar::<u32>()?;
            let mut drafts = vec![draft];
            for i in 1..mtp.n_draft {
                let tok = Tensor::new(&[draft], &self.device)?.unsqueeze(0)?;
                let (logits, h_next) = self.mtp_forward(mtp, &mut kv, &tok, &h, pos_c + i, true)?;
                draft = logits.expect("logits").argmax(D::Minus1)?.to_scalar::<u32>()?;
                drafts.push(draft);
                h = h_next;
            }
            Ok(drafts)
        })();
        st.mtp_kv = Some(kv);
        let drafts = res?;
        let mut tp = t0;
        prof("propose", &self.device, &mut tp);
        st.mtp_len = pos_c + 1;
        st.stats.draft_time += t0.elapsed();
        Ok(Some(drafts))
    }

    /// The draft for the sequence in `slot` after `pos_c`: MTP's, extended by a context lookup's continuation where
    /// the lookup agrees with MTP's drafts (a lookup alone guesses the next token worse than MTP).
    pub(crate) fn speculative_draft(&self, slot: usize, toks: &[u32], pos_c: usize, max_len: usize) -> Result<Vec<u32>> {
        if let Some(d) = &self.dflash {
            {
                let mut st = self.spec.lock().expect("spec state poisoned");
                st.switch_to(slot);
                st.lookup_drafted = None;
            }
            let t0 = std::time::Instant::now();
            let room = self.max_seq_len.saturating_sub(pos_c + 2);
            let embed = |ids: &Tensor| self.tok_embeddings.forward(ids, &self.device);
            let drafts = d.propose(slot, toks, pos_c, max_len.min(room), &embed, self.output.as_ref())?;
            self.spec.lock().expect("spec state poisoned").stats.draft_time += t0.elapsed();
            return Ok(drafts);
        }
        let mtp = self.mtp_propose(slot, toks, pos_c)?.unwrap_or_default();
        // qwen4exp: MTP drafts only (its PLE and QSA states rewind at most STATE_REWIND positions)
        if mtp.is_empty() || toks.len() != pos_c + 1 || self.hc_head.is_some() {
            return Ok(mtp);
        }
        let mut st = self.spec.lock().expect("spec state poisoned");
        st.switch_to(slot);
        let room = self.max_seq_len.saturating_sub(pos_c + 2);
        let lookup = crate::titan_lookup::draft(toks, max_len.min(room).min(mtp.len() + st.lookup_budget));
        if lookup.len() > mtp.len() && lookup.starts_with(&mtp) {
            st.lookup_drafted = Some((mtp.len(), lookup.len() - mtp.len()));
            return Ok(lookup);
        }
        st.lookup_drafted = None;
        Ok(mtp)
    }

    /// Rollback handle for the speculative verifier (see `speculative::unpaged`).
    pub(crate) fn spec_rollback(&self) -> Arc<dyn crate::speculative::unpaged::SpeculativeRollback> {
        let EitherCache::Hybrid(hybrid) = &self.cache else {
            unreachable!("qwen35 always has a hybrid cache")
        };
        Arc::new(SpecRollback {
            spec: self.spec.clone(),
            hybrid: hybrid.clone(),
            dflash_pending: self.dflash.as_ref().map(|d| d.pending.clone()),
        })
    }
}

/// Prefix cache (see `PrefixCacheManagerV2::search_hybrid`). A resume point is the recurrent state
/// after `len` tokens: the GDN layers cannot rewind, so it is saved where a later request can pick
/// it up (the last chunk boundary of a prompt pass, the prompt's end, the finished sequence's end).
/// With an MTP block the point also keeps the trunk hidden at `len - 1` and the MTP KV holds
/// `len` rows, so drafting continues after a resume as after an uninterrupted prompt pass.
impl ModelWeights {
    /// The trunk hidden at `pos` from the last forward's rows or the pending prompt row.
    fn hidden_at(st: &SpecState, pos: usize) -> Result<Option<Tensor>> {
        if let Some((start, last)) = &st.last {
            if pos >= *start && pos < start + last.dim(0)? {
                return Ok(Some(last.narrow(0, pos - start, 1)?));
            }
        }
        Ok(match &st.pending {
            Some((p, h)) if *p == pos => Some(h.clone()),
            _ => None,
        })
    }

    /// The device trunk layer `i` (and its caches) lives on.
    fn layer_device(&self, i: usize) -> &Device {
        self.mapper.as_ref().and_then(|m| m.device_for(i, false)).unwrap_or(&self.device)
    }

    /// A prompt step of `rows` tokens streams its non-resident experts through a staging ring (`titan_pfs`), which
    /// needs VRAM beyond what the plan reserved when the reserve is small or the context grew: without it the whole
    /// prompt ran its non-resident experts on the CPU twin (Qwen3.6-35B, 6.4k prompt, 1.5 GiB reserve: 500 tok/s
    /// against 3000 with the ring). Before such a step the coldest GPU-resident experts move to the CPU until the
    /// ring's minimum fits.
    #[cfg(feature = "cuda")]
    fn ensure_prefill_room(&self, rows: usize) -> Result<()> {
        if rows <= 1 {
            return Ok(());
        }
        // rows per streamed forward: the prompt's chunk (`prefill_big_chunk` for the bulk of a long prompt)
        let chunk = prefill_chunk_size();
        let per_forward = if chunk == 0 { rows } else { rows.min(chunk.max(prefill_big_chunk())) };
        let Some(top_k) = self.layers.iter().find_map(|l| match &l.ffn {
            Ffn::Moe(m) => Some(m.top_k),
            _ => None,
        }) else {
            return Ok(());
        };
        let Some(room) = mistralrs_quant::TieredExperts::prefill_room(per_forward, top_k) else {
            return Ok(());
        };
        let room = room + per_forward * PREFILL_ROW_BYTES;
        crate::titan_swap::trim_pool(&self.device);
        let free = device_free_bytes(&self.device).unwrap_or(0);
        if free >= room {
            return Ok(());
        }
        if let Some((per_layer, freed, kept)) = self.demote_experts(room - free)? {
            tracing::info!(
                "titan vram: prompt of {rows} tokens: {per_layer} experts per layer moved to the CPU ({} MiB) for the expert staging ring ({} MiB needed, {} MiB were free), {kept} stay on the GPU",
                freed >> 20,
                room >> 20,
                free >> 20
            );
        }
        Ok(())
    }

    /// Move the coldest GPU-resident experts to the CPU (the same number in every layer, placement order) until
    /// `short` more bytes are free: `(experts per layer, bytes freed, experts per layer left)`, `None` when no layer
    /// can give any back.
    #[cfg(feature = "cuda")]
    fn demote_experts(&self, short: usize) -> Result<Option<(usize, usize, usize)>> {
        let layers = self.tiered_layers();
        if layers.is_empty() {
            return Ok(None);
        }
        let slot_bytes = Self::slot_bytes(&layers);
        let per_layer = short.div_ceil(slot_bytes * layers.len()).max(1);
        self.device.synchronize()?;
        let mut freed = 0usize;
        let mut kept = usize::MAX;
        for l in &layers {
            let n = l[0].resident_count().saturating_sub(per_layer);
            kept = kept.min(n);
            for p in l {
                freed += p.demote_to(n)?;
            }
        }
        mistralrs_quant::invalidate_captures();
        crate::titan_swap::trim_pool(&self.device);
        Ok(Some((per_layer, freed, kept)))
    }

    /// The tiered expert projections (gate, up, down) of every MoE layer whose residency can change.
    #[cfg(feature = "cuda")]
    fn tiered_layers(&self) -> Vec<[&mistralrs_quant::TieredExperts; 3]> {
        self.layers
            .iter()
            .filter_map(|l| match &l.ffn {
                Ffn::Moe(m) => match &m.experts {
                    super::quantized_qwen3_moe::Experts::Tiered { gate, up, down } if gate.can_demote() => Some([gate, up, down]),
                    _ => None,
                },
                _ => None,
            })
            .collect()
    }

    /// Device bytes of one expert (gate, up and down) averaged over `layers`.
    #[cfg(feature = "cuda")]
    fn slot_bytes(layers: &[[&mistralrs_quant::TieredExperts; 3]]) -> usize {
        layers.iter().map(|l| l.iter().map(|p| p.expert_bytes()).sum::<usize>()).sum::<usize>() / layers.len().max(1)
    }

    /// A decode-shaped step after a prompt moved experts to the CPU (staging ring, KV growth at the prompt's reserve):
    /// bring the hottest back while more than the decode reserve is free. The ring is gone by then (`titan_pfs::idle`).
    #[cfg(feature = "cuda")]
    fn promote_for_decode(&self) -> Result<()> {
        let layers = self.tiered_layers();
        if layers.is_empty() || layers.iter().all(|l| l[0].resident_count() >= l[0].planned_count()) {
            return Ok(());
        }
        let reserve = decode_reserve();
        let free = device_free_bytes(&self.device).unwrap_or(0);
        let per_layer = free.saturating_sub(reserve) / (Self::slot_bytes(&layers) * layers.len()).max(1);
        if per_layer < PROMOTE_MIN_PER_LAYER {
            return Ok(());
        }
        self.device.synchronize()?;
        let mut added = 0usize;
        let mut kept = usize::MAX;
        for l in &layers {
            let n = l[0].resident_count() + per_layer;
            for p in l {
                added += p.promote_to(n)?;
            }
            kept = kept.min(l[0].resident_count());
        }
        mistralrs_quant::invalidate_captures();
        tracing::info!(
            "titan vram: decode: up to {per_layer} experts per layer back on the GPU ({} MiB, {} MiB were free), {kept} resident",
            added >> 20,
            free >> 20
        );
        Ok(())
    }

    /// `TITAN_KV_DYNAMIC`: before a step that needs `need` KV positions past the attention caches' room, grow them to
    /// the next `KV_RESERVE_STEP` bucket, first demoting the coldest GPU-resident experts (the same number in every
    /// layer, placement order) until the growth fits: the experts hold the VRAM a short context does not need.
    pub(crate) fn ensure_kv_room(&self, need: usize, fresh: bool, rows: usize) -> Result<()> {
        if !crate::kv_cache::cuda_kv_dynamic() || !self.device.is_cuda() {
            return Ok(());
        }
        let need = need.min(self.max_seq_len);
        if fresh {
            if crate::kv_cache::kv_spill() {
                // a sequence that spilled to host RAM leaves empty host buffers: the next one starts on the GPU
                self.cache.hybrid().drop_empty_host_attention();
            }
            self.rebalance_for_fresh(need)?;
        }
        #[cfg(feature = "cuda")]
        self.ensure_prefill_room(rows)?;
        #[cfg(feature = "cuda")]
        if rows <= MTP_CATCHUP_MAX_ROWS && !fresh {
            self.promote_for_decode()?;
        }
        if self.cache.hybrid().attention_on_host() || self.cache.hybrid().attention_split() {
            return Ok(());
        }
        let cap = self.cache.hybrid().attention_capacity();
        if need <= cap {
            return Ok(());
        }
        let target = need.max(cap.max(crate::kv_cache::cuda_kv_base())).next_multiple_of(KV_RESERVE_STEP).min(self.max_seq_len);
        let attn: Vec<&FullAttention> = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| match &l.mixer {
                Mixer::Attention(a) if self.layer_device(i).same_device(&self.device) => Some(a),
                _ => None,
            })
            .collect();
        let kv_dtype = if crate::kv_cache::cuda_kv_fp8() { DType::F8E4M3 } else { self.dtype };
        let per_layer_pos = attn.first().map_or(0, |a| 2 * a.n_kv_head * a.head_dim * kv_dtype.size_in_bytes());
        let grow = (target - cap) * per_layer_pos * attn.len();
        // the largest layer buffer is allocated before its old copy goes back, and afterwards the step still needs the
        // working room the plan reserved (TITAN_TIERED_RESERVE_MIB: the pfs ring and prompt temporaries)
        // TITAN_KV_MARGIN_MIB (dense spill models) or the expert reserve
        // decode-shaped steps only keep the decode reserve: the prompt's room would push out experts decode wants
        let reserve = if rows <= MTP_CATCHUP_MAX_ROWS {
            decode_reserve()
        } else {
            ["TITAN_KV_MARGIN_MIB", "TITAN_TIERED_RESERVE_MIB"]
                .iter()
                .find_map(|k| mistralrs_quant::titan_cfg::var(k).ok().and_then(|v| v.parse::<usize>().ok()))
                .map_or(KV_BUCKET_MARGIN, |m| m << 20)
        };
        let need_bytes = grow + target * per_layer_pos + reserve;
        crate::titan_swap::trim_pool(&self.device);
        let free = device_free_bytes(&self.device).unwrap_or(0);
        #[cfg(feature = "cuda")]
        if free < need_bytes {
            if let Some((per_layer, freed, kept)) = self.demote_experts(need_bytes - free)? {
                tracing::info!(
                    "titan vram: KV room {cap} -> {target} positions: {per_layer} experts per layer moved to the CPU ({} MiB), {kept} stay on the GPU",
                    freed >> 20
                );
            }
        }
        // TITAN_KV_SPILL (no experts to give back, or not enough): the sequence's KV moves to host RAM from here on
        if crate::kv_cache::kv_spill() && crate::titan_hostkv::enabled() {
            let free_now = device_free_bytes(&self.device).unwrap_or(0);
            if free_now < need_bytes {
                // split: the positions the GPU holds stay there (a prompt chunk fills its room first; decode-shaped rows
                // go to the host whole, since the device partial lets every row see every device key)
                let cur = self.cache.hybrid().attention_len();
                let rows = need.saturating_sub(cur + 1);
                let at = if rows > MTP_CATCHUP_MAX_ROWS { cap } else { cur };
                self.cache.hybrid().split_attention_at(at);
                tracing::info!(
                    "titan kv: {need} positions do not fit the GPU ({} MiB free): positions from {at} on live in host RAM (split attention)",
                    free_now >> 20
                );
                return Ok(());
            }
        }
        let dev = self.device.clone();
        self.cache.hybrid().reserve_attention_each(target, &mut || crate::titan_swap::trim_pool(&dev))?;
        let _ = free;
        Ok(())
    }

    /// A new sequence (empty caches) needing `need` positions where an earlier, longer one grew the KV: give the
    /// unneeded buckets back and bring the hottest demoted experts back to the GPU with the room (hysteresis: at least
    /// one bucket, and never past the load-time placement).
    fn rebalance_for_fresh(&self, need: usize) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            let base = need.max(crate::kv_cache::cuda_kv_base()).next_multiple_of(KV_RESERVE_STEP).min(self.max_seq_len);
            let cap = self.cache.hybrid().attention_capacity();
            let layers: Vec<[&mistralrs_quant::TieredExperts; 3]> = self
                .layers
                .iter()
                .filter_map(|l| match &l.ffn {
                    Ffn::Moe(m) => match &m.experts {
                        super::quantized_qwen3_moe::Experts::Tiered { gate, up, down } if gate.can_demote() => Some([gate, up, down]),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            let demoted = layers.iter().any(|l| l[0].resident_count() < l[0].planned_count());
            if cap < base + KV_RESERVE_STEP || !demoted {
                return Ok(());
            }
            self.device.synchronize()?;
            self.cache.hybrid().shrink_empty_attention_to(base);
            crate::titan_swap::trim_pool(&self.device);
            if let Device::Cuda(d) = &self.device {
                mistralrs_quant::titan_static_pool::trim(d);
            }
            let reserve = mistralrs_quant::titan_cfg::var("TITAN_TIERED_RESERVE_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map_or(KV_BUCKET_MARGIN, |m| m << 20);
            let attn = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attention(_))).count();
            let kv_dtype = if crate::kv_cache::cuda_kv_fp8() { DType::F8E4M3 } else { self.dtype };
            let per_pos = self
                .layers
                .iter()
                .find_map(|l| match &l.mixer {
                    Mixer::Attention(a) => Some(2 * a.n_kv_head * a.head_dim * kv_dtype.size_in_bytes()),
                    _ => None,
                })
                .unwrap_or(0)
                * attn;
            let free = device_free_bytes(&self.device).unwrap_or(0);
            // what this sequence's KV bucket and the step's working room still need
            let spare = free.saturating_sub(base * per_pos + reserve);
            let slot_bytes: usize = layers.iter().map(|l| l.iter().map(|p| p.expert_bytes()).sum::<usize>()).sum::<usize>() / layers.len().max(1);
            let per_layer = spare / (slot_bytes * layers.len()).max(1);
            if per_layer == 0 {
                return Ok(());
            }
            let mut added = 0usize;
            for l in &layers {
                let n = l[0].resident_count() + per_layer;
                for p in l {
                    added += p.promote_to(n)?;
                }
            }
            mistralrs_quant::invalidate_captures();
            tracing::info!(
                "titan vram: new sequence of {need} positions: KV room {cap} -> {base}, up to {per_layer} experts per layer back on the GPU ({} MiB)",
                added >> 20
            );
        }
        Ok(())
    }

    /// KV positions to reserve for a prompt needing `need`: the `KV_RESERVE_STEP` bucket (buffers freed by one
    /// sequence are reused whole by the next instead of fragmenting the device pool) while the bucket's extra
    /// positions fit in the main device's free memory with `KV_BUCKET_MARGIN` to spare; otherwise `need` rounded
    /// up to the cache's growth step, so a prompt still fits when the bucket would not.
    fn kv_reserve_len(&self, need: usize) -> usize {
        let need = need.min(self.max_seq_len);
        let bucket = need.next_multiple_of(KV_RESERVE_STEP).min(self.max_seq_len);
        let exact = need.next_multiple_of(HybridCache::CACHE_GROW_SIZE).min(self.max_seq_len);
        if bucket <= exact {
            return bucket;
        }
        // K and V of every attention layer on the main device, the MTP block's included
        let attn = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| match &l.mixer {
                Mixer::Attention(a) if self.layer_device(i).same_device(&self.device) => Some(a),
                _ => None,
            })
            .chain(self.mtp.as_ref().map(|m| &m.attn));
        let per_pos: usize = attn.map(|a| 2 * a.n_kv_head * a.head_dim * a.dtype.size_in_bytes()).sum();
        let extra = (bucket - exact).saturating_mul(per_pos);
        match device_free_bytes(&self.device) {
            Some(free) if extra.saturating_add(KV_BUCKET_MARGIN) > free => exact,
            _ => bucket,
        }
    }

    /// qwen4exp: host copies of the PLE layers' history of `slot` at `len`; `None` when a layer has none there (no
    /// resume point then). Empty for other models.
    fn slot_history(&self, slot: usize, len: usize) -> Result<Option<Vec<SlotHistory>>> {
        let mut out = Vec::new();
        for (layer, l) in self.layers.iter().enumerate() {
            if let Some(ple) = &l.ple {
                match ple.snapshot(slot, len)? {
                    Some((tokens, rows)) => out.push(SlotHistory { layer, tokens, rows }),
                    None => return Ok(None),
                }
            }
        }
        Ok(Some(out))
    }

    /// Save the recurrent state of `slot` (just after its first `len` tokens) as a resume point.
    fn save_prefix_point(&self, slot: usize, len: usize, boundary: bool) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let Some(history) = self.slot_history(slot, len)? else {
            return Ok(());
        };
        let mtp_hidden = if self.mtp.is_some() {
            let st = self.spec.lock().expect("spec state poisoned");
            match &st.pending {
                Some((pos, h)) if st.mtp_valid && st.mtp_len == len && pos + 1 == len => {
                    Some(h.to_device(&Device::Cpu)?)
                }
                // drafting could not continue from here
                _ => return Ok(()),
            }
        } else {
            None
        };
        let gdn = self.cache.hybrid().titan_snapshot_physical_host(slot)?;
        let mut points = self.prefix_points.lock().expect("prefix points poisoned");
        let v = points.entry(slot).or_default();
        v.retain(|p| p.len != len);
        v.push(Arc::new(HybridPrefixPoint { len, boundary, gdn, mtp_hidden, windows: Vec::new(), history }));
        Ok(())
    }

    /// Bring the MTP block's KV up to `p` verified rows (a finished sequence's last accepted rows
    /// were not drafted from yet) and return its host copy and the trunk hidden at `p - 1`.
    fn mtp_export(&self, toks: &[u32], p: usize) -> Result<Option<((Tensor, Tensor), Tensor, usize)>> {
        let Some(mtp) = &self.mtp else {
            return Ok(None);
        };
        let mut st = self.spec.lock().expect("spec state poisoned");
        if !st.mtp_valid || st.mtp_kv.is_none() {
            return Ok(None);
        }
        let m = st.mtp_len.min(p);
        let mut h_rows = Vec::with_capacity(p - m);
        for q in m..p {
            let h = match q.checked_sub(1) {
                Some(q1) => Self::hidden_at(&st, q1)?,
                None => None,
            };
            match h {
                Some(h) => h_rows.push(h),
                None => break,
            }
        }
        let reach = m + h_rows.len();
        let mut kv = st.mtp_kv.take().expect("mtp kv");
        let res = (|| -> Result<()> {
            kv.set_len(m)?;
            if reach > m {
                let tokens = Tensor::new(&toks[m..reach], &self.device)?.unsqueeze(0)?;
                self.mtp_forward(mtp, &mut kv, &tokens, &Tensor::cat(&h_rows, 0)?, m, false)?;
            }
            Ok(())
        })();
        st.mtp_kv = Some(kv);
        res?;
        st.mtp_len = reach;
        let Some(h_last) = reach.checked_sub(1).map(|q| Self::hidden_at(&st, q)).transpose()?.flatten() else {
            return Ok(None);
        };
        let Some(host) = kv_to_host(st.mtp_kv.as_ref().expect("mtp kv"), reach)? else {
            return Ok(None);
        };
        Ok(Some((host, h_last.to_device(&Device::Cpu)?, reach)))
    }

    /// Host copies of the caches of `seq`, which just finished (alone or in a batch): its attention KV, the
    /// recurrent state at its end and the points saved during its prompt passes.
    pub(crate) fn prefix_export(&self, seq: &crate::sequence::Sequence) -> Result<Option<HybridPrefixEntry>> {
        if !crate::prefix_cacher::hybrid_prefix_cache_on() {
            return Ok(None);
        }
        let toks = seq.get_toks();
        let Some(slot) = seq.recurrent_state_idx() else {
            return Ok(None);
        };
        let hybrid = self.cache.hybrid();
        let seq_kv = seq.normal_cache_ref();
        let attention = |i: usize| seq_kv.get(i).and_then(Option::as_ref);
        let p = (0..hybrid.num_layers())
            .find(|&i| matches!(hybrid.caches[i], HybridLayerCache::Attention(_)))
            .and_then(attention)
            .map_or(0, KvCache::current_seq_len);
        if p == 0 || p > toks.len() {
            return Ok(None);
        }
        let mut kv = Vec::with_capacity(hybrid.num_layers());
        for (i, c) in hybrid.caches.iter().enumerate() {
            kv.push(match c {
                HybridLayerCache::Attention(_) => {
                    match attention(i).map(|layer| kv_to_host(layer, p)).transpose()?.flatten() {
                        Some(host) => Some(host),
                        None => return Ok(None),
                    }
                }
                HybridLayerCache::Recurrent(_) => None,
            });
        }
        let gdn_end = hybrid.titan_snapshot_physical_host(slot)?;
        drop(hybrid);
        // qwen4exp: the QSA indexer keys cut like the KV; the PLE history is per point
        let mut keys = Vec::new();
        for (layer, l) in self.layers.iter().enumerate() {
            if let Some(qsa) = &l.qsa {
                match qsa.snapshot_keys(slot, p)? {
                    Some(k) => keys.push((layer, k)),
                    None => return Ok(None),
                }
            }
        }
        let history_end = self.slot_history(slot, p)?;
        self.spec.lock().expect("spec state poisoned").switch_to(slot);
        let mut points = self
            .prefix_points
            .lock()
            .expect("prefix points poisoned")
            .remove(&slot)
            .unwrap_or_default();
        let mut mtp_kv = None;
        if self.mtp.is_some() {
            // points need the MTP rows before them; the end point also the hidden at p - 1
            match self.mtp_export(toks, p)? {
                Some((host, h_last, reach)) => {
                    points.retain(|pt| pt.len <= reach);
                    if let (true, Some(history)) = (reach == p, history_end) {
                        points.push(Arc::new(HybridPrefixPoint { len: p, boundary: false, gdn: gdn_end, mtp_hidden: Some(h_last), windows: Vec::new(), history }));
                    }
                    mtp_kv = Some(host);
                }
                None => points.clear(),
            }
        } else if let Some(history) = history_end {
            points.push(Arc::new(HybridPrefixPoint { len: p, boundary: false, gdn: gdn_end, mtp_hidden: None, windows: Vec::new(), history }));
        }
        points.retain(|pt| pt.len <= p);
        if points.is_empty() {
            return Ok(None);
        }
        Ok(Some(HybridPrefixEntry { tokens: toks[..p].to_vec(), kv, mtp_kv, points, keys }))
    }

    /// Put a prefix-cache hit into place before the sequence's prompt step: its attention KV (cut
    /// to the resume point, with room for the whole prompt), the recurrent state of its slot, the
    /// MTP KV and pending hidden, and the entry's points up to the resume point.
    pub(crate) fn prefix_restore(&self, seq: &mut crate::sequence::Sequence) -> Result<()> {
        let Some(resume) = seq.take_hybrid_resume() else {
            return Ok(());
        };
        let q = resume.len;
        let entry = &resume.entry;
        let slot = seq
            .recurrent_state_idx()
            .ok_or_else(|| candle_core::Error::msg("prefix restore: sequence has no recurrent slot"))?;
        let point = entry
            .points
            .iter()
            .find(|p| p.len == q)
            .ok_or_else(|| candle_core::Error::msg("prefix restore: no resume point"))?;
        // the sequence holds the prompt tokens after the resume point
        let total = q + seq.get_toks().len();
        let cap = self.kv_reserve_len(total + 1).max(q);
        let mut hybrid = self.cache.hybrid();
        let max_seq_len = hybrid.config().max_seq_len;
        let mut caches = Vec::with_capacity(entry.kv.len());
        for (i, kv) in entry.kv.iter().enumerate() {
            caches.push(match kv {
                Some((k, v)) => Some(kv_from_host(k, v, q, cap, max_seq_len, self.layer_device(i))?),
                None => None,
            });
        }
        hybrid.titan_restore_slot(slot, &point.gdn)?;
        drop(hybrid);
        for h in &point.history {
            let ple = self.layers[h.layer].ple.as_ref().ok_or_else(|| candle_core::Error::msg("prefix restore: history for a layer without PLE"))?;
            ple.restore(slot, q, &h.tokens, &h.rows, self.layer_device(h.layer))?;
        }
        for (layer, k) in &entry.keys {
            let qsa = self.layers[*layer].qsa.as_ref().ok_or_else(|| candle_core::Error::msg("prefix restore: keys for a layer without QSA"))?;
            qsa.restore_keys(slot, k, q, self.layer_device(*layer))?;
        }
        *seq.normal_cache() = caches;
        if self.mtp.is_some() {
            let mut st = self.spec.lock().expect("spec state poisoned");
            st.switch_to(slot);
            if st.stats.steps > 0 || mtp_prof_wall() || mtp_prof_on() {
                log_mtp_stats(&st.stats);
            }
            st.last = None;
            st.verify = None;
            match (&entry.mtp_kv, &point.mtp_hidden) {
                (Some((k, v)), Some(h)) if k.dim(2)? >= q => {
                    st.mtp_kv = Some(kv_from_host(k, v, q, cap, self.max_seq_len, &self.device)?);
                    st.mtp_len = q;
                    st.pending = Some((q - 1, h.to_device(&self.device)?));
                    st.mtp_valid = true;
                }
                _ => {
                    st.mtp_kv = None;
                    st.pending = None;
                    st.mtp_valid = false;
                }
            }
        }
        self.prefix_points
            .lock()
            .expect("prefix points poisoned")
            .insert(slot, entry.points.iter().filter(|p| p.len <= q).cloned().collect());
        Ok(())
    }
}

struct SpecRollback {
    spec: Arc<Mutex<SpecState>>,
    hybrid: Arc<Mutex<HybridCache>>,
    dflash_pending: Option<super::qwen35_dflash::PendingTaps>,
}

impl crate::speculative::unpaged::SpeculativeRollback for SpecRollback {
    /// Keep the first `keep_len` positions of `seq_id`: the verification's rows up to and including the last
    /// accepted draft. Attention layers truncate; GDN layers get the state saved after that row.
    fn keep(&self, seq_id: usize, keep_len: usize) -> Result<()> {
        let Some(slot) = self.hybrid.lock().expect("hybrid cache poisoned").slot_of_sequence(seq_id) else {
            candle_core::bail!("qwen35 rollback: sequence {seq_id} holds no recurrent slot");
        };
        let mut st = self.spec.lock().expect("spec state poisoned");
        st.switch_to(slot);
        let Some(rec) = st.verify.take() else {
            return Ok(());
        };
        let kept = keep_len.saturating_sub(rec.start).clamp(1, rec.rows);
        if let Some(pending) = &self.dflash_pending {
            super::qwen35_dflash::truncate_pending(pending, rec.slot, rec.start + kept)?;
        }
        if let Some((mtp, extra)) = st.lookup_drafted.take() {
            let got = (kept - 1).saturating_sub(mtp).min(extra);
            st.lookup_budget = if got == extra { (st.lookup_budget * 2).min(LOOKUP_BUDGET_MAX) } else { got + 1 };
        }
        let stats = &mut st.stats;
        stats.steps += 1;
        stats.drafted += (rec.rows - 1) as u64;
        stats.accepted += (kept - 1) as u64;
        crate::titan_monitor::mtp_step((rec.rows - 1) as u64, (kept - 1) as u64);
        for i in 0..kept - 1 {
            stats.by_pos[i.min(7)] += 1;
        }
        if stats.steps.is_multiple_of(200) {
            log_mtp_stats(stats);
        }
        let mut hybrid = self.hybrid.lock().expect("hybrid cache poisoned");
        let slot = [rec.slot as u32];
        match &rec.gdn {
            GdnRollback::States(layers) if kept < rec.rows => {
                for (layer, snaps) in layers {
                    let (conv, recurrent) = &snaps[kept - 1];
                    let Some(HybridLayerCache::Recurrent(pool)) = hybrid.get_mut(*layer) else {
                        candle_core::bail!("qwen35 rollback: layer {layer} is not recurrent");
                    };
                    pool.scatter_conv_state_for_indices(&slot, conv)?;
                    pool.scatter_recurrent_state_for_indices(&slot, recurrent)?;
                }
            }
            GdnRollback::Replay(layers) if kept > 1 => {
                for (layer, step, rows) in layers {
                    let Some(HybridLayerCache::Recurrent(pool)) = hybrid.get_mut(*layer) else {
                        candle_core::bail!("qwen35 rollback: layer {layer} is not recurrent");
                    };
                    // the slot's pool rows themselves: the decode kernels update them in place
                    let mut cache = GdnLayerCache {
                        conv_state: pool.conv_state_row(rec.slot)?,
                        recurrent_state: pool.recurrent_state_row(rec.slot)?,
                    };
                    for row in &rows[..kept - 1] {
                        step.apply(&mut cache, row)?;
                    }
                }
            }
            _ => {}
        }
        if kept < rec.rows {
            hybrid.truncate_sequence_attention_to(seq_id, rec.start + kept)?;
        }
        Ok(())
    }
}

fn log_mtp_stats(s: &MtpStats) {
    let rate = if s.drafted > 0 { s.accepted as f64 / s.drafted as f64 } else { 0.0 };
    let by_pos = s
        .by_pos
        .iter()
        .take_while(|&&c| c > 0)
        .map(|c| format!("{:.2}", *c as f64 / s.steps.max(1) as f64))
        .collect::<Vec<_>>()
        .join(" ");
    if mtp_prof_on() || mtp_prof_wall() {
        tracing::info!("titan mtp prof: {}", prof_report());
    }
    tracing::info!(
        "titan mtp stats: {} verify steps, {} drafted, {} accepted ({:.1}%), {:.2} tokens/step, per-position acceptance [{by_pos}], draft time {:.0} ms",
        s.steps,
        s.drafted,
        s.accepted,
        100.0 * rate,
        1.0 + s.accepted as f64 / s.steps.max(1) as f64,
        s.draft_time.as_secs_f64() * 1e3
    );
}

/// Log-probabilities kept per position by `TITAN_TF_DUMP`.
const TF_TOPK: usize = 64;

/// `TITAN_TF_DUMP=<file>` (evaluation): every chunk of a batch-1 chunked prompt pass also runs the LM head over all
/// its positions and appends `u32 first position, u32 rows`, then per position `u32 next token (u32::MAX past the
/// end), f32 its log-probability, TF_TOPK x (u32 id, f32 log-probability)` (teacher-forced KL / perplexity).
fn tf_dump(output: &Arc<dyn QuantMethod>, x: &Tensor, tokens: &[u32], start: usize) -> Result<()> {
    static FILE: mistralrs_quant::titan_cfg::GenCell<Option<std::sync::Mutex<std::fs::File>>> = mistralrs_quant::titan_cfg::GenCell::new();
    let Some(f) = FILE.get_or_init(|| {
        let path = mistralrs_quant::titan_cfg::var("TITAN_TF_DUMP").ok()?;
        std::fs::OpenOptions::new().create(true).append(true).open(path).ok().map(std::sync::Mutex::new)
    }) else {
        return Ok(());
    };
    if x.dim(0)? != 1 {
        return Ok(());
    }
    use std::io::Write;
    let logits: Vec<Vec<f32>> = output.forward(&x.contiguous()?)?.to_dtype(DType::F32)?.squeeze(0)?.to_vec2()?;
    let mut buf = Vec::with_capacity(8 + logits.len() * (8 + TF_TOPK * 8));
    buf.extend_from_slice(&(start as u32).to_le_bytes());
    buf.extend_from_slice(&(logits.len() as u32).to_le_bytes());
    let mut idx: Vec<u32> = Vec::new();
    for (i, row) in logits.iter().enumerate() {
        let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let lse = max + row.iter().map(|&v| (v - max).exp() as f64).sum::<f64>().ln() as f32;
        let next = tokens.get(start + i + 1).copied().unwrap_or(u32::MAX);
        let lp = if (next as usize) < row.len() { row[next as usize] - lse } else { 0.0 };
        buf.extend_from_slice(&next.to_le_bytes());
        buf.extend_from_slice(&lp.to_le_bytes());
        idx.clear();
        idx.extend(0..row.len() as u32);
        idx.select_nth_unstable_by(TF_TOPK, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        idx.truncate(TF_TOPK);
        idx.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        for &t in &idx {
            buf.extend_from_slice(&t.to_le_bytes());
            buf.extend_from_slice(&(row[t as usize] - lse).to_le_bytes());
        }
    }
    if let Ok(mut f) = f.lock() {
        let _ = f.write_all(&buf);
    }
    Ok(())
}

/// `TITAN_LAYER_DUMP_BIN=<file>`: every layer output (record `layer`) and mixer output plus residual
/// (record `1000 + layer`) of every prompt pass (or prompt chunk) of batch 1,
/// exact: per record `layer, first position, rows, cols` as u32 LE, then the rows as F32 LE. For
/// diffing a chunked prompt pass against the whole one (see titan-engine m4/chunk/layerbin.py).
fn layer_dump_bin(layer: usize, start: usize, x: &Tensor) -> Result<()> {
    static FILE: mistralrs_quant::titan_cfg::GenCell<Option<std::sync::Mutex<std::fs::File>>> = mistralrs_quant::titan_cfg::GenCell::new();
    let Some(f) = FILE.get_or_init(|| {
        let path = mistralrs_quant::titan_cfg::var("TITAN_LAYER_DUMP_BIN").ok()?;
        std::fs::File::create(path).ok().map(std::sync::Mutex::new)
    }) else {
        return Ok(());
    };
    if x.dim(0)? != 1 {
        return Ok(());
    }
    use std::io::Write;
    let rows: Vec<Vec<f32>> = x.to_dtype(DType::F32)?.squeeze(0)?.to_vec2()?;
    let mut buf = Vec::with_capacity(16 + rows.len() * rows.first().map_or(0, Vec::len) * 4);
    for v in [layer, start, rows.len(), rows.first().map_or(0, Vec::len)] {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    for v in rows.iter().flatten() {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    if let Ok(mut f) = f.lock() {
        let _ = f.write_all(&buf);
    }
    Ok(())
}

/// `TITAN_LAYER_DUMP=<file>`: per layer output of the prompt pass, in the shape llama.cpp's
/// llama-eval-callback prints `l_out-N` (sum over the tensor, first/last 3 values of each token row),
/// for a layer-by-layer diff against llama.cpp (see titan-engine m4/layerdiff.py).
fn layer_dump(layer: usize, x: &Tensor) -> Result<()> {
    static FILE: mistralrs_quant::titan_cfg::GenCell<Option<std::sync::Mutex<std::fs::File>>> = mistralrs_quant::titan_cfg::GenCell::new();
    let Some(f) = FILE.get_or_init(|| {
        let path = mistralrs_quant::titan_cfg::var("TITAN_LAYER_DUMP").ok()?;
        std::fs::File::create(path).ok().map(std::sync::Mutex::new)
    }) else {
        return Ok(());
    };
    use std::io::Write;
    let rows: Vec<Vec<f32>> = x.to_dtype(DType::F32)?.squeeze(0)?.to_vec2()?;
    let sum: f64 = rows.iter().flatten().map(|v| *v as f64).sum();
    let mut line = format!("{layer} {sum:.6}");
    for r in &rows {
        let n = r.len();
        for v in r[..3].iter().chain(&r[n - 3..]) {
            line.push_str(&format!(" {v:.4}"));
        }
    }
    line.push('\n');
    if let Ok(mut f) = f.lock() {
        let _ = f.write_all(line.as_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{permute_units, split_ba, v_gather_index, v_head_perm};

    // qwen3next.cpp: mixed_ba viewed as [2r, n_k], b = elements 0..r of each K head's group, a = r..2r
    #[test]
    fn split_ba_matches_llama_cpp_views() {
        let (n_k, r, rb) = (4, 3, 2);
        let rows: Vec<u8> = (0..2 * r * n_k).flat_map(|j| [j as u8; 2]).collect();
        let (b, a) = split_ba(&rows, rb, n_k, r);
        let first = |v: &[u8]| v.chunks(rb).map(|c| c[0] as usize).collect::<Vec<_>>();
        let want_b: Vec<usize> = (0..n_k).flat_map(|kh| (0..r).map(move |i| kh * 2 * r + i)).collect();
        let want_a: Vec<usize> = want_b.iter().map(|j| j + r).collect();
        assert_eq!(first(&b), want_b);
        assert_eq!(first(&a), want_a);
    }

    // conversion/qwen.py _reorder_v_heads: [n_k, r, d] -> [r, n_k, d]
    fn converter_reorder(grouped: &[u8], n_k: usize, r: usize, d: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(grouped.len());
        for vi in 0..r {
            for kh in 0..n_k {
                let h = kh * r + vi;
                out.extend_from_slice(&grouped[h * d..(h + 1) * d]);
            }
        }
        out
    }

    #[test]
    fn v_gather_index_matches_converter() {
        // the activation must be reordered exactly as the converter reordered ssm_out's input columns
        for (n_k, n_v, d) in [(16, 32, 128), (16, 48, 128), (4, 12, 3)] {
            let grouped: Vec<u32> = (0..(n_v * d) as u32).collect();
            let idx = v_gather_index(&v_head_perm(n_k, n_v), d);
            let gathered: Vec<u32> = idx.iter().map(|&i| grouped[i as usize]).collect();
            let bytes: Vec<u8> = grouped.iter().flat_map(|v| v.to_le_bytes()).collect();
            let tiled: Vec<u32> = converter_reorder(&bytes, n_k, n_v / n_k, d * 4)
                .chunks(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(gathered, tiled, "n_k={n_k} n_v={n_v}");
        }
    }

    #[test]
    fn v_head_perm_inverts_converter() {
        for (n_k, n_v, d) in [(16, 32, 3), (16, 48, 3), (16, 48, 1), (4, 20, 2), (8, 8, 2)] {
            let grouped: Vec<u8> = (0..n_v * d).map(|i| i as u8).collect();
            let mut data = converter_reorder(&grouped, n_k, n_v / n_k, d);
            permute_units(&mut data, 0, 1, 0, d, &v_head_perm(n_k, n_v));
            assert_eq!(data, grouped, "n_k={n_k} n_v={n_v}");
        }
    }
}
