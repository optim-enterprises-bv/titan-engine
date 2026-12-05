//! titan fork-local GGUF loading, registered alongside upstream's native GGUF loader.
//!
//! mistral.rs v0.9.4 (1fdb451) loads GGUF checkpoints through bindings into its native models and
//! dropped the `quantized_*` models. The titan models (tiered experts with the AVX2 CPU twin, MTP
//! from the GGUF nextn head, piecewise CUDA graphs, chunked prefill, the hybrid prefix cache) live
//! on that older path, and upstream's native models cannot run them on titan (sync/upstream-bench.md).
//! So `GGUFLoader::load_model_from_path` sends the architectures below here, as the fork's
//! `GGUFPipeline` did before the sync, and upstream's native path handles every other GGUF:
//!
//! - `qwen35moe`, `qwen35`, `qwen3next`: `quantized_qwen35_moe` (hybrid GDN + attention, MTP)
//! - `gpt-oss`: `quantized_gpt_oss` (tiered MXFP4 experts)
//! - `qwen3moe`: `quantized_qwen3_moe` when `TITAN_TIERED=1` (M1 tiering); upstream otherwise
//!
//! `TITAN_GGUF_ROUTE=upstream` sends everything to upstream's loader (comparisons). The titan path
//! runs without PagedAttention (the fork's MTP, hybrid prefix cache and chunked prefill are unpaged).

use crate::pipeline::llg::build_llg_factory;
use crate::pipeline::text_models_inputs_processor::{InputMetadata, ModelInputs};
use crate::pipeline::{
    AnyMoePipelineMixin, CacheManager, CacheManagerMixin, EitherCache, ForwardInputsResult,
    GeneralMetadata, IsqPipelineMixin, MetadataMixin, ModelCategory, ModelForwardContext,
    ModelKind, ModelPaths, PreProcessingMixin, RecurrentBatchKind, RecurrentMetadata,
};
use crate::device_map::{self, DeviceMapper};
use crate::distributed::WorkerTransferData;
use crate::gguf::{
    get_gguf_chat_template, titan_convert_gguf_to_hf_tokenizer, Content, GGUFArchitecture,
    GgufTokenizerConversion,
};
use crate::kv_cache::{FullCacheManager, HybridCacheManager, NormalCacheManager};
use crate::paged_attention::AttentionImplementation;
use crate::pipeline::chat_template::{calculate_eos_tokens, BeginEndUnkPadTok, GenerationConfig};
use crate::pipeline::loaders::DeviceMappedModelLoader;
use crate::pipeline::sampling::sample_and_add_toks;
use crate::pipeline::{get_chat_template, ChatTemplate, Modalities, SupportedModality};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::Sequence;
use crate::utils::gguf_metadata::{ContentConfig, GgufDeviceMapLoaderInner};
use crate::utils::model_config::FromGGUF;
use crate::utils::tokenizer::get_tokenizer;
use crate::{
    distributed, models::quantized_gpt_oss::ModelWeights as QGptOss,
    models::quantized_inkling2::ModelWeights as QInkling2,
    models::quantized_kimi_linear::ModelWeights as QKimiLinear,
    models::quantized_qwen35_moe::ModelWeights as QQwen35MoE,
    models::quantized_qwen3_moe::ModelWeights as QQwen3MoE, DeviceMapSetting, PagedAttentionConfig,
    Pipeline, Topology, TryIntoDType,
};
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use either::Either;
use mistralrs_quant::IsqType;
use rand_isaac::Isaac64Rng;
use std::any::Any;
use std::sync::Arc;
use std::{env, fs};
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::{info, warn};

/// Default VRAM the tiered auto plan leaves for CUDA graph memory when `TITAN_CUDA_GRAPHS=1`.
const TITAN_CUDA_GRAPHS_RESERVE_MIB: usize = 256;
/// Rows of a batched verification the row-exact matmul takes in one launch (`mmvq_rows::MAX_ROWS`).
const MAX_VERIFY_ROWS: usize = 8;

/// The titan architecture of a GGUF file (its `general.architecture`), when it loads through the
/// fork-local models.
pub(super) fn titan_arch(paths: &dyn ModelPaths) -> Result<Option<String>> {
    if mistralrs_quant::titan_cfg::var("TITAN_GGUF_ROUTE").is_ok_and(|v| v == "upstream") {
        return Ok(None);
    }
    let Some(first) = paths.get_weight_filenames().first() else {
        return Ok(None);
    };
    let mut file = fs::File::open(first)?;
    let content = candle_core::quantized::gguf_file::Content::read(&mut file)
        .map_err(|e| anyhow::anyhow!("reading GGUF header of {}: {e}", first.display()))?;
    let arch = match content.metadata.get("general.architecture") {
        Some(candle_core::quantized::gguf_file::Value::String(s)) => s.clone(),
        _ => return Ok(None),
    };
    let titan = match arch.as_str() {
        "qwen35moe" | "qwen35" | "qwen3next" | "qwen4exp" | "gpt-oss" | "kimi-linear" | "inkling2" | "inkling2_loop" => true,
        "qwen3moe" => mistralrs_quant::TieredExperts::enabled(),
        _ => false,
    };
    Ok(titan.then_some(arch))
}

enum Model {
    Qwen3MoE(QQwen3MoE),
    Qwen35MoE(QQwen35MoE),
    GptOss(QGptOss),
    KimiLinear(QKimiLinear),
    Inkling2(QInkling2),
}

/// The Bonsai GGUF chat template inserts the `<|vision_start|><|image_pad|><|vision_end|>` tokens
/// itself, so the prompt prefixer is a no-op.
struct BonsaiPrefixer;
impl crate::pipeline::MultimodalPromptPrefixer for BonsaiPrefixer {}

/// Loaded Bonsai vision front-end held alongside the text model for the GGUF VL path.
struct BonsaiVision {
    tower: crate::vision_models::qwen3_vl::vision::Qwen3VLVisionModel,
    image_token_id: u32,
    device: Device,
}

pub struct TitanGGUFPipeline {
    model: Model,
    vision: Option<BonsaiVision>,
    tokenizer: Arc<Tokenizer>,
    chat_template: Arc<ChatTemplate>,
    model_id: String,
    metadata: Arc<GeneralMetadata>,
    generation_defaults: Option<crate::ModelGenerationDefaults>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    #[cfg(feature = "cuda")]
    cuda_sparse_rejection: std::sync::Mutex<Option<crate::speculative::CudaSparseRejectionWorkspace>>,
}

/// What the titan path needs of the `GGUFLoader` that routed here.
pub(super) struct TitanLoadArgs<'a> {
    pub model_id: Option<&'a String>,
    pub quantized_model_id: &'a str,
    pub no_kv_cache: bool,
    pub chat_template: Option<&'a String>,
    pub jinja_explicit: Option<&'a String>,
    pub topology: Option<&'a Topology>,
    pub kind: ModelKind,
    /// Resolved clip mmproj GGUF paths (Bonsai vision); empty for text-only.
    pub mmproj_paths: Vec<std::path::PathBuf>,
}

/// RAM at or above which the hybrid prefix cache gets `AUTO_PREFIX_CACHE_MIB` (a 30k-token agent turn is ~1.6 GiB of
/// FP8 KV plus GDN resume points, above the 1280 MiB default, so each turn fell back to an older, shorter entry).
const AUTO_PREFIX_CACHE_MIN_RAM_GIB: u64 = 24;
const AUTO_PREFIX_CACHE_MIB: &str = "6144";
const AUTO_PREFIX_CACHE_ENTRIES: &str = "4";
/// Models whose files exceed this share of RAM keep host experts in the GGUF mmap and stream them for prefill.
const AUTO_MMAP_RAM_SHARE: f64 = 0.6;
/// Tensors read in place from the mmap whatever the expert placement (qwen4exp's 11.5 GB PLE table), left out of the
/// file size `AUTO_MMAP_RAM_SHARE` is compared with: owned, page-locked host experts stream to the staging ring by DMA,
/// mapped ones are re-read from the file every prompt chunk (Qwen4-35B-A3B 30k prompt 35 s -> 16 s).
const ALWAYS_MAPPED: &[&str] = &["per_layer_token_embd.weight"];
/// VRAM headroom (MiB) kept next to the weights and KV when deciding whether KV goes to host RAM.
const AUTO_KV_HEADROOM_MIB: u64 = 1536;
/// VRAM kept free (prompt chunks, kernel workspaces) when sizing the context of a model that cannot offload layers.
const AUTO_NOOFFLOAD_HEADROOM_MIB: u64 = 2560;
/// The automatic context never goes below this (agent prompts need >= 128k).
const AUTO_MIN_CTX: usize = 131072;

fn total_ram_bytes() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemTotal:"))?.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map_or(0, |kib| kib << 10)
}

#[cfg(feature = "cuda")]
fn total_vram_bytes(device: &Device) -> u64 {
    use candle_core::cuda::cudarc::driver::result;
    let Device::Cuda(dev) = device else {
        return 0;
    };
    if dev.cuda_stream().context().bind_to_thread().is_err() {
        return 0;
    }
    result::mem_get_info().map_or(0, |(_, total)| total as u64)
}

#[cfg(not(feature = "cuda"))]
fn total_vram_bytes(_device: &Device) -> u64 {
    0
}

/// Every titan path this model supports, as automatic defaults (`titan_cfg::set_auto`; explicit settings win).
fn auto_settings(arch: &str, paths: &dyn ModelPaths, device: &Device, max_seq_len: Option<usize>) -> Result<std::collections::HashMap<String, String>> {
    let mut auto = std::collections::HashMap::new();
    let mut put = |k: &str, v: &str| {
        auto.insert(k.to_string(), v.to_string());
    };
    let files = paths.get_weight_filenames();
    let Some(first) = files.first() else {
        return Ok(std::collections::HashMap::new());
    };
    let file_bytes: u64 = files.iter().filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum();
    let always_mapped: u64 = files
        .iter()
        .filter_map(|f| candle_core::quantized::gguf_file::Content::read(&mut std::fs::File::open(f).ok()?).ok())
        .flat_map(|c| {
            c.tensor_infos
                .iter()
                .filter(|(n, _)| ALWAYS_MAPPED.contains(&n.as_str()))
                .map(|(_, i)| (i.shape.elem_count() / i.ggml_dtype.block_size() * i.ggml_dtype.type_size()) as u64)
                .collect::<Vec<_>>()
        })
        .sum();
    let mut file = std::fs::File::open(first)?;
    let content = candle_core::quantized::gguf_file::Content::read(&mut file)
        .map_err(|e| anyhow::anyhow!("reading GGUF header of {}: {e}", first.display()))?;
    let md = &content.metadata;
    let get = |k: &str| md.get(&format!("{arch}.{k}")).and_then(|v| v.to_u32().ok()).map(|v| v as u64);
    let (ram, vram) = (total_ram_bytes(), total_vram_bytes(device));

    // One context length for the VRAM plan and the request limit: the GGUF's own, capped by an explicit
    // `--max-seq-len` (the CLI's default is not a choice) and TITAN_MAX_SEQ_LEN. The plan used the CLI value (4096 by
    // default) while requests were held to the GGUF's 262144, so long prompts ran out of the memory never planned.
    let native = get("context_length").map(|c| c as usize);
    let requested = max_seq_len.filter(|&c| c != crate::AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN);
    let configured = mistralrs_quant::titan_cfg::var("TITAN_MAX_SEQ_LEN").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&c| c > 0);
    let ctx = [native, requested, configured].into_iter().flatten().min();
    if let Some(c) = ctx {
        put("TITAN_MAX_SEQ_LEN", &c.to_string());
    }
    let max_seq_len = ctx.or(max_seq_len);

    let moe = matches!(arch, "qwen35moe" | "qwen3moe" | "qwen3next" | "gpt-oss" | "qwen4exp");
    if moe {
        // F8E4M3 KV (half the VRAM of BF16 at the same decode speed) allocated once at the full context
        put("TITAN_KV_FP8", "1");
        put("TITAN_KV_PREALLOC", "1");
        // KV grows into expert VRAM as contexts need it and gives it back for shorter ones (ensure_kv_room): the
        // full window with the short-context speed (Qwen3.6, 16 GB: 101 vs 87 tok/s at short contexts)
        put("TITAN_KV_DYNAMIC", "1");
        put("TITAN_TIERED", "1");
        put("TITAN_TIERED_GPU_FRACTION", "auto");
        // long prompts (262k window) need the pfs staging ring and prompt temporaries next to the preallocated KV:
        // 1536 left ~900 MiB free at runtime and fell back to CPU-twin prefill; 2560 ran 25k-250k prompts cleanly
        put("TITAN_TIERED_RESERVE_MIB", "2560");
        put("TITAN_PFS", "1");
        put("TITAN_PFS_HEADROOM_MIB", "768");
        put("TITAN_DOORBELL", "1");
        put("TITAN_CPU_ONEPASS", "1");
        let dir = first.parent().map(|d| d.to_path_buf()).unwrap_or_default();
        let candidates = [
            std::path::PathBuf::from(format!("{}.expert-profile.txt", first.display())),
            dir.join("expert-profile.txt"),
        ];
        if let Some(p) = candidates.iter().find(|p| p.is_file()) {
            put("TITAN_TIERED_PROFILE", &p.display().to_string());
        }
        if ram > 0 && file_bytes.saturating_sub(always_mapped) as f64 > AUTO_MMAP_RAM_SHARE * ram as f64 {
            // measured on the 125B (78.5 GB, 30 GB RAM): 2048-token chunks stream each expert once per chunk, and the
            // 1536 MiB reserve ran a 6k prompt out of memory next to the staging ring
            put("TITAN_TIERED_MMAP", "1");
            put("TITAN_PREFILL_CHUNK", "2048");
            put("TITAN_TIERED_RESERVE_MIB", "3584");
        }
    }
    if arch == "qwen35moe" {
        // MTP verification rows computed exactly as the decode steps they replace (row-exact matvecs, no bf16 narrowing):
        // MTP's output equals plain decode's, and it measured faster (Qwen3.6-35B-A3B: 112 vs 107 tok/s)
        put("TITAN_VERIFY_MMQ", "0");
        put("TITAN_DENSE_BF16_MATVEC", "0");
    }
    if matches!(arch, "inkling2" | "inkling2_loop") {
        // 8 full-attention visits x 8 KV heads x (128 + 128) = 32 KiB/token in BF16: a 128k window (4 GiB) does not fit
        // next to the 12.4 GB weights of Inkling 2 Mini on a 16 GB card, and Inkling cannot offload layers. F8E4M3 halves
        // it, allocated once so a long prompt does not grow the cache through reallocations.
        put("TITAN_KV_FP8", "1");
        put("TITAN_KV_PREALLOC", "1");
    }
    if matches!(arch, "qwen35moe" | "qwen35" | "qwen3next") {
        put("TITAN_CUDA_GRAPHS", "1");
        put("TITAN_CUDA_GRAPHS_RESERVE_MIB", "64");
    }

    // MTP when the file carries the head and its experts have a kernel (candle's indexed MoE has none for MXFP4)
    let nextn = crate::models::quantized_qwen35_moe::nextn_predict_layers(md, arch);
    if nextn > 0 && matches!(arch, "qwen35moe" | "qwen35") {
        let mtp_block = get("block_count").map(|b| b as usize - nextn).unwrap_or(0);
        let mxfp4 = content.tensor_infos.iter().any(|(n, t)| {
            n.starts_with(&format!("blk.{mtp_block}.ffn_")) && t.ggml_dtype == candle_core::quantized::GgmlDType::MXFP4
        });
        if !mxfp4 {
            put("TITAN_MTP", if arch == "qwen35moe" { "2" } else { "1" });
        }
    }

    // dense hybrid: KV in host RAM when weights plus the full-context KV do not fit the card
    if arch == "qwen35" {
        if let (Some(ctx), Some(blocks), Some(kv_heads), Some(k), Some(v)) = (
            max_seq_len,
            get("block_count"),
            get("attention.head_count_kv"),
            get("attention.key_length"),
            get("attention.value_length"),
        ) {
            let interval = get("full_attention_interval").unwrap_or(1).max(1);
            let kv_bytes = (blocks / interval) * kv_heads * (k + v) * 2 * ctx as u64;
            if vram > 0 && file_bytes + kv_bytes + (AUTO_KV_HEADROOM_MIB << 20) > vram {
                put("TITAN_KV_HOST", "1");
                // the KV starts on the GPU (F8E4M3, flash kernels) and only a sequence that outgrows the VRAM moves to
                // host RAM (Huihui 27B Q3_K_XL: host KV decoded 16.6 tok/s at 25k context)
                put("TITAN_KV_SPILL", "1");
                // a dense prompt chunk's working set next to a grown KV (512 MiB ran a 60k prompt out of memory)
                put("TITAN_KV_MARGIN_MIB", "1536");
                put("TITAN_KV_FP8", "1");
                put("TITAN_KV_PREALLOC", "1");
                put("TITAN_KV_DYNAMIC", "1");
            }
        }
    }

    if ram >= AUTO_PREFIX_CACHE_MIN_RAM_GIB << 30 && matches!(arch, "qwen35moe" | "qwen35" | "qwen3next" | "qwen4exp" | "kimi-linear") {
        put("TITAN_PREFIX_CACHE_MIB", AUTO_PREFIX_CACHE_MIB);
        put("TITAN_PREFIX_CACHE_ENTRIES", AUTO_PREFIX_CACHE_ENTRIES);
    }
    Ok(auto)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load(
    args: TitanLoadArgs<'_>,
    arch_name: &str,
    paths: &dyn ModelPaths,
    dtype: &dyn TryIntoDType,
    device: &Device,
    silent: bool,
    mut mapper: DeviceMapSetting,
    in_situ_quant: Option<IsqType>,
    paged_attn_config: Option<PagedAttentionConfig>,
) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
    info!("GGUF architecture `{arch_name}`: titan fork-local loader (TITAN_GGUF_ROUTE=upstream for upstream's)");
    if in_situ_quant.is_some() {
        anyhow::bail!("You are trying to in-situ quantize a GGUF model. This will not do anything.");
    }
    if paged_attn_config.is_some() {
        warn!("titan GGUF models run without PagedAttention (MTP, hybrid prefix cache and chunked prefill are unpaged); disabling it");
    }
    let auto_ctx = match &mapper {
        DeviceMapSetting::Auto(crate::AutoDeviceMapParams::Text { max_seq_len, .. })
        | DeviceMapSetting::Auto(crate::AutoDeviceMapParams::Multimodal { max_seq_len, .. }) => Some(*max_seq_len),
        _ => None,
    };
    mistralrs_quant::titan_cfg::set_auto(auto_settings(arch_name, paths, device, auto_ctx)?);
    // the plan sizes the KV for the context requests are held to
    let planned_ctx = mistralrs_quant::titan_cfg::var("TITAN_MAX_SEQ_LEN").ok().and_then(|v| v.trim().parse::<usize>().ok());
    if let (
        Some(ctx),
        DeviceMapSetting::Auto(
            crate::AutoDeviceMapParams::Text { max_seq_len, .. } | crate::AutoDeviceMapParams::Multimodal { max_seq_len, .. },
        ),
    ) = (planned_ctx, &mut mapper)
    {
        if *max_seq_len != ctx {
            tracing::info!("titan context: planning VRAM for {ctx} tokens (CLI --max-seq-len {max_seq_len})");
            *max_seq_len = ctx;
        }
    }

    let mut readers = Vec::new();
    for filename in paths.get_weight_filenames() {
        readers.push(std::fs::File::open(filename)?);
    }
    // titan tiered experts read host experts in place from the page cache (TITAN_TIERED_MMAP=1)
    // qwen4exp's PLE n-gram table (tens of GB) is read in place from the mmap
    let needs_mmap = arch_name == "qwen4exp";
    let mmaps = if mistralrs_quant::TieredExperts::mmap_enabled() || needs_mmap {
        readers
            .iter()
            .zip(paths.get_weight_filenames())
            .map(|(f, path)| {
                let m = unsafe { memmap2::Mmap::map(f)? };
                mistralrs_quant::titan_register_mapped_file(m.as_ptr() as usize, m.len(), path);
                // TITAN_TIERED_MADV=hugepage|random: whole-file advice (mmap cost experiments)
                let _ = match mistralrs_quant::titan_cfg::var("TITAN_TIERED_MADV").as_deref() {
                    Ok("hugepage") => m.advise(memmap2::Advice::HugePage),
                    Ok("random") => m.advise(memmap2::Advice::Random),
                    _ => Ok(()),
                };
                Ok(Arc::new(m))
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let mut readers = readers.iter_mut().collect::<Vec<_>>();
    let mut model = Content::from_readers(&mut readers)?;
    if !mmaps.is_empty() {
        model = model.with_mmaps(mmaps)?;
    }
    if !silent {
        model.print_metadata()?;
    }
    let arch = model.arch();

    let mut num_layers = model.get_metadata()[&format!("{arch}.block_count")].to_u32()? as usize;
    if matches!(
        arch,
        GGUFArchitecture::Qwen35 | GGUFArchitecture::Qwen35MoE | GGUFArchitecture::Qwen3Next | GGUFArchitecture::Qwen4Exp
    ) {
        // the nextn (MTP) blocks are not trunk layers; the model loads them on the main device
        num_layers -= crate::models::quantized_qwen35_moe::nextn_predict_layers(
            model.get_metadata(),
            &arch.to_string(),
        );
    }

    // the CLI builds multimodal params when it found a projector next to the model (ignored here)
    if let DeviceMapSetting::Auto(crate::AutoDeviceMapParams::Multimodal {
        max_seq_len,
        max_batch_size,
        ..
    }) = mapper
    {
        mapper = DeviceMapSetting::Auto(crate::AutoDeviceMapParams::Text {
            max_seq_len,
            max_batch_size,
        });
    }
    // TITAN_ADMIT sizes each request's KV from the loader's own numbers. This must not live in the
    // Auto device-map branch: `-n 0:N` is an explicit map, so a dense model loaded that way never
    // set it and every admission logged "kv <n> tokens 0 MiB" - admitting 36k prompts that then
    // OOM'd in the prompt step. Per token the seq-len and batch terms cancel, so size it here.
    {
        let devices = device_map::get_all_similar_devices(device)?;
        let kv_dtype = dtype.try_into_dtype(&devices.iter().collect::<Vec<_>>())?;
        let kv_dtype = if device.is_cuda() && crate::kv_cache::cuda_kv_fp8() { DType::F8E4M3 } else { kv_dtype };
        let inner = GgufDeviceMapLoaderInner { model: &model, arch };
        let cfg = inner.model_config("this is a dummy config!")?;
        let frac = inner.kv_cache_layer_fraction("this is a dummy config!")?;
        let kv_layers = (cfg.num_layers() as f64 * frac).ceil() as usize;
        // TITAN_KV_HOST keeps the KV in host RAM: none of it is device memory
        let per_token = if device.is_cuda() && crate::titan_hostkv::enabled() {
            0
        } else {
            kv_layers * cfg.num_kv_heads() * (cfg.k_head_dim() + cfg.v_head_dim()) * kv_dtype.size_in_bytes()
        };
        tracing::info!(
            "titan admit sizing: {kv_layers} kv layers x {} heads x ({}+{}) x {:?} = {} bytes/token",
            cfg.num_kv_heads(), cfg.k_head_dim(), cfg.v_head_dim(), kv_dtype, per_token
        );
        crate::titan_admit::set_kv_bytes_per_token(per_token);
    }
    // Inkling cannot put layers on the CPU, so a context whose KV does not fit next to the weights fails the load
    // (its native 1M tokens = 4 GiB of BF16 KV on top of 12.4 GB of weights on a 16 GB card). Without an explicit
    // context, halve the automatic one until weights + KV + headroom fit the card, never below 128k tokens.
    if matches!(arch_name, "inkling2" | "inkling2_loop") && device.is_cuda() && auto_ctx == Some(crate::AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN)
        && !mistralrs_quant::titan_cfg::is_explicit("TITAN_MAX_SEQ_LEN")
    {
        if let DeviceMapSetting::Auto(
            crate::AutoDeviceMapParams::Text { max_seq_len, .. } | crate::AutoDeviceMapParams::Multimodal { max_seq_len, .. },
        ) = &mut mapper
        {
            let per_token = crate::titan_admit::kv_bytes_per_token() as u64;
            let weights: u64 = paths.get_weight_filenames().iter().filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum();
            let vram = total_vram_bytes(device);
            let fits = |ctx: usize| weights + per_token * ctx as u64 + (AUTO_NOOFFLOAD_HEADROOM_MIB << 20) <= vram;
            let mut ctx = *max_seq_len;
            while ctx > AUTO_MIN_CTX && !fits(ctx) {
                ctx = (ctx / 2).max(AUTO_MIN_CTX);
            }
            if vram > 0 && ctx != *max_seq_len {
                tracing::info!(
                    "titan context: {} tokens of KV ({} MiB) do not fit next to the weights on this card; using {ctx} (all layers on the GPU)",
                    *max_seq_len, (per_token * *max_seq_len as u64) >> 20
                );
                *max_seq_len = ctx;
                mistralrs_quant::titan_cfg::put_auto("TITAN_MAX_SEQ_LEN", &ctx.to_string());
            }
        }
    }
    if let DeviceMapSetting::Auto(params) = mapper.clone() {
        crate::titan_monitor::set_max_seq_len(params.max_seq_len());
        let devices = device_map::get_all_similar_devices(device)?;
        let dtype = dtype.try_into_dtype(&devices.iter().collect::<Vec<_>>())?;
        let model = GgufDeviceMapLoaderInner {
            model: &model,
            arch,
        };
        // titan tiered experts: the auto GPU fraction must leave room for the KV cache of this
        // context length, sized the same way the device map sizes it.
        if mistralrs_quant::TieredExperts::wants_auto_plan() {
            let cfg = model.model_config("this is a dummy config!")?;
            let frac = model.kv_cache_layer_fraction("this is a dummy config!")?;
            // the KV's own dtype (F8E4M3 with TITAN_KV_FP8), not the model's
            let kv_dtype = if device.is_cuda() && crate::kv_cache::cuda_kv_fp8() { DType::F8E4M3 } else { dtype };
            // TITAN_KV_DYNAMIC: the plan holds the base context's KV; longer contexts take expert VRAM as they come
            let plan_ctx = if crate::kv_cache::cuda_kv_dynamic() {
                params.max_seq_len().min(crate::kv_cache::cuda_kv_base())
            } else {
                params.max_seq_len()
            };
            let per_layer = params.max_batch_size()
                * cfg.num_kv_heads()
                * plan_ctx
                * (cfg.k_head_dim() + cfg.v_head_dim())
                * kv_dtype.size_in_bytes();
            let kv = (per_layer as f64 * cfg.num_layers() as f64 * frac).ceil() as usize;
            // TITAN_CUDA_GRAPHS=1: graph memory (captured decode segments) comes from its own pool
            let graphs = if mistralrs_quant::titan_cfg::flag("TITAN_CUDA_GRAPHS", false) {
                mistralrs_quant::titan_cfg::var("TITAN_CUDA_GRAPHS_RESERVE_MIB")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(TITAN_CUDA_GRAPHS_RESERVE_MIB)
                    << 20
            } else {
                0
            };
            mistralrs_quant::TieredExperts::set_auto_extra_reserve(kv + graphs);
        }
        let layer_sizes_in_bytes =
            model.layer_sizes_in_bytes("this is a dummy config!", dtype, 1, None)?;
        let non_mapped_size_in_bytes =
            model.non_mapped_size_in_bytes("this is a dummy config!", dtype, 1, None, None)?;
        let total_model_size_in_bytes =
            layer_sizes_in_bytes.iter().sum::<usize>() + non_mapped_size_in_bytes;
        let new = model.get_device_layers(
            "this is a dummy config!",
            num_layers,
            layer_sizes_in_bytes,
            non_mapped_size_in_bytes,
            total_model_size_in_bytes,
            &devices,
            dtype,
            &params,
            None,
        )?;
        mapper = DeviceMapSetting::Map(new);
    }

    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = &device {
        unsafe { dev.disable_event_tracking() };
    }

    let use_nccl = mistralrs_quant::distributed::use_nccl();
    let available_devices = if let Ok(payload) = env::var(distributed::IS_DAEMON_FLAG) {
        let payload: WorkerTransferData = serde_json::from_str(&payload)?;
        let WorkerTransferData::Init { worker_rank, .. } = payload;
        vec![candle_core::Device::new_cuda(worker_rank + 1)?]
    } else if use_nccl {
        vec![candle_core::Device::new_cuda(0)?]
    } else {
        device_map::get_all_similar_devices(device)?
    };
    let pipeline_mapper =
        mapper.into_mapper(num_layers, device, args.topology, &available_devices)?;
    let mapper = mapper.into_mapper(num_layers, device, args.topology, &available_devices)?;

    let GgufTokenizerConversion {
        tokenizer,
        bos,
        eos,
        unk,
    } = if paths.get_tokenizer_filename().to_string_lossy().is_empty() {
        titan_convert_gguf_to_hf_tokenizer(&model)?
    } else {
        GgufTokenizerConversion {
            tokenizer: get_tokenizer(paths.get_tokenizer_filename(), None)?,
            bos: None,
            eos: None,
            unk: None,
        }
    };

    // Only load gguf chat template if there is nothing else
    let gguf_chat_template =
        if paths.get_template_filename().is_none() && args.chat_template.is_none() {
            get_gguf_chat_template(&model)?
        } else {
            None
        };

    let model_config_metadata: ContentConfig = (&model).into();
    let internal_dtype = mapper.get_min_dtype(dtype)?;
    let attention = AttentionImplementation::Eager;

    let mut model = match arch {
        GGUFArchitecture::Qwen3MoE => Model::Qwen3MoE(QQwen3MoE::from_gguf(
            model,
            device,
            mapper,
            attention,
            internal_dtype,
        )?),
        GGUFArchitecture::Qwen35 | GGUFArchitecture::Qwen35MoE | GGUFArchitecture::Qwen3Next | GGUFArchitecture::Qwen4Exp => {
            Model::Qwen35MoE(QQwen35MoE::from_gguf(
                model,
                device,
                mapper,
                attention,
                internal_dtype,
            )?)
        }
        GGUFArchitecture::GptOss => Model::GptOss(QGptOss::from_gguf(
            model,
            device,
            mapper,
            attention,
            internal_dtype,
        )?),
        GGUFArchitecture::KimiLinear => Model::KimiLinear(QKimiLinear::from_gguf(
            model,
            device,
            mapper,
            attention,
            internal_dtype,
        )?),
        GGUFArchitecture::Inkling2 | GGUFArchitecture::Inkling2Loop => Model::Inkling2(QInkling2::from_gguf(
            model,
            device,
            mapper,
            attention,
            internal_dtype,
        )?),
        a => anyhow::bail!("titan GGUF loader: unsupported architecture `{a:?}`"),
    };

    // Bonsai vision: a clip mmproj turns the qwen35 text model into an image+text model.
    let vision = if !args.mmproj_paths.is_empty() {
        match &mut model {
            Model::Qwen35MoE(m) => {
                let tower = crate::models::bonsai_vision::load_bonsai_vision_tower(
                    &args.mmproj_paths[0],
                    device,
                )?;
                let image_token_id = crate::models::bonsai_vision::BONSAI_IMAGE_PAD_TOKEN;
                m.set_image_token_id(Some(image_token_id));
                info!("titan: Bonsai vision tower loaded from {:?}, image_token_id {image_token_id}", args.mmproj_paths[0]);
                Some(BonsaiVision {
                    tower,
                    image_token_id,
                    device: device.clone(),
                })
            }
            _ => {
                warn!("titan: --mmproj given but arch is not qwen35; ignoring the projector");
                None
            }
        }
    } else {
        None
    };

    let gen_conf: Option<GenerationConfig> = match paths.get_gen_conf_filename() {
        Some(f) => Some(serde_json::from_str(&fs::read_to_string(f)?)?),
        None => None,
    };
    let chat_template_explicit = paths
        .get_chat_template_explicit()
        .as_ref()
        .map(|x| x.to_string_lossy().to_string());
    let mut chat_template = get_chat_template(
        paths,
        args.jinja_explicit,
        chat_template_explicit.as_ref(),
        args.chat_template,
        gguf_chat_template,
    );

    let gguf_max_seq_len = match model {
        Model::Qwen3MoE(ref p) => p.max_seq_len,
        Model::Qwen35MoE(ref p) => p.max_seq_len,
        Model::GptOss(ref p) => p.max_seq_len,
        Model::KimiLinear(ref p) => p.max_seq_len,
        Model::Inkling2(ref p) => p.max_seq_len,
    };
    let max_seq_len = capped_max_seq_len(gguf_max_seq_len);
    crate::titan_monitor::set_max_seq_len(max_seq_len);
    let llg_factory = build_llg_factory(tokenizer.clone())?;
    let num_hidden_layers = match model {
        Model::Qwen3MoE(ref model) => model.cache.normal().0.len(),
        Model::Qwen35MoE(ref model) => model.cache.hybrid().num_layers(),
        Model::GptOss(ref model) => model.cache.normal().0.len(),
        Model::KimiLinear(ref model) => model.cache.hybrid().num_layers(),
        Model::Inkling2(ref model) => model.cache.hybrid().num_layers(),
    };

    if chat_template.bos_token.is_none() {
        if let Some(v) = bos {
            chat_template.bos_token = Some(BeginEndUnkPadTok(Either::Left(v)));
        }
    }
    if chat_template.eos_token.is_none() {
        if let Some(v) = eos {
            chat_template.eos_token = Some(BeginEndUnkPadTok(Either::Left(v)));
        }
    }
    if chat_template.unk_token.is_none() {
        if let Some(v) = unk {
            chat_template.unk_token = Some(BeginEndUnkPadTok(Either::Left(v)));
        }
    }

    let generation_defaults = gen_conf
        .as_ref()
        .and_then(GenerationConfig::generation_defaults);
    let eos = calculate_eos_tokens(&chat_template, gen_conf.as_ref(), &tokenizer);
    Ok(Arc::new(Mutex::new(TitanGGUFPipeline {
        model,
        vision,
        tokenizer: tokenizer.into(),
        chat_template: Arc::new(chat_template),
        model_id: args
            .model_id
            .cloned()
            .unwrap_or_else(|| args.quantized_model_id.to_string()),
        metadata: Arc::new(GeneralMetadata {
            max_seq_len,
            llg_factory: Some(llg_factory),
            no_kv_cache: args.no_kv_cache,
            no_prefix_cache: false,
            num_hidden_layers,
            eos_tok: eos,
            kind: args.kind,
            is_xlora: false,
            activation_dtype: internal_dtype,
            sliding_window: None,
            cache_config: None,
            cache_engine: None,
            model_metadata: Some(Arc::new(model_config_metadata)),
            modalities: Modalities {
                input: vec![SupportedModality::Text],
                output: vec![SupportedModality::Text],
            },
            loaded_for_uqff_write: false,
        }),
        generation_defaults,
        mapper: pipeline_mapper,
        #[cfg(feature = "cuda")]
        cuda_sparse_rejection: std::sync::Mutex::new(None),
    })))
}

impl PreProcessingMixin for TitanGGUFPipeline {
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        Some(self.chat_template.clone())
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        if self.vision.is_some() {
            Some(Arc::new(crate::vision_models::preprocessor_config::PreProcessorConfig {
                patch_size: Some(16),
                merge_size: Some(2),
                temporal_patch_size: Some(2),
                image_mean: Some([0.5, 0.5, 0.5]),
                image_std: Some([0.5, 0.5, 0.5]),
                max_pixels: Some(4_000_000),
                ..Default::default()
            }))
        } else {
            None
        }
    }

    fn get_processor(&self) -> Arc<dyn crate::pipeline::Processor> {
        if self.vision.is_some() {
            Arc::new(crate::vision_models::qwen3_vl::Qwen3VLProcessor::new(None))
        } else {
            Arc::new(crate::pipeline::processing::BasicProcessor)
        }
    }
}

impl IsqPipelineMixin for TitanGGUFPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> Result<()> {
        anyhow::bail!("You are trying to in-situ requantize a GGML model. This will not do anything.")
    }
}

impl CacheManagerMixin for TitanGGUFPipeline {
    fn clone_in_cache(&self, seqs: &mut [&mut Sequence]) -> candle_core::Result<()> {
        match self.cache() {
            EitherCache::Full(_) => FullCacheManager.clone_in_cache(self, seqs, false),
            EitherCache::Normal(_) => NormalCacheManager.clone_in_cache(self, seqs, false),
            EitherCache::Hybrid(_) => HybridCacheManager.clone_in_cache(self, seqs, false),
        }
    }
    fn clone_out_cache(&self, seqs: &mut [&mut Sequence]) {
        match self.cache() {
            EitherCache::Full(_) => FullCacheManager.clone_out_cache(self, seqs, false),
            EitherCache::Normal(_) => NormalCacheManager.clone_out_cache(self, seqs, false),
            EitherCache::Hybrid(_) => HybridCacheManager.clone_out_cache(self, seqs, false),
        }
    }
    fn set_none_cache(
        &self,
        seqs: &mut [&mut Sequence],
        _reset_non_granular: bool,
        modify_draft_cache: bool,
        load_preallocated_cache: bool,
    ) -> candle_core::Result<()> {
        match self.cache() {
            EitherCache::Full(_) => {
                FullCacheManager.set_none_cache(self, seqs, modify_draft_cache, false)
            }
            EitherCache::Normal(_) => NormalCacheManager.set_none_cache(
                self,
                seqs,
                modify_draft_cache,
                load_preallocated_cache,
            ),
            EitherCache::Hybrid(_) => HybridCacheManager.set_none_cache(
                self,
                seqs,
                modify_draft_cache,
                load_preallocated_cache,
            ),
        }
    }
    fn cache(&self) -> &EitherCache {
        match self.model {
            Model::Qwen3MoE(ref model) => &model.cache,
            Model::Qwen35MoE(ref model) => &model.cache,
            Model::GptOss(ref model) => &model.cache,
            Model::KimiLinear(ref model) => &model.cache,
            Model::Inkling2(ref model) => &model.cache,
        }
    }
}

impl MetadataMixin for TitanGGUFPipeline {
    fn device(&self) -> Device {
        match self.model {
            Model::Qwen3MoE(ref model) => model.device.clone(),
            Model::Qwen35MoE(ref model) => model.device.clone(),
            Model::GptOss(ref model) => model.device.clone(),
            Model::KimiLinear(ref model) => model.device.clone(),
            Model::Inkling2(ref model) => model.device.clone(),
        }
    }
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        Some(self.tokenizer.clone())
    }
    fn name(&self) -> String {
        self.model_id.clone()
    }
    fn reset_non_granular_state(&self) {}
    fn titan_reset_graphs(&self) {
        #[cfg(feature = "cuda")]
        if let Model::Qwen35MoE(ref model) = self.model {
            model.reset_graphs();
        }
    }
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn generation_defaults(&self) -> Option<crate::ModelGenerationDefaults> {
        self.generation_defaults.clone()
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        Some(&*self.mapper)
    }
}

#[async_trait::async_trait]
impl Pipeline for TitanGGUFPipeline {
    fn requires_uniform_completion_batch(&self) -> bool {
        false
    }

    /// qwen35 with host KV decodes sequences of different lengths together (`HybridCache::ragged`).
    fn supports_ragged_completion_batch(&self) -> bool {
        matches!(self.model, Model::Qwen35MoE(_))
            && self.metadata.cache_engine.is_none()
            && crate::titan_hostkv::enabled()
    }

    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> Result<ForwardInputsResult, candle_core::Error> {
        if self.vision.is_some() {
            return self.forward_inputs_vision(inputs, return_raw_logits);
        }
        let ModelInputs {
            input_ids,
            input_ids_full: _,
            seqlen_offsets,
            seqlen_offsets_full: _,
            context_lens,
            position_ids,
            paged_attn_meta,
            flash_meta,
            flash_meta_full: _,
            recurrent_batch_kind,
            adapter_leases: _,
        } = *inputs.downcast().expect("Downcast failed.");
        // The titan models run unpaged: v0.9.4 builds paged metadata only with a cache engine.
        let paged_attn_meta = match (&self.metadata.cache_engine, &paged_attn_meta) {
            (None, _) => None,
            (Some(_), None) => candle_core::bail!("Forward step expected a PagedAttention input metadata."),
            (Some(engine), Some(meta)) => Some((engine.get_kv_cache().clone(), meta)),
        };
        // The fork's unpaged MTP verifies staged drafts as a (multi-row) decode step; v0.9.4 tags
        // those rows `SpeculativeDecode`, which the titan models treat as `Decode`, as before.
        let recurrent_batch_kind = match recurrent_batch_kind {
            RecurrentBatchKind::SpeculativeDecode => RecurrentBatchKind::Decode,
            other => other,
        };
        let logits = match self.model {
            Model::Qwen3MoE(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::GptOss(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Qwen35MoE(ref model) => {
                // TITAN_KV_DYNAMIC: KV room for this step (experts give up VRAM as the context grows)
                let need = seqlen_offsets.iter().max().copied().unwrap_or(0) + input_ids.dim(1)? + 1;
                let fresh = input_ids.dim(1)? > 1 && seqlen_offsets.iter().all(|&o| o == 0);
                model.ensure_kv_room(need, fresh, input_ids.dim(1)?)?;
                let recurrent_metadata = {
                    let hybrid = model.cache.hybrid();
                    hybrid.state_indices().cloned().map(|indices| {
                        RecurrentMetadata::new(
                            recurrent_batch_kind,
                            indices,
                            hybrid.state_indices_host().map(ToOwned::to_owned),
                        )
                    })
                };
                let mut ctx = ModelForwardContext::new(
                    &seqlen_offsets,
                    &context_lens,
                    &position_ids,
                    paged_attn_meta
                        .as_ref()
                        .map(|(kv_cache, meta)| (kv_cache.as_slice(), *meta)),
                    &flash_meta,
                )
                .with_recurrent_batch_kind(recurrent_batch_kind)
                .with_recurrent_metadata(recurrent_metadata);
                model.forward(&input_ids, &mut ctx)?
            }
            Model::KimiLinear(ref model) => {
                let recurrent_metadata = {
                    let hybrid = model.cache.hybrid();
                    hybrid.state_indices().cloned().map(|indices| {
                        RecurrentMetadata::new(
                            recurrent_batch_kind,
                            indices,
                            hybrid.state_indices_host().map(ToOwned::to_owned),
                        )
                    })
                };
                let mut ctx = ModelForwardContext::new(&seqlen_offsets, &context_lens, &position_ids, None, &flash_meta)
                    .with_recurrent_batch_kind(recurrent_batch_kind)
                    .with_recurrent_metadata(recurrent_metadata);
                model.forward(&input_ids, &mut ctx)?
            }
            Model::Inkling2(ref model) => {
                let recurrent_metadata = {
                    let hybrid = model.cache.hybrid();
                    hybrid.state_indices().cloned().map(|indices| {
                        RecurrentMetadata::new(
                            recurrent_batch_kind,
                            indices,
                            hybrid.state_indices_host().map(ToOwned::to_owned),
                        )
                    })
                };
                let mut ctx = ModelForwardContext::new(&seqlen_offsets, &context_lens, &position_ids, None, &flash_meta)
                    .with_recurrent_batch_kind(recurrent_batch_kind)
                    .with_recurrent_metadata(recurrent_metadata);
                model.forward(&input_ids, &mut ctx)?
            }
        };
        if return_raw_logits {
            Ok(ForwardInputsResult::RawLogits { logits })
        } else {
            Ok(ForwardInputsResult::CausalGeneration { logits })
        }
    }

    async fn sample_causal_gen(
        &self,
        seqs: &mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> Result<(), candle_core::Error> {
        sample_and_add_toks(self, seqs, logits, prefix_cacher, disable_eos_stop, rng).await
    }

    fn category(&self) -> ModelCategory {
        if self.vision.is_some() {
            ModelCategory::Multimodal {
                prefixer: Arc::new(BonsaiPrefixer),
                video_sampling: crate::VideoFrameSampling::default(),
            }
        } else {
            ModelCategory::Text
        }
    }

    fn attach_speculative(
        &mut self,
        config: crate::speculative::SpeculativeConfig,
    ) -> Result<(), candle_core::Error> {
        if matches!(&self.model, Model::Inkling2(m) if m.has_dflash()) {
            return Ok(());
        }
        match config {
            crate::speculative::SpeculativeConfig::Off => Ok(()),
            crate::speculative::SpeculativeConfig::Mtp(cfg) => match self.mtp_model() {
                Some(m) => {
                    if cfg.n_predict.is_some_and(|n| Some(n) != m.mtp_draft_len()) {
                        warn!(
                            "GGUF MTP draft length comes from TITAN_MTP ({:?}), ignoring --mtp-n-predict",
                            m.mtp_draft_len()
                        );
                    }
                    Ok(())
                }
                None => candle_core::bail!(
                    "GGUF MTP: set TITAN_MTP=<draft tokens> for a qwen35moe GGUF with nextn layers, without PagedAttention"
                ),
            },
            #[allow(unreachable_patterns)]
            _ => candle_core::bail!("titan GGUF models support MTP speculation only"),
        }
    }

    fn verifies_unpaged_speculation(&self) -> bool {
        self.mtp_model().is_some() || self.dflash_model().is_some()
    }

    fn hybrid_prefix_restore(&self, seq: &mut Sequence) -> Result<(), candle_core::Error> {
        match &self.model {
            Model::Qwen35MoE(m) if self.metadata.cache_engine.is_none() => m.prefix_restore(seq),
            Model::Inkling2(m) if self.metadata.cache_engine.is_none() => m.prefix_restore(seq),
            _ => candle_core::bail!("this GGUF model cannot resume a hybrid prefix-cache entry"),
        }
    }

    fn supports_hybrid_prefix(&self) -> bool {
        true
    }

    fn hybrid_prefix_export(
        &self,
        seq: &Sequence,
    ) -> Result<Option<crate::kv_cache::HybridPrefixEntry>, candle_core::Error> {
        match &self.model {
            Model::Qwen35MoE(m) if self.metadata.cache_engine.is_none() => m.prefix_export(seq),
            Model::Inkling2(m) if self.metadata.cache_engine.is_none() => m.prefix_export(seq),
            _ => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_sample_speculative_causal_gen(
        &mut self,
        seqs: &mut [&mut Sequence],
        logits: &[Tensor],
        batched_logits: Option<&Tensor>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        _metadata: Option<crate::pipeline::text_models_inputs_processor::PagedAttentionMeta>,
        logger: &crate::IntervalLogger,
    ) -> Result<bool, candle_core::Error> {
        let rollback = match self.dflash_model() {
            Some(m) => m.spec_rollback(),
            None => self.mtp_model().map(|m| m.spec_rollback()),
        };
        let Some(rollback) = rollback else {
            crate::speculative::driver::clear_staged_speculative_tokens(seqs);
            return Ok(false);
        };
        let cache = crate::speculative::unpaged::UnpagedSpeculativeCacheAccess::new(rollback);
        crate::speculative::driver::try_sample_speculative_causal_gen(
            self,
            seqs,
            logits,
            batched_logits,
            prefix_cacher,
            disable_eos_stop,
            rng,
            &cache,
            logger,
        )
        .await
    }
}

impl TitanGGUFPipeline {
    /// Bonsai vision forward: downcast the shared vision ModelInputs, run the tower on pixel_values
    /// to image embeds, build Qwen3-VL 3D mrope positions, and run the qwen35 model with both on the
    /// ctx (prefill). Decode steps (no pixel_values) fall through to the plain text forward.
    fn forward_inputs_vision(
        &self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> Result<ForwardInputsResult, candle_core::Error> {
        let v = *inputs
            .downcast::<crate::vision_models::ModelInputs>()
            .expect("titan vision: expected vision ModelInputs");
        let crate::vision_models::ModelInputs {
            input_ids,
            seqlen_offsets,
            context_lens,
            position_ids,
            pixel_values,
            model_specific_args,
            paged_attn_meta,
            flash_meta,
            recurrent_batch_kind,
            ..
        } = v;

        let Model::Qwen35MoE(ref model) = self.model else {
            candle_core::bail!("titan vision: only qwen35 supports the Bonsai vision path");
        };
        let bv = self.vision.as_ref().expect("vision loaded");

        let (image_embeds, vision_positions) = if let Some(pv) = pixel_values.as_ref() {
            let grid = model_specific_args
                .downcast_ref::<crate::vision_models::qwen3_vl::Qwen3VLVisionSpecificArgs>()
                .and_then(|a| a.image_grid_thw.clone())
                .ok_or_else(|| candle_core::Error::msg("titan vision: missing image_grid_thw"))?;
            let pv = pv.to_device(&bv.device)?.to_dtype(DType::BF16)?;
            let (embeds, _deepstack) = bv.tower.forward(&pv, &grid)?;
            let g = grid.to_dtype(DType::U32)?.to_vec2::<u32>()?;
            let (t, gh, gw) = (g[0][0] as usize, g[0][1] as usize / 2, g[0][2] as usize / 2);
            let ids_host = input_ids.flatten_all()?.to_dtype(DType::U32)?.to_vec1::<u32>()?;
            let vpos = crate::models::bonsai_vision::vision_mrope_positions(
                &ids_host,
                bv.image_token_id,
                (t, gh, gw),
                &bv.device,
            )?;
            (Some(embeds), Some(vpos))
        } else {
            (None, None)
        };

        let paged_attn_meta = match (&self.metadata.cache_engine, &paged_attn_meta) {
            (None, _) => None,
            (Some(_), None) => {
                candle_core::bail!("Forward step expected a PagedAttention input metadata.")
            }
            (Some(engine), Some(meta)) => Some((engine.get_kv_cache().clone(), meta)),
        };
        let recurrent_batch_kind = match recurrent_batch_kind {
            RecurrentBatchKind::SpeculativeDecode => RecurrentBatchKind::Decode,
            other => other,
        };
        let recurrent_metadata = {
            let hybrid = model.cache.hybrid();
            hybrid.state_indices().cloned().map(|indices| {
                RecurrentMetadata::new(
                    recurrent_batch_kind,
                    indices,
                    hybrid.state_indices_host().map(ToOwned::to_owned),
                )
            })
        };
        let mut ctx = ModelForwardContext::new(
            &seqlen_offsets,
            &context_lens,
            &position_ids,
            paged_attn_meta
                .as_ref()
                .map(|(kv_cache, meta)| (kv_cache.as_slice(), *meta)),
            &flash_meta,
        )
        .with_recurrent_batch_kind(recurrent_batch_kind)
        .with_recurrent_metadata(recurrent_metadata)
        .with_image_embeds(image_embeds)
        .with_vision_positions(vision_positions);
        let logits = model.forward(&input_ids, &mut ctx)?;
        if return_raw_logits {
            Ok(ForwardInputsResult::RawLogits { logits })
        } else {
            Ok(ForwardInputsResult::CausalGeneration { logits })
        }
    }
    /// The inkling2 model when it drafts with a DFlash drafter (unpaged caches only).
    fn dflash_model(&self) -> Option<&QInkling2> {
        match &self.model {
            Model::Inkling2(m) if m.has_dflash() && self.metadata.cache_engine.is_none() => Some(m),
            _ => None,
        }
    }

    /// The qwen35moe model when it drafts with its MTP block (unpaged caches only).
    fn mtp_model(&self) -> Option<&QQwen35MoE> {
        match &self.model {
            Model::Qwen35MoE(m) if m.has_mtp() && self.metadata.cache_engine.is_none() => Some(m),
            _ => None,
        }
    }
}

impl crate::speculative::driver::SpeculativePipelineExt for TitanGGUFPipeline {
    fn has_speculative_proposer(&self) -> bool {
        self.mtp_model().is_some() || self.dflash_model().is_some()
    }

    /// A plan at the TITAN_MTP draft length for one sequence, or with host KV for a batch whose verification
    /// rows fit the row-exact matmul. The MTP block keeps each sequence's trunk hidden rows itself.
    fn speculative_plan(&self, batch_size: usize) -> Option<crate::speculative::SpeculativeBatchPlan> {
        if let Some(m) = self.dflash_model() {
            let draft = m.dflash_draft_len()?;
            return (batch_size == 1).then(|| crate::speculative::SpeculativeBatchPlan::new(draft).without_target_hiddens());
        }
        let m = self.mtp_model()?;
        let draft = m.mtp_draft_len()?;
        let batched = self.supports_ragged_completion_batch() && batch_size * (draft + 1) <= MAX_VERIFY_ROWS;
        if batch_size != 1 && !batched {
            return None;
        }
        // context lookup drafts fill a verification up to the rows one launch takes
        let width = if crate::titan_lookup::enabled() { (MAX_VERIFY_ROWS / batch_size - 1).max(draft) } else { draft };
        Some(crate::speculative::SpeculativeBatchPlan::new(width).without_target_hiddens())
    }

    fn speculative_observe(&self, _observation: crate::speculative::SpeculativeBatchObservation) {}

    fn speculative_bypass(&mut self, _seq_ids: &[usize]) -> candle_core::Result<()> {
        Ok(())
    }

    fn speculative_target_hiddens(
        &self,
        rows: &[(usize, usize)],
    ) -> candle_core::Result<Option<Tensor>> {
        match self.mtp_model() {
            Some(m) => m.mtp_target_hiddens(rows),
            None => Ok(None),
        }
    }

    fn speculative_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposeBatchCtx<'_>,
    ) -> candle_core::Result<Option<crate::speculative::SpeculativeProposalBatch>> {
        if let Some(m) = self.dflash_model() {
            let proposals = ctx
                .sequences
                .iter()
                .zip(ctx.base_lens)
                .map(|(seq, &pos_c)| {
                    let draft = match seq.recurrent_state_idx() {
                        Some(slot) => m.speculative_draft(slot, seq.get_toks(), pos_c, ctx.proposal_len)?,
                        None => Vec::new(),
                    };
                    Ok(crate::speculative::SpeculativeProposal::new(draft))
                })
                .collect::<candle_core::Result<Vec<_>>>()?;
            return Ok(Some(crate::speculative::SpeculativeProposalBatch::new(proposals)));
        }
        let Some(m) = self.mtp_model() else {
            return Ok(None);
        };
        // a sequence that cannot draft gets an empty proposal: the driver runs it without one
        let mut drafts = ctx
            .sequences
            .iter()
            .zip(ctx.base_lens)
            .map(|(seq, &pos_c)| match seq.recurrent_state_idx() {
                Some(slot) => m.speculative_draft(slot, seq.get_toks(), pos_c, ctx.proposal_len),
                None => Ok(Vec::new()),
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        // a batch verifies one width: shorter drafts are padded (a padded token counts only where it is the
        // target's own next token, and the rows before it do not depend on it), so no sequence loses its draft
        let width = drafts.iter().map(Vec::len).max().unwrap_or(0);
        if ctx.sequences.len() > 1 {
            for (d, seq) in drafts.iter_mut().zip(ctx.sequences) {
                let fill = d.last().or(seq.get_toks().last()).copied().unwrap_or(0);
                d.resize(width, fill);
            }
        }
        let proposals = drafts.into_iter().map(crate::speculative::SpeculativeProposal::new).collect::<Vec<_>>();
        Ok(Some(crate::speculative::SpeculativeProposalBatch::new(proposals)))
    }

    fn speculative_prepare_propose(
        &mut self,
        _ctx: crate::speculative::SpeculativeProposePrepareCtx<'_>,
    ) -> candle_core::Result<Option<Box<dyn crate::speculative::SpeculativeProposePreparation>>>
    {
        Ok(None)
    }

    /// The rollback of rejected rows happens in the unpaged cache guard (`finish_verification`).
    fn speculative_commit(
        &mut self,
        _rows: &[crate::speculative::SpeculativeCommitRow],
    ) -> candle_core::Result<()> {
        Ok(())
    }

    fn build_speculative_verify_inputs(
        &self,
        input_meta: InputMetadata,
    ) -> candle_core::Result<Box<dyn Any>> {
        Ok(Box::new(ModelInputs {
            input_ids: input_meta.input,
            input_ids_full: None,
            seqlen_offsets: input_meta.positions,
            seqlen_offsets_full: None,
            context_lens: input_meta.context_lens,
            position_ids: input_meta.position_ids,
            paged_attn_meta: input_meta.paged_attn_meta,
            flash_meta: input_meta.flash_meta,
            flash_meta_full: None,
            recurrent_batch_kind: RecurrentBatchKind::Decode,
            adapter_leases: Arc::from([]),
        }))
    }

    #[cfg(feature = "cuda")]
    fn cuda_sparse_rejection_workspace(
        &self,
    ) -> &std::sync::Mutex<Option<crate::speculative::CudaSparseRejectionWorkspace>> {
        &self.cuda_sparse_rejection
    }
}

impl AnyMoePipelineMixin for TitanGGUFPipeline {}

/// The context length requests are held to: the GGUF's `context_length`, capped by the configured
/// `[models.device] max_seq_len` (TITAN_MAX_SEQ_LEN, set per model by the swap config). Without the cap a
/// model whose GGUF says 262144 accepted prompts far past the configured 32k/65k, and on host-RAM KV one
/// such request asks for ~8 GiB of host memory.
fn capped_max_seq_len(gguf: usize) -> usize {
    let configured = mistralrs_quant::titan_cfg::var("TITAN_MAX_SEQ_LEN").ok();
    match configured.as_deref().map(str::trim).map(str::parse::<usize>) {
        Some(Ok(n)) if n > 0 => {
            let len = n.min(gguf);
            tracing::info!("titan context: {len} tokens (configured {n}, GGUF {gguf})");
            len
        }
        Some(_) => {
            tracing::warn!("titan context: TITAN_MAX_SEQ_LEN={:?} is not a positive number; using the GGUF's {gguf}", configured.unwrap_or_default());
            gguf
        }
        None => gguf,
    }
}
