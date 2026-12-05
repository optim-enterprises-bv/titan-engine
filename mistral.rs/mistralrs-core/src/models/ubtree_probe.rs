//! Offline acceptance probe for a UBTree (DFlash backbone + bigram selector) drafter on the GGUF qwen35 trunk.
//! `TITAN_UBTREE_PROBE=<draft dir>` with `TITAN_UBTREE_DUMP=<file>`: every eager batch-1 decode step drafts one block
//! from the step's input token and the taps of all earlier positions, and appends the drafter's top-k per position.
//! Nothing is verified; the target's own greedy output is the reference. The selector's token factor tables are written
//! once to `<file>.factors`.

use std::io::Write;
use std::sync::Mutex;

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use mistralrs_quant::QuantMethod;

use crate::speculative::dflash::{CtxAppend, DFlashDraftModel, DFlashLoadTarget};

const SEQ: usize = 0;
const TOP_K: usize = 64;
const FACTOR_CHUNK: usize = 4096;
const RECORD_MAGIC: u32 = 0x5542_5432;
const FACTORS_MAGIC: u32 = 0x5542_4631;

pub(crate) struct UbProbe {
    drafter: DFlashDraftModel,
    taps: Vec<usize>,
    /// `(rank, hidden)` F32
    hidden_projection: Tensor,
    dump: String,
    caught: Mutex<Vec<Tensor>>,
}

fn var(name: &str) -> Option<String> {
    mistralrs_quant::titan_cfg::var(name).ok().filter(|v| !v.is_empty())
}

fn selector_tensor(st: &candle_core::safetensors::MmapedSafetensors, name: &str, device: &Device) -> Result<Tensor> {
    st.load(&format!("ubtree_selector.{name}"), device)?.to_dtype(DType::F32)
}

impl UbProbe {
    pub(crate) fn load(
        n_layers: usize,
        hidden: usize,
        device: &Device,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Option<Self>> {
        let Some(dir) = var("TITAN_UBTREE_PROBE") else {
            return Ok(None);
        };
        let dump = var("TITAN_UBTREE_DUMP").ok_or_else(|| candle_core::Error::msg("TITAN_UBTREE_PROBE needs TITAN_UBTREE_DUMP"))?;
        let mut config = crate::speculative::MtpConfig::new(dir.clone(), None);
        config.draft_sampling_method = crate::speculative::MtpDraftSamplingMethod::Greedy;
        let drafter = DFlashDraftModel::load(
            &config,
            DFlashLoadTarget {
                num_layers: n_layers,
                hidden_size: hidden,
                yarn_rope_config: None,
                device,
                dtype: DType::BF16,
                host_selector_codebooks: false,
                parkable_weights: false,
            },
            false,
        )?;
        let weights = std::path::Path::new(&dir).join("model.safetensors");
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(&weights)? };
        let hidden_projection = selector_tensor(&st, "hidden_projection.weight", device)?;
        let factors = format!("{dump}.factors");
        if !std::path::Path::new(&factors).exists() {
            let raw = std::fs::read_to_string(std::path::Path::new(&dir).join("config.json")).map_err(candle_core::Error::wrap)?;
            let vocab = serde_json::from_str::<serde_json::Value>(&raw)
                .map_err(candle_core::Error::wrap)?
                .get("vocab_size")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| candle_core::Error::msg("ubtree probe: drafter config has no vocab_size"))? as usize;
            write_factor_tables(&st, vocab, &factors, device, embed)?;
        }
        tracing::info!(
            "ubtree probe: drafter {dir} (block {}, taps {:?}), dumping to {dump}",
            drafter.block_size(),
            drafter.target_layer_ids
        );
        Ok(Some(Self {
            taps: drafter.target_layer_ids.clone(),
            drafter,
            hidden_projection,
            dump,
            caught: Mutex::new(Vec::new()),
        }))
    }

    /// The residual stream after layer `i` of a trunk pass.
    pub(crate) fn capture(&self, i: usize, x: &Tensor) -> Result<()> {
        if self.taps.contains(&i) {
            self.caught.lock().expect("ubtree probe poisoned").push(x.to_dtype(DType::BF16)?);
        }
        Ok(())
    }

    /// After a batch-1 trunk pass starting at `base`: its taps extend the drafter's context (a gap restarts it).
    pub(crate) fn after_trunk(&self, base: usize) -> Result<()> {
        let taps = std::mem::take(&mut *self.caught.lock().expect("ubtree probe poisoned"));
        if taps.len() != self.taps.len() || taps[0].dim(0)? != 1 {
            return Ok(());
        }
        if self.drafter.ctx_next_pos(SEQ) != Some(base) {
            self.drafter.release_seqs(&[SEQ]);
            if base != 0 {
                return Ok(());
            }
        }
        let rows = taps[0].dim(1)?;
        self.drafter.append_ctx_batch(
            &taps,
            (0..rows as u32).collect(),
            &[CtxAppend { seq_id: SEQ, rows, start_pos: base }],
        )
    }

    /// Before the decode step of `anchor` at position `pos`: draft a block and append its record.
    pub(crate) fn draft(
        &self,
        anchor: u32,
        pos: usize,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        output: &dyn QuantMethod,
    ) -> Result<()> {
        if self.drafter.ctx_next_pos(SEQ) != Some(pos) {
            return Ok(());
        }
        let block = self.drafter.block_size();
        let mut ids = vec![anchor];
        ids.extend(std::iter::repeat_n(self.drafter.mask_token_id(), block - 1));
        let ids = Tensor::from_vec(ids, (1, block), &Device::Cpu)?;
        let noise = embed(&ids)?.to_dtype(DType::BF16)?;
        let hidden = self.drafter.draft_hidden_batch(&[SEQ], &noise, &[pos])?.to_dtype(DType::F32)?.contiguous()?;
        let logits = output.forward(&hidden)?.to_dtype(DType::F32)?.i(0)?.to_vec2::<f32>()?;
        let projected = hidden.i(0)?.matmul(&self.hidden_projection.t()?)?.to_vec2::<f32>()?;
        let rank = projected.first().map_or(0, Vec::len);
        let n = logits.len();
        let mut out: Vec<u8> = Vec::with_capacity(24 + n * (8 * TOP_K + 4 * rank));
        for v in [RECORD_MAGIC, pos as u32, anchor, n as u32, TOP_K as u32, rank as u32] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for (row, proj) in logits.iter().zip(projected.iter()) {
            let mut idx: Vec<u32> = (0..row.len() as u32).collect();
            idx.select_nth_unstable_by(TOP_K, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
            idx.truncate(TOP_K);
            idx.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
            idx.iter().for_each(|i| out.extend_from_slice(&i.to_le_bytes()));
            idx.iter().for_each(|&i| out.extend_from_slice(&row[i as usize].to_le_bytes()));
            proj.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.dump).map_err(candle_core::Error::wrap)?;
        f.write_all(&out).map_err(candle_core::Error::wrap)
    }
}

/// predecessor and successor factors of every token: `mlp(embedding)`, F32 `(vocab, rank)` each, after a u32 header.
fn write_factor_tables(
    st: &candle_core::safetensors::MmapedSafetensors,
    vocab: usize,
    path: &str,
    device: &Device,
    embed: &dyn Fn(&Tensor) -> Result<Tensor>,
) -> Result<()> {
    let mlp = |role: &str| -> Result<(Tensor, Tensor)> {
        Ok((
            selector_tensor(st, &format!("tied_token_factorizer.{role}_mlp.input_projection.weight"), device)?,
            selector_tensor(st, &format!("tied_token_factorizer.{role}_mlp.output_projection.weight"), device)?,
        ))
    };
    let roles = [mlp("predecessor")?, mlp("successor")?];
    let rank = roles[0].1.dim(0)?;
    let mut tables = [Vec::with_capacity(vocab * rank), Vec::with_capacity(vocab * rank)];
    for start in (0..vocab).step_by(FACTOR_CHUNK) {
        let len = FACTOR_CHUNK.min(vocab - start);
        let ids = Tensor::arange(start as u32, (start + len) as u32, &Device::Cpu)?.unsqueeze(0)?;
        let e = embed(&ids)?.to_dtype(DType::F32)?.squeeze(0)?;
        for ((inp, outp), table) in roles.iter().zip(tables.iter_mut()) {
            let h = candle_nn::ops::silu(&e.matmul(&inp.t()?)?)?;
            table.extend(h.matmul(&outp.t()?)?.flatten_all()?.to_vec1::<f32>()?);
        }
    }
    let mut f = std::fs::File::create(path).map_err(candle_core::Error::wrap)?;
    let mut head = Vec::new();
    for v in [FACTORS_MAGIC, vocab as u32, rank as u32] {
        head.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&head).map_err(candle_core::Error::wrap)?;
    for t in &tables {
        let bytes: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&bytes).map_err(candle_core::Error::wrap)?;
    }
    tracing::info!("ubtree probe: factor tables ({vocab} x {rank}) written to {path}");
    Ok(())
}
