//! DFlash drafting for the GGUF qwen35 trunk (`TITAN_DFLASH=<draft dir>`): a block drafter conditioned on the residual
//! stream after its tap layers. Trunk and verification passes record those rows per recurrent slot; a rollback drops
//! the rejected ones and the next draft moves the rest into the drafter's context.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Result, Tensor, D};
use mistralrs_quant::QuantMethod;

use crate::speculative::dflash::{CtxAppend, DFlashDraftModel, DFlashLoadTarget};

/// Per recurrent slot, tap rows `(first position, taps)` not yet in the drafter's context; each tap is `(1, rows, E)`.
pub(crate) type PendingTaps = Arc<Mutex<HashMap<usize, Vec<(usize, Vec<Tensor>)>>>>;

pub(crate) struct QwenDFlash {
    drafter: DFlashDraftModel,
    taps: Vec<usize>,
    pub(crate) n_draft: usize,
    caught: Mutex<Vec<Tensor>>,
    pub(crate) pending: PendingTaps,
}

fn var(name: &str) -> Option<String> {
    mistralrs_quant::titan_cfg::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// `TITAN_DFLASH_DEBUG=1`: log every context append and draft.
fn debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| var("TITAN_DFLASH_DEBUG").is_some_and(|v| v == "1"))
}

fn rows_of(taps: &[Tensor]) -> usize {
    taps.first().and_then(|t| t.dim(1).ok()).unwrap_or(0)
}

impl QwenDFlash {
    pub(crate) fn load(n_layers: usize, hidden: usize, device: &Device) -> Result<Option<Self>> {
        let Some(dir) = var("TITAN_DFLASH") else {
            return Ok(None);
        };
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
                host_selector_codebooks: true,
                parkable_weights: false,
            },
            false,
        )?;
        let block = drafter.block_size();
        let n_draft = var("TITAN_DFLASH_N").and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(block - 1).clamp(1, block - 1);
        tracing::info!("qwen35: DFlash drafter {dir} (block {block}, {n_draft} drafts, taps {:?})", drafter.target_layer_ids);
        Ok(Some(Self {
            taps: drafter.target_layer_ids.clone(),
            drafter,
            n_draft,
            caught: Mutex::new(Vec::new()),
            pending: Arc::new(Mutex::new(HashMap::new())),
        }))
    }

    pub(crate) fn is_tap(&self, i: usize) -> bool {
        self.taps.contains(&i)
    }

    /// The residual stream after layer `i` of a pass.
    pub(crate) fn capture(&self, i: usize, x: &Tensor) -> Result<()> {
        if self.taps.contains(&i) {
            self.caught.lock().expect("dflash taps poisoned").push(x.to_dtype(DType::BF16)?);
        }
        Ok(())
    }

    /// Drops what a pass captured without finishing it (a failed forward).
    pub(crate) fn discard(&self) {
        self.caught.lock().expect("dflash taps poisoned").clear();
    }

    /// After a one-sequence pass over positions `start..` in recurrent `slot`: its rows join the slot's pending ones.
    pub(crate) fn finish_pass(&self, slot: usize, start: usize) -> Result<()> {
        let taps = std::mem::take(&mut *self.caught.lock().expect("dflash taps poisoned"));
        if taps.len() != self.taps.len() || taps[0].dim(0)? != 1 {
            return Ok(());
        }
        let mut pending = self.pending.lock().expect("dflash pending poisoned");
        if start == 0 {
            self.drafter.release_seqs(&[slot]);
            pending.remove(&slot);
        }
        let list = pending.entry(slot).or_default();
        if list.last().is_some_and(|(s, t)| s + rows_of(t) != start) {
            list.clear();
        }
        list.push((start, taps));
        Ok(())
    }

    /// Feed `slot`'s pending rows to the drafter; a gap restarts its context at the rows after it.
    fn feed(&self, slot: usize) -> Result<()> {
        let Some(list) = self.pending.lock().expect("dflash pending poisoned").remove(&slot) else {
            return Ok(());
        };
        for (start, taps) in list {
            let rows = rows_of(&taps);
            let (start, taps) = match self.drafter.ctx_next_pos(slot) {
                Some(next) if next >= start + rows => continue,
                Some(next) if next > start => {
                    let skip = next - start;
                    (next, taps.iter().map(|t| t.narrow(1, skip, rows - skip)).collect::<Result<Vec<_>>>()?)
                }
                Some(next) if next == start => (start, taps),
                Some(_) => {
                    self.drafter.release_seqs(&[slot]);
                    (start, taps)
                }
                None => (start, taps),
            };
            let r = rows_of(&taps);
            if debug() {
                tracing::info!("qwen35 dflash debug: slot {slot} append {start}..{} (ctx was {:?})", start + r, self.drafter.ctx_next_pos(slot));
            }
            self.drafter.append_ctx_batch(&taps, (0..r as u32).collect(), &[CtxAppend { seq_id: slot, rows: r, start_pos: start }])?;
        }
        Ok(())
    }

    /// Up to `n` greedy drafts after the anchor `toks[pos_c]`.
    pub(crate) fn propose(
        &self,
        slot: usize,
        toks: &[u32],
        pos_c: usize,
        n: usize,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        output: &dyn QuantMethod,
    ) -> Result<Vec<u32>> {
        let n = n.min(self.n_draft);
        if n == 0 || toks.len() != pos_c + 1 {
            return Ok(Vec::new());
        }
        self.feed(slot)?;
        if self.drafter.ctx_next_pos(slot) != Some(pos_c) {
            return Ok(Vec::new());
        }
        let mut ids = vec![toks[pos_c]];
        ids.extend(std::iter::repeat_n(self.drafter.mask_token_id(), n));
        let ids = Tensor::from_vec(ids, (1, n + 1), &Device::Cpu)?;
        let noise = embed(&ids)?.to_dtype(DType::BF16)?;
        let hidden = self.drafter.draft_hidden_batch(&[slot], &noise, &[pos_c])?;
        let logits = output.forward(&hidden.to_dtype(DType::F32)?.contiguous()?)?;
        let mut drafts = logits.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?;
        drafts.truncate(n);
        if debug() {
            tracing::info!("qwen35 dflash debug: draft at {pos_c} anchor {} drafts {drafts:?}", toks[pos_c]);
        }
        Ok(drafts)
    }
}

/// Drop `slot`'s pending rows at positions `keep_len..` (a rollback's rejected rows).
pub(crate) fn truncate_pending(pending: &PendingTaps, slot: usize, keep_len: usize) -> Result<()> {
    let mut pending = pending.lock().expect("dflash pending poisoned");
    let Some(list) = pending.get_mut(&slot) else {
        return Ok(());
    };
    list.retain(|(start, _)| *start < keep_len);
    if let Some((start, taps)) = list.last_mut() {
        let keep = keep_len - *start;
        if rows_of(taps) > keep {
            *taps = taps.iter().map(|t| t.narrow(1, 0, keep)).collect::<Result<Vec<_>>>()?;
        }
    }
    Ok(())
}
