//! DFlash drafting for the GGUF qwen35 trunk (`TITAN_DFLASH=<draft dir>`): a block drafter conditioned on the residual
//! stream after its tap layers. Trunk and verification passes record those rows per recurrent slot; a rollback drops
//! the rejected ones and the next draft moves the rest into the drafter's context.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Result, Tensor, D};
use mistralrs_quant::QuantMethod;

use crate::speculative::dflash::{CtxAppend, DFlashDraftModel, DFlashLoadTarget};


/// Drafts are verified while the drafter's running product of their probabilities stays at least this.
const DRAFT_MIN_CHAIN: f32 = 0.3;
/// Vocabulary rows per factor-table chunk at load.
const FACTOR_CHUNK: usize = 4096;

/// Per recurrent slot, tap rows `(first position, taps)` not yet in the drafter's context; each tap is `(1, rows, E)`.
pub(crate) type PendingTaps = Arc<Mutex<HashMap<usize, Vec<(usize, Vec<Tensor>)>>>>;

pub(crate) struct QwenDFlash {
    drafter: DFlashDraftModel,
    taps: Vec<usize>,
    pub(crate) n_draft: usize,
    caught: Mutex<Vec<Tensor>>,
    pub(crate) pending: PendingTaps,
    selector: Option<Selector>,
}

/// A UBTree checkpoint's bigram selector (`TITAN_DFLASH_SELECTOR=1`), walked as a chain: at depth `d` the next draft
/// is the drafter's top-`k` candidate maximizing `alpha_d * logit + lambda_d * <pred(prev) * proj(h_d), succ(cand)>`.
struct Selector {
    /// `(rank, hidden)` F32
    projection: Tensor,
    alpha: Vec<f32>,
    lambda: Vec<f32>,
    /// `(vocab, rank)` row-major, host
    pred: Vec<f32>,
    succ: Vec<f32>,
    rank: usize,
    k: usize,
}

/// `TITAN_DFLASH_SELECTOR_CHECK=1`: compare every GPU top-k with the host's.
fn selector_check() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| var("TITAN_DFLASH_SELECTOR_CHECK").is_some_and(|v| v == "1"))
}

/// Top-`k` (values, ids) of each row of `(n, vocab)` logits on the host.
fn host_top(logits: &Tensor, k: usize) -> Result<(Vec<Vec<f32>>, Vec<Vec<u32>>)> {
    let (mut values, mut ids) = (Vec::new(), Vec::new());
    for row in logits.to_dtype(DType::F32)?.to_vec2::<f32>()? {
        let mut idx: Vec<u32> = (0..row.len() as u32).collect();
        idx.select_nth_unstable_by(k, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        idx.truncate(k);
        values.push(idx.iter().map(|&i| row[i as usize]).collect());
        ids.push(idx);
    }
    Ok((values, ids))
}

impl Selector {
    fn top(&self, logits: &Tensor) -> Result<(Vec<Vec<f32>>, Vec<Vec<u32>>)> {
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda() {
            // each row packed as [values; indices as f32]
            let top = crate::ops::cuda_topk_ranked_packed_batched(&logits.to_dtype(DType::F32)?.contiguous()?, self.k)?;
            let rows = top.packed.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            let values = rows.iter().map(|r| r[..self.k].to_vec()).collect();
            let ids = rows.iter().map(|r| r[self.k..2 * self.k].iter().map(|&i| i as u32).collect()).collect();
            return Ok((values, ids));
        }
        host_top(logits, self.k)
    }

    fn load(dir: &str, device: &Device, embed: &dyn Fn(&Tensor) -> Result<Tensor>) -> Result<Self> {
        let raw = std::fs::read_to_string(std::path::Path::new(dir).join("config.json")).map_err(candle_core::Error::wrap)?;
        let cfg: serde_json::Value = serde_json::from_str(&raw).map_err(candle_core::Error::wrap)?;
        let field = |path: &[&str]| -> Result<usize> {
            path.iter()
                .find_map(|k| {
                    cfg.get(k).or_else(|| cfg.get("ubtree_config").and_then(|u| u.get(k))).and_then(serde_json::Value::as_u64)
                })
                .map(|v| v as usize)
                .ok_or_else(|| candle_core::Error::msg(format!("dflash selector: config has no {path:?}")))
        };
        let vocab = field(&["vocab_size"])?;
        let k = field(&["candidate_k"])?;
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(std::path::Path::new(dir).join("model.safetensors"))? };
        let t = |name: &str| -> Result<Tensor> { st.load(&format!("ubtree_selector.{name}"), device)?.to_dtype(DType::F32) };
        let scales = |name: &str| -> Result<Vec<f32>> { t(&format!("depth_conditioner.{name}"))?.exp()?.to_vec1::<f32>() };
        let mlp = |role: &str| -> Result<(Tensor, Tensor)> {
            let w = |p: &str| t(&format!("tied_token_factorizer.{role}_mlp.{p}_projection.weight"));
            Ok((w("input")?.t()?, w("output")?.t()?))
        };
        let roles = [mlp("predecessor")?, mlp("successor")?];
        let projection = t("hidden_projection.weight")?;
        let rank = projection.dim(0)?;
        let mut tables = [Vec::with_capacity(vocab * rank), Vec::with_capacity(vocab * rank)];
        for start in (0..vocab).step_by(FACTOR_CHUNK) {
            let len = FACTOR_CHUNK.min(vocab - start);
            let ids = Tensor::arange(start as u32, (start + len) as u32, &Device::Cpu)?.unsqueeze(0)?;
            let e = embed(&ids)?.to_dtype(DType::F32)?.squeeze(0)?;
            for ((inp, out), table) in roles.iter().zip(tables.iter_mut()) {
                table.extend(candle_nn::ops::silu(&e.matmul(inp)?)?.matmul(out)?.flatten_all()?.to_vec1::<f32>()?);
            }
        }
        let [pred, succ] = tables;
        tracing::info!("qwen35: DFlash chain selector (top {k}, rank {rank}, {vocab} x {rank} factor tables on host)");
        Ok(Self { projection, alpha: scales("unary_log_scale")?, lambda: scales("correction_log_scale")?, pred, succ, rank, k })
    }

    /// `n` drafts after `anchor` from the drafter's hidden rows `(n, hidden)` F32 and their logits `(n, vocab)`.
    fn chain(&self, anchor: u32, hidden: &Tensor, logits: &Tensor) -> Result<Vec<u32>> {
        let (values, ids) = self.top(logits)?;
        if selector_check() {
            let (_, want) = host_top(logits, self.k)?;
            let same = ids.iter().zip(&want).all(|(a, b)| {
                let (mut a, mut b) = (a.clone(), b.clone());
                a.sort_unstable();
                b.sort_unstable();
                a == b
            });
            if !same {
                tracing::warn!("qwen35 dflash selector: GPU top-k differs from host: {:?} vs {:?}", &ids[0][..8], &want[0][..8]);
            }
        }
        let proj = hidden.matmul(&self.projection.t()?)?.to_vec2::<f32>()?;
        let r = self.rank;
        let mut prev = anchor as usize;
        let mut out = Vec::with_capacity(ids.len());
        for (d, ((vals, cands), proj)) in values.iter().zip(&ids).zip(&proj).enumerate() {
            let pv: Vec<f32> = self.pred[prev * r..(prev + 1) * r].iter().zip(proj).map(|(a, b)| a * b).collect();
            let (alpha, lambda) = (self.alpha[d.min(self.alpha.len() - 1)], self.lambda[d.min(self.lambda.len() - 1)]);
            let score = |j: usize| {
                let c = cands[j] as usize;
                alpha * vals[j] + lambda * self.succ[c * r..(c + 1) * r].iter().zip(&pv).map(|(a, b)| a * b).sum::<f32>()
            };
            let best = (0..cands.len()).map(|j| (j, score(j))).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |(j, _)| j);
            prev = cands[best] as usize;
            out.push(cands[best]);
        }
        Ok(out)
    }
}

fn var(name: &str) -> Option<String> {
    mistralrs_quant::titan_cfg::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// `TITAN_DFLASH_DEBUG=1`: log every context append and draft.
fn debug() -> bool {
    static ON: mistralrs_quant::titan_cfg::GenCell<bool> = mistralrs_quant::titan_cfg::GenCell::new();
    *ON.get_or_init(|| var("TITAN_DFLASH_DEBUG").is_some_and(|v| v == "1"))
}

fn rows_of(taps: &[Tensor]) -> usize {
    taps.first().and_then(|t| t.dim(1).ok()).unwrap_or(0)
}

impl QwenDFlash {
    pub(crate) fn load(
        n_layers: usize,
        hidden: usize,
        device: &Device,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Option<Self>> {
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
        let selector = match var("TITAN_DFLASH_SELECTOR").is_some_and(|v| v == "1") {
            true => Some(Selector::load(&dir, device, embed)?),
            false => None,
        };
        Ok(Some(Self {
            selector,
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
    /// A `committed` pass (prompt chunks, plain decode) has no rows to roll back, so they move into the drafter's
    /// context now: a long prompt's taps (~51 KiB per token) would otherwise wait on the GPU until the first draft.
    pub(crate) fn finish_pass(&self, slot: usize, start: usize, committed: bool) -> Result<()> {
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
        drop(pending);
        if committed {
            self.feed(slot)?;
        }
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
        // the block's last row drafts nothing
        let hidden = hidden.narrow(1, 0, n)?.to_dtype(DType::F32)?.contiguous()?;
        let logits = output.forward(&hidden)?;
        let drafts = match &self.selector {
            Some(sel) => {
                let rows = |t: &Tensor| -> Result<Tensor> { t.squeeze(0)?.narrow(0, 0, n) };
                sel.chain(toks[pos_c], &rows(&hidden)?, &rows(&logits)?)?
            }
            None => {
                let mut d = crate::titan_argmax::argmax_last(&logits)?.flatten_all()?.to_vec1::<u32>()?;
                d.truncate(n);
                // the drafter's own probability of each draft: verify rows only while the chain is likely to hold
                let m = logits.max_keepdim(candle_core::D::Minus1)?;
                let z = logits.broadcast_sub(&m)?.exp()?.sum_keepdim(candle_core::D::Minus1)?;
                let p = z.recip()?.flatten_all()?.to_vec1::<f32>()?;
                let mut chain = 1f32;
                let keep = p
                    .iter()
                    .take(n)
                    .position(|&pi| {
                        chain *= pi;
                        chain < DRAFT_MIN_CHAIN
                    })
                    .unwrap_or(n)
                    .max(1);
                d.truncate(keep);
                d
            }
        };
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
