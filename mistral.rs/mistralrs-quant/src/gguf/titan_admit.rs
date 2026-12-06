//! Decode-time admission: a layer's most recently missed expert takes the GPU slot of its least recently used
//! resident. The victim's bytes go to a free host buffer first (the CPU computes it from there afterwards), then the
//! newcomer's bytes go into the slot, both on a copy stream that overlaps the decode. Every residency change happens
//! at a boundary between forwards with the compute stream idle, so the host maps the doorbell thread reads and the
//! device slot maps the kernels read always agree, and every expert has a valid copy for the side that computes it.
//! The three projections of a layer change together (the one-pass paths need equal maps). The host buffer the
//! newcomer leaves becomes the next victim's: host RAM stays as at load.

use candle_core::{
    cuda::{
        cudarc::driver::{sys, CudaEvent, CudaStream},
        WrapErr,
    },
    Result,
};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::Arc;

use super::{Cache, HostStore, TieredExperts, NOT_RESIDENT, STATS, UPLOADS, LANDED};

/// Recent misses remembered per layer.
const WANTED_MAX: usize = 32;

/// A host buffer of one expert: its index in the owned store, or a pinned box.
#[derive(Clone, Copy)]
pub(super) enum Loc {
    Store(u32),
    Boxed(*mut u8),
}

unsafe impl Send for Loc {}

/// One admission of a layer: `e` replaces `v` in `slot`.
pub(super) struct Pending {
    e: u32,
    v: u32,
    slot: u32,
    /// Per projection, the buffer `v`'s bytes are copied to (`None`: it already had a host copy).
    locs: [Option<Loc>; 3],
    /// The copy stream's work so far.
    ev: CudaEvent,
    /// `v` is out and `e`'s bytes are on the way into `slot`.
    uploading: bool,
}

unsafe impl Send for Pending {}

static COPY: crate::titan_cfg::GenCell<Option<Arc<CudaStream>>> = crate::titan_cfg::GenCell::new();

fn copy_stream(t: &TieredExperts) -> Option<&'static Arc<CudaStream>> {
    COPY.get_or_init(|| t.dev.cuda_stream().context().new_stream().ok()).as_ref()
}

/// One device slot-map entry, stream-ordered before the next forward's kernels.
fn set_entry(t: &TieredExperts, c: &Cache, e: u32, slot: u32) -> Result<()> {
    let (base, _g) = crate::utils::slice_ptr(&c.slot_map, 0);
    let at = base + e as u64 * std::mem::size_of::<u32>() as u64;
    unsafe { sys::cuMemsetD32Async(at, slot, 1, t.dev.cuda_stream().cu_stream()) }.result().w()
}

/// Count a decode-sized forward's routing: last-use stamps and the missed experts.
pub(super) fn note(cache: &mut Cache, ids: &[u32]) {
    cache.tick += 1;
    let t = cache.tick;
    for &e in ids {
        cache.last_use[e as usize] = t;
        if cache.map[e as usize] == NOT_RESIDENT {
            cache.wanted.retain(|&w| w != e);
            cache.wanted.push(e);
        }
    }
    let over = cache.wanted.len().saturating_sub(WANTED_MAX);
    cache.wanted.drain(..over);
}

impl TieredExperts {
    /// One boundary: advance each layer's admission (`layers`: gate, up, down). Skipped while the compute stream
    /// still has work (a phase must not change the maps under running kernels).
    pub fn admit_boundary(layers: &[[&TieredExperts; 3]]) -> Result<()> {
        let Some(first) = layers.first() else {
            return Ok(());
        };
        let main = first[0].dev.cuda_stream();
        if unsafe { sys::cuStreamQuery(main.cu_stream()) } != sys::CUresult::CUDA_SUCCESS {
            return Ok(());
        }
        for l in layers {
            Self::admit_layer(l, true)?;
        }
        Ok(())
    }

    /// Finish every admission in flight and start none (before demotion, promotion or a prompt).
    pub fn admit_drain(layers: &[[&TieredExperts; 3]]) -> Result<()> {
        let Some(first) = layers.first() else {
            return Ok(());
        };
        first[0].dev.cuda_stream().synchronize().w()?;
        if let Some(c) = copy_stream(first[0]) {
            c.synchronize().w()?;
        }
        for l in layers {
            while l[0].admit.lock().unwrap().is_some() {
                Self::admit_layer(l, false)?;
                if let Some(c) = copy_stream(l[0]) {
                    c.synchronize().w()?;
                }
            }
        }
        Ok(())
    }

    /// Re-register prefill streaming of the layers whose residency changed (call with the admissions drained).
    pub fn restage_moved(layers: &[[&TieredExperts; 3]]) -> Result<()> {
        for l in layers {
            for p in l {
                if p.moved.swap(false, Relaxed) {
                    p.restage()?;
                }
            }
        }
        Ok(())
    }

    fn admit_layer(l: &[&TieredExperts; 3], start: bool) -> Result<()> {
        let [gate, ..] = *l;
        if !matches!(gate.host, HostStore::Owned(_)) {
            return Ok(());
        }
        let Some(copy) = copy_stream(gate) else {
            return Ok(());
        };
        let mut pending = gate.admit.lock().unwrap();
        loop {
            match pending.as_mut() {
                Some(p) if !p.ev.is_complete() => return Ok(()),
                Some(p) if !p.uploading => {
                    // v's bytes are on the host: v leaves, e's bytes go into the slot
                    for (i, t) in l.iter().enumerate() {
                        if let Some(loc) = p.locs[i] {
                            t.set_loc(p.v as usize, loc);
                        }
                        let mut c = t.cache.lock().unwrap();
                        c.map[p.v as usize] = NOT_RESIDENT;
                        c.owner[p.slot as usize] = NOT_RESIDENT;
                        set_entry(t, &c, p.v, NOT_RESIDENT)?;
                    }
                    for t in l {
                        let c = t.cache.lock().unwrap();
                        let src = t.host_expert(p.e as usize);
                        let dst = c.slots_ptr + p.slot as u64 * t.expert_bytes as u64;
                        unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.as_ptr().cast(), src.len(), copy.cu_stream()) }.result().w()?;
                    }
                    p.ev = copy.record_event(None).w()?;
                    p.uploading = true;
                }
                Some(p) => {
                    // e's bytes are in the slot: e moves in and its host buffer is free
                    for t in l {
                        let loc = t.take_loc(p.e as usize);
                        t.spares.lock().unwrap().extend(loc);
                        let mut c = t.cache.lock().unwrap();
                        c.map[p.e as usize] = p.slot;
                        c.owner[p.slot as usize] = p.e;
                        set_entry(t, &c, p.e, p.slot)?;
                        t.moved.store(true, Relaxed);
                    }
                    STATS[UPLOADS].fetch_add(1, Relaxed);
                    STATS[LANDED].fetch_add(1, Relaxed);
                    *pending = None;
                }
                None if start => {
                    let Some(p) = Self::admit_start(l, copy)? else {
                        return Ok(());
                    };
                    *pending = Some(p);
                }
                None => return Ok(()),
            }
        }
    }

    /// Pick the newest missed expert and the least recently used resident not routed by the last forward, and start
    /// copying the resident's bytes to the host.
    fn admit_start(l: &[&TieredExperts; 3], copy: &CudaStream) -> Result<Option<Pending>> {
        let (e, v, slot) = {
            let mut c = l[0].cache.lock().unwrap();
            let e = loop {
                match c.wanted.pop() {
                    Some(e) if c.map[e as usize] == NOT_RESIDENT => break e,
                    Some(_) => continue,
                    None => return Ok(None),
                }
            };
            let tick = c.tick;
            let Some(v) = (0..c.map.len()).filter(|&x| c.map[x] != NOT_RESIDENT && c.last_use[x] < tick).min_by_key(|&x| c.last_use[x])
            else {
                return Ok(None);
            };
            (e, v as u32, c.map[v])
        };
        let mut locs = [None; 3];
        for (i, t) in l.iter().enumerate() {
            if t.has_host_copy(v as usize) {
                continue;
            }
            let loc = match t.spares.lock().unwrap().pop() {
                Some(loc) => loc,
                None => {
                    let mut b = super::titan_pfs::PinnedBox::new(&t.dev, t.expert_bytes)?;
                    let p = b.as_mut_ptr();
                    t.demoted_store.lock().unwrap().push(b);
                    Loc::Boxed(p)
                }
            };
            let c = t.cache.lock().unwrap();
            let src = c.slots_ptr + slot as u64 * t.expert_bytes as u64;
            unsafe { sys::cuMemcpyDtoHAsync_v2(t.loc_ptr(loc).cast(), src, t.expert_bytes, copy.cu_stream()) }.result().w()?;
            locs[i] = Some(loc);
        }
        let ev = copy.record_event(None).w()?;
        Ok(Some(Pending { e, v, slot, locs, ev, uploading: false }))
    }

    fn has_host_copy(&self, e: usize) -> bool {
        self.has_store_copy(e) || !self.demoted[e].load(Acquire).is_null()
    }

    fn loc_ptr(&self, loc: Loc) -> *mut u8 {
        match (loc, &self.host) {
            (Loc::Store(i), HostStore::Owned(v)) => unsafe { v.as_ptr().add(i as usize * self.expert_bytes) as *mut u8 },
            (Loc::Boxed(p), _) => p,
            (Loc::Store(_), HostStore::Mapped { .. }) => unreachable!("titan admit: a mapped store is never admitted into"),
        }
    }

    /// Point `e`'s host copy at `loc`.
    fn set_loc(&self, e: usize, loc: Loc) {
        match loc {
            Loc::Store(i) => self.host_index[e].store(i, Release),
            Loc::Boxed(p) => self.demoted[e].store(p, Release),
        }
    }

    /// Take `e`'s host copy (it is resident now): its buffer, if any.
    fn take_loc(&self, e: usize) -> Option<Loc> {
        let i = self.host_index[e].swap(NOT_RESIDENT, Release);
        if i != NOT_RESIDENT {
            return Some(Loc::Store(i));
        }
        let p = self.demoted[e].swap(std::ptr::null_mut(), Release);
        (!p.is_null()).then_some(Loc::Boxed(p))
    }
}
