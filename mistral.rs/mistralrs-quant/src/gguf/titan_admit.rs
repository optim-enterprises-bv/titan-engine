//! Decode-time admission: a layer's most recently missed expert takes the GPU slot of its least recently used
//! resident. The victim's bytes go to a free host buffer first (the CPU computes it from there afterwards), then the
//! newcomer's bytes go into the slot, both on a copy stream that overlaps the decode. Every residency change happens
//! at a boundary between forwards with the compute stream idle, so the host maps the doorbell thread reads and the
//! device slot maps the kernels read always agree, and every expert has a valid copy for the side that computes it.
//! The three projections of a layer change together (the one-pass paths need equal maps). The host buffer the
//! newcomer leaves becomes the next victim's: host RAM stays as at load.
//! A boundary's slot-map entries go out as one kernel (`db_put_u32`) on the compute stream, its copies through a
//! worker thread on the copy stream: per-call driver costs (~3 us each) stay off the step's critical path.

use candle_core::{
    cuda::{
        cudarc::driver::{sys, CudaEvent, CudaStream},
        WrapErr,
    },
    Result,
};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::{mpsc, Arc, Mutex, OnceLock};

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
    /// Set by the copy worker once this admission's copies are issued.
    ev: Done,
    /// `v` is out and `e`'s bytes are on the way into `slot`.
    uploading: bool,
}

unsafe impl Send for Pending {}

static COPY: crate::titan_cfg::GenCell<Option<Arc<CudaStream>>> = crate::titan_cfg::GenCell::new();

fn copy_stream(t: &TieredExperts) -> Option<&'static Arc<CudaStream>> {
    COPY.get_or_init(|| t.dev.cuda_stream().context().new_stream().ok()).as_ref()
}

/// The copy stream's event after a batch's copies (or the error issuing them).
type Done = Arc<OnceLock<std::result::Result<CudaEvent, String>>>;

/// A batch's copies for the worker thread.
struct Job {
    stream: Arc<CudaStream>,
    /// (dst, src, bytes), host pointers as unified addresses.
    copies: Vec<(u64, u64, usize)>,
    done: Done,
}

static WORKER: OnceLock<Mutex<mpsc::Sender<Job>>> = OnceLock::new();

/// Issue each job's copies on its stream, then record the event that ends them.
fn worker() -> &'static Mutex<mpsc::Sender<Job>> {
    WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("titan-admit".into())
            .spawn(move || {
                for job in rx {
                    let r = (|| -> std::result::Result<CudaEvent, String> {
                        job.stream.context().bind_to_thread().map_err(|e| e.to_string())?;
                        for &(dst, src, n) in &job.copies {
                            unsafe { sys::cuMemcpyAsync(dst, src, n, job.stream.cu_stream()) }.result().map_err(|e| e.to_string())?;
                        }
                        job.stream.record_event(None).map_err(|e| e.to_string())
                    })();
                    let _ = job.done.set(r);
                }
            })
            .expect("titan admit: copy worker thread");
        Mutex::new(tx)
    })
}

/// Whether an admission's copies are done (an error issuing them fails the forward).
fn copies_done(d: &Done) -> Result<bool> {
    match d.get() {
        None => Ok(false),
        Some(Ok(ev)) => Ok(ev.is_complete()),
        Some(Err(e)) => candle_core::bail!("titan admit: expert copy failed: {e}"),
    }
}

/// Host-pinned slot-map entries for `db_put_u32`: addresses then values.
struct Stage {
    buf: super::titan_pfs::PinnedBox,
    cap: usize,
}

static STAGE: Mutex<Option<Stage>> = Mutex::new(None);

/// One boundary's driver work: slot-map entries (compute stream, before the next forward's kernels, one launch) and
/// expert copies (copy stream, issued by the worker).
struct Batch {
    copies: Vec<(u64, u64, usize)>,
    /// (device entry address, value).
    entries: Vec<(u64, u32)>,
    /// Set when this batch's copies are issued; admissions queued here hold it.
    done: Done,
    waiting: bool,
}

impl Default for Batch {
    fn default() -> Self {
        Self { copies: Vec::new(), entries: Vec::new(), done: Arc::new(OnceLock::new()), waiting: false }
    }
}

impl Batch {
    /// Queue one device slot-map entry.
    fn entry(&mut self, c: &Cache, e: u32, slot: u32) {
        let (base, _g) = crate::utils::slice_ptr(&c.slot_map, 0);
        self.entries.push((base + e as u64 * std::mem::size_of::<u32>() as u64, slot));
    }

    /// The batch's event cell, for an admission whose copies it carries.
    fn wait(&mut self) -> Done {
        self.waiting = true;
        self.done.clone()
    }

    /// Issue the batch. The compute stream must be idle (the staged entries of the last batch are consumed).
    fn flush(self, t: &TieredExperts, copy: &Arc<CudaStream>) -> Result<()> {
        if !self.entries.is_empty() {
            let n = self.entries.len();
            let mut st = STAGE.lock().unwrap();
            if st.as_ref().is_none_or(|s| s.cap < n) {
                let cap = n.next_power_of_two().max(256);
                let buf = super::titan_pfs::PinnedBox::new(&t.dev, cap * (std::mem::size_of::<u64>() + std::mem::size_of::<u32>()))?;
                *st = Some(Stage { buf, cap });
            }
            let s = st.as_mut().unwrap();
            let base = s.buf.as_mut_ptr();
            let (addrs, vals) = (base as *mut u64, unsafe { base.add(s.cap * std::mem::size_of::<u64>()) } as *mut u32);
            for (i, &(a, v)) in self.entries.iter().enumerate() {
                unsafe {
                    *addrs.add(i) = a;
                    *vals.add(i) = v;
                }
            }
            super::doorbell::put_u32(&t.dev, addrs as u64, vals as u64, n)?;
        }
        if self.waiting {
            let job = Job { stream: copy.clone(), copies: self.copies, done: self.done };
            worker().lock().unwrap().send(job).map_err(|_| candle_core::Error::msg("titan admit: copy worker gone"))?;
        }
        Ok(())
    }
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
        let Some(copy) = copy_stream(first[0]) else {
            return Ok(());
        };
        let mut b = Batch::default();
        for l in layers {
            Self::admit_layer(l, true, &mut b)?;
        }
        b.flush(first[0], copy)
    }

    /// Finish every admission in flight and start none (before demotion, promotion or a prompt).
    pub fn admit_drain(layers: &[[&TieredExperts; 3]]) -> Result<()> {
        let Some(first) = layers.first() else {
            return Ok(());
        };
        let main = first[0].dev.cuda_stream();
        main.synchronize().w()?;
        let Some(copy) = copy_stream(first[0]) else {
            return Ok(());
        };
        copy.synchronize().w()?;
        while layers.iter().any(|l| l[0].admit.lock().unwrap().is_some()) {
            // the worker may still be issuing the last batch's copies
            for l in layers {
                let d = l[0].admit.lock().unwrap().as_ref().map(|p| p.ev.clone());
                while let Some(d) = &d {
                    if d.get().is_some() {
                        break;
                    }
                    std::thread::yield_now();
                }
            }
            copy.synchronize().w()?;
            let mut b = Batch::default();
            for l in layers {
                Self::admit_layer(l, false, &mut b)?;
            }
            b.flush(first[0], copy)?;
            main.synchronize().w()?;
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

    /// Advance layer `li`'s admission as far as completed copies allow, queueing its driver work in `b`.
    fn admit_layer(l: &[&TieredExperts; 3], start: bool, b: &mut Batch) -> Result<()> {
        let [gate, ..] = *l;
        if !matches!(gate.host, HostStore::Owned(_)) {
            return Ok(());
        }
        let mut pending = gate.admit.lock().unwrap();
        loop {
            match pending.as_mut() {
                Some(p) if !copies_done(&p.ev)? => return Ok(()),
                Some(p) if !p.uploading => {
                    // v's bytes are on the host: v leaves, e's bytes go into the slot
                    for (i, t) in l.iter().enumerate() {
                        if let Some(loc) = p.locs[i] {
                            t.set_loc(p.v as usize, loc);
                        }
                        let mut c = t.cache.lock().unwrap();
                        c.map[p.v as usize] = NOT_RESIDENT;
                        c.owner[p.slot as usize] = NOT_RESIDENT;
                        b.entry(&c, p.v, NOT_RESIDENT);
                    }
                    for t in l {
                        let c = t.cache.lock().unwrap();
                        let src = t.host_expert(p.e as usize);
                        let dst = c.slots_ptr + p.slot as u64 * t.expert_bytes as u64;
                        b.copies.push((dst, src.as_ptr() as u64, src.len()));
                    }
                    p.ev = b.wait();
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
                        b.entry(&c, p.e, p.slot);
                        t.moved.store(true, Relaxed);
                    }
                    STATS[UPLOADS].fetch_add(1, Relaxed);
                    STATS[LANDED].fetch_add(1, Relaxed);
                    *pending = None;
                }
                None if start => {
                    let Some(p) = Self::admit_start(l, b)? else {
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
    fn admit_start(l: &[&TieredExperts; 3], b: &mut Batch) -> Result<Option<Pending>> {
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
            b.copies.push((t.loc_ptr(loc) as u64, src, t.expert_bytes));
            locs[i] = Some(loc);
        }
        Ok(Some(Pending { e, v, slot, locs, ev: b.wait(), uploading: false }))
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
