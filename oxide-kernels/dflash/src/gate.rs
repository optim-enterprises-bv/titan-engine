//! Differential gate: mistral.rs v0.9.4's real DFlash C launchers (ref/libref_dflash.a, nvcc, linked statically
//! under ref_<name>) vs the pure-Rust launchers of `launch.rs`, called on identical inputs in the same context and
//! stream. Every byte of every output buffer is compared; buffers both start as identical random bytes. The ranked
//! top-k's chunk buffers are scratch (the reference's radix program never writes them) and are not compared.
use crate::launch;
use crate::launch::MAX_TAPS;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use kdiff::Rng;
use std::ffi::c_void;
use std::sync::Arc;

type P = *const c_void;
type M = *mut c_void;

mod c {
    use super::{M, P};
    unsafe extern "C" {
        pub fn ref_dflash_pack_taps_f16(inputs: *const P, widths: *const i32, taps: i32, row_indices: P, output: M, rows: i32, width: i32, row_start: i32, stream: i64) -> i32;
        pub fn ref_dflash_pack_taps_bf16(inputs: *const P, widths: *const i32, taps: i32, row_indices: P, output: M, rows: i32, width: i32, row_start: i32, stream: i64) -> i32;
        pub fn ref_dflash_pack_taps_f32(inputs: *const P, widths: *const i32, taps: i32, row_indices: P, output: M, rows: i32, width: i32, row_start: i32, stream: i64) -> i32;
        pub fn ref_dflash_context_keys_f16(input: P, w: P, cos: P, sin: P, positions: P, output: M, layers: i32, heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32, stream: i64) -> i32;
        pub fn ref_dflash_context_keys_bf16(input: P, w: P, cos: P, sin: P, positions: P, output: M, layers: i32, heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32, stream: i64) -> i32;
        pub fn ref_dflash_context_keys_f32(input: P, w: P, cos: P, sin: P, positions: P, output: M, layers: i32, heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32, stream: i64) -> i32;
        pub fn ref_dynamic_conv_bf16(h: P, d: P, b: P, o: M, batch: i32, seq: i32, hidden: i32, group: i32, ks: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64, stream: i64) -> i32;
        pub fn ref_dynamic_conv_f16(h: P, d: P, b: P, o: M, batch: i32, seq: i32, hidden: i32, group: i32, ks: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64, stream: i64) -> i32;
        pub fn ref_dynamic_conv_f32(h: P, d: P, b: P, o: M, batch: i32, seq: i32, hidden: i32, group: i32, ks: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64, stream: i64) -> i32;
        pub fn ref_dflash_greedy_select(packed: *const f32, hidden: P, pred: P, succ: P, anchors: *const u32, selected: *mut u32, batch: i32, positions: i32, rank: i32, vocab: i32, k: i32, packed_width: i32, hd: i32, pd: i32, sd: i32, stream: i64);
        pub fn ref_topk_large_ranked_state_words_per_row() -> usize;
        pub fn ref_topk_large_ranked_f32_packed_batched(input: *const f32, bv: *mut f32, bi: *mut u32, packed: *mut f32, ws: M, nrows: i32, ncols: i32, k: i32, chunk: i32, nblocks: i32, stream: i64) -> i32;
        pub fn ref_topk_large_ranked_bf16_packed_batched(input: P, bv: *mut f32, bi: *mut u32, packed: *mut f32, ws: M, nrows: i32, ncols: i32, k: i32, chunk: i32, nblocks: i32, stream: i64) -> i32;
        pub fn ref_topk_large_ranked_f16_packed_batched(input: P, bv: *mut f32, bi: *mut u32, packed: *mut f32, ws: M, nrows: i32, ncols: i32, k: i32, chunk: i32, nblocks: i32, stream: i64) -> i32;
    }
}

/// A launcher argument buffer: read-only input (one copy shared by both launchers), writable
/// (one copy per launcher with identical initial bytes; compared afterwards) or a null pointer.
pub enum Arg {
    In(Vec<u8>),
    Out(&'static str, Vec<u8>),
    /// Written by the launchers as scratch: one copy each, not compared.
    Scratch(Vec<u8>),
    Null,
}

pub struct Gate {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    pub rng: Rng,
    calls: usize,
    bytes: usize,
    written: usize,
    elems: usize,
    failures: Vec<String>,
    /// Current family, for the per-family summary.
    family: &'static str,
    fam_stats: Vec<(&'static str, usize, usize, usize)>,
}

// ------------------------------------------------------------------------------------------------
// value generators

pub fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Gate {
    pub fn uni(&mut self) -> f64 {
        (self.rng.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// f32 uniform in [lo, hi), with an adversarial value every `special` draws (0: never).
    pub fn f32v(&mut self, lo: f32, hi: f32, special: u64) -> f32 {
        if special > 0 && self.rng.next() % special == 0 {
            const S: [u32; 12] = [0x0000_0000, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffc0_1234, 0x0000_0001, 0x8000_0123, 0x007f_ffff, 0x7f7f_ffff, 0xff7f_ffff, 0x0080_0000];
            let k = self.rng.next() % 13;
            return f32::from_bits(if k == 12 { self.rng.next() as u32 } else { S[k as usize] });
        }
        (lo as f64 + (hi - lo) as f64 * self.uni()) as f32
    }
    pub fn f32vec(&mut self, n: usize, lo: f32, hi: f32, special: u64) -> Vec<f32> {
        (0..n).map(|_| self.f32v(lo, hi, special)).collect()
    }
    /// A half value (dtype 0: f16, else bf16) uniform in [lo, hi) rounded to nearest, with
    /// adversarial patterns every `special` draws.
    pub fn h16(&mut self, dtype: i32, lo: f32, hi: f32, special: u64) -> u16 {
        if special > 0 && self.rng.next() % special == 0 {
            const SH: [u16; 11] = [0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x0001, 0x83ff, 0x7bff, 0xfbff, 0x0400];
            const SB: [u16; 11] = [0x0000, 0x8000, 0x7f80, 0xff80, 0x7fc0, 0xffc1, 0x0001, 0x807f, 0x7f7f, 0xff7f, 0x0080];
            let k = self.rng.next() % 12;
            return if k == 11 { self.rng.next() as u16 } else if dtype == 0 { SH[k as usize] } else { SB[k as usize] };
        }
        let v = (lo as f64 + (hi - lo) as f64 * self.uni()) as f32;
        if dtype == 0 { f32_to_f16(v) } else { f32_to_bf16(v) }
    }
    pub fn h16vec(&mut self, n: usize, dtype: i32, lo: f32, hi: f32, special: u64) -> Vec<u16> {
        (0..n).map(|_| self.h16(dtype, lo, hi, special)).collect()
    }
    pub fn rng_h16vec(&mut self, n: usize, dtype: i32, lo: f32, hi: f32) -> Vec<u16> {
        self.h16vec(n, dtype, lo, hi, 0)
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        self.rng.bytes(n)
    }
    pub fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.rng.next() % v.len() as u64) as usize]
    }

    fn buf(&self, bytes: &[u8]) -> DeviceBuffer<u8> {
        DeviceBuffer::from_host(&self.stream, if bytes.is_empty() { &[0u8][..] } else { bytes }).unwrap()
    }
    fn sync(&self, what: &str) {
        self.ctx.synchronize().unwrap_or_else(|e| panic!("synchronize after {what}: {e:?}"));
    }
    pub fn stream_handle(&self, use_null: bool) -> i64 {
        if use_null { 0 } else { self.stream.cu_stream() as usize as i64 }
    }

    pub fn family(&mut self, name: &'static str) {
        self.close_family();
        self.family = name;
    }
    fn close_family(&mut self) {
        if !self.family.is_empty() {
            let prev: (usize, usize, usize) = self.fam_stats.iter().fold((0, 0, 0), |a, s| (a.0 + s.1, a.1 + s.2, a.2 + s.3));
            let (c, b, f) = (self.calls - prev.0, self.bytes - prev.1, self.failures.len() - prev.2);
            self.fam_stats.push((self.family, c, b, f));
            self.family = "";
        }
    }

    /// Run one launcher call pair. `call(rust, ptrs, stream)` invokes the C (`rust == false`) or
    /// Rust launcher with the device pointers of `args` (null for `Arg::Null`). `expect_write`:
    /// the reference must change at least one writable byte (guards against vacuous cases).
    pub fn case(&mut self, label: String, args: Vec<Arg>, use_null: bool, expect_write: bool, call: impl Fn(bool, &[u64], i64)) {
        let st = self.stream_handle(use_null);
        let mut ins: Vec<Option<DeviceBuffer<u8>>> = Vec::new();
        let mut outs: Vec<(usize, &'static str, Vec<u8>, DeviceBuffer<u8>, DeviceBuffer<u8>)> = Vec::new();
        let mut scratch: Vec<(usize, DeviceBuffer<u8>, DeviceBuffer<u8>)> = Vec::new();
        for (i, a) in args.iter().enumerate() {
            match a {
                Arg::Scratch(v) => {
                    ins.push(None);
                    scratch.push((i, self.buf(v), self.buf(v)));
                }
                Arg::In(v) => ins.push(Some(self.buf(v))),
                Arg::Out(name, v) => {
                    ins.push(None);
                    outs.push((i, name, v.clone(), self.buf(v), self.buf(v)));
                }
                Arg::Null => ins.push(None),
            }
        }
        let ptrs = |which: usize| -> Vec<u64> {
            (0..args.len())
                .map(|i| {
                    if let Some(b) = &ins[i] {
                        b.cu_deviceptr()
                    } else if let Some(o) = outs.iter().find(|o| o.0 == i) {
                        if which == 0 { o.3.cu_deviceptr() } else { o.4.cu_deviceptr() }
                    } else if let Some(o) = scratch.iter().find(|o| o.0 == i) {
                        if which == 0 { o.1.cu_deviceptr() } else { o.2.cu_deviceptr() }
                    } else {
                        0
                    }
                })
                .collect()
        };
        self.sync("upload");
        call(false, &ptrs(0), st);
        self.sync(&format!("C {label}"));
        call(true, &ptrs(1), st);
        self.sync(&format!("Rust {label}"));
        self.calls += 1;
        let mut any_written = false;
        let mut bad_bufs = Vec::new();
        for (_, name, init, r, o) in &outs {
            let x = r.to_host_vec(&self.stream).unwrap();
            let y = o.to_host_vec(&self.stream).unwrap();
            self.bytes += x.len().min(init.len().max(1));
            let n = init.len();
            let w = (0..n).filter(|&i| x[i] != init[i]).count();
            self.written += w;
            self.elems += n;
            any_written |= w > 0;
            let bad: Vec<usize> = (0..n).filter(|&i| x[i] != y[i]).collect();
            if !bad.is_empty() {
                let i = bad[0];
                let j = i & !3;
                let word = |v: &Vec<u8>| if j + 4 <= n { format!("{:08x}", u32::from_le_bytes([v[j], v[j + 1], v[j + 2], v[j + 3]])) } else { String::new() };
                bad_bufs.push(format!(
                    "[{name}] {} of {n} bytes differ (first at byte {i}: ref {:#04x} oxide {:#04x}; word ref {} oxide {})",
                    bad.len(), x[i], y[i], word(&x), word(&y)
                ));
            }
        }
        if !bad_bufs.is_empty() {
            // Is the reference itself deterministic on this input?
            let fresh: Vec<DeviceBuffer<u8>> = outs.iter().map(|o| self.buf(&o.2)).collect();
            let p2: Vec<u64> = (0..args.len())
                .map(|i| {
                    if let Some(b) = &ins[i] {
                        b.cu_deviceptr()
                    } else if let Some(k) = outs.iter().position(|o| o.0 == i) {
                        fresh[k].cu_deviceptr()
                    } else if let Some(o) = scratch.iter().find(|o| o.0 == i) {
                        o.1.cu_deviceptr()
                    } else {
                        0
                    }
                })
                .collect();
            self.sync("upload");
            call(false, &p2, st);
            self.sync("C rerun");
            let mut stable = true;
            for (k, o) in outs.iter().enumerate() {
                if fresh[k].to_host_vec(&self.stream).unwrap() != o.3.to_host_vec(&self.stream).unwrap() {
                    stable = false;
                }
            }
            self.failures.push(format!("{label}: {}{}", bad_bufs.join("; "), if stable { "" } else { " (REFERENCE NON-DETERMINISTIC)" }));
        }
        if expect_write && !any_written {
            self.failures.push(format!("{label}: reference wrote nothing (vacuous case)"));
        }
    }

    /// Scalar-result comparison (e.g. a launcher's return code).
    pub fn check_eq<T: PartialEq + std::fmt::Debug>(&mut self, label: &str, what: &str, r: T, o: T) {
        if r != o {
            self.failures.push(format!("{label} [{what}]: ref {r:?} oxide {o:?}"));
        }
    }
}

pub fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
pub fn f32_to_f16(v: f32) -> u16 {
    // round-to-nearest-even via f64 arithmetic on the value (inputs are finite and moderate)
    let x = v as f64;
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    let e = a.log2().floor() as i32;
    if e < -14 {
        let m = (a / 2f64.powi(-24)).round_ties_even() as u16;
        return sign | m;
    }
    let m = (a / 2f64.powi(e) - 1.0) * 1024.0;
    let mut mi = m.round_ties_even() as u32;
    let mut ee = e + 15;
    if mi == 1024 {
        mi = 0;
        ee += 1;
    }
    sign | ((ee as u16) << 10) | mi as u16
}

// ================================================================================================
// families

/// `n` element bytes of dtype 0 (f16), 1 (bf16) or 2 (f32), uniform in [lo, hi) with specials every `special` draws.
fn elems(g: &mut Gate, dtype: i32, n: usize, lo: f32, hi: f32, special: u64) -> Vec<u8> {
    if dtype == 2 { f32s(&g.f32vec(n, lo, hi, special)) } else { u16s(&g.h16vec(n, dtype, lo, hi, special)) }
}
fn esize(dtype: i32) -> usize {
    if dtype == 2 { 4 } else { 2 }
}
const DT: [&str; 3] = ["f16", "bf16", "f32"];

fn pack_taps(g: &mut Gate) {
    g.family("dflash_pack_taps");
    for case in 0..48 {
        let dtype = (case % 3) as i32;
        let taps = [1usize, 2, 4, 4, 3, 7, MAX_TAPS][case % 7];
        let widths: Vec<i32> = (0..taps).map(|_| g.pick(&[1, 7, 64, 2304, 33, 128, 512])).collect();
        let total: i32 = widths.iter().sum();
        let src_rows = g.pick(&[1usize, 5, 40, 300]);
        let out_rows = (1 + g.rng.next() % src_rows as u64) as i32;
        let indexed = g.rng.next() % 2 == 0;
        let row_start = if indexed { 0 } else { (g.rng.next() % (src_rows as u64 - out_rows as u64 + 1)) as i32 };
        let rows: Vec<u32> = (0..out_rows).map(|_| (g.rng.next() % src_rows as u64) as u32).collect();
        let es = esize(dtype);
        let mut args = Vec::new();
        for &w in &widths {
            args.push(Arg::In(g.bytes(src_rows * w as usize * es)));
        }
        args.push(Arg::In(u32s(&rows)));
        args.push(Arg::Out("output", g.bytes(out_rows as usize * total as usize * es)));
        let use_null = case % 5 == 0;
        let label = format!("dflash_pack_taps_{} taps={taps} widths={widths:?} rows={out_rows} indexed={indexed} start={row_start}", DT[dtype as usize]);
        let rc = std::cell::Cell::new((0, 0));
        let w2 = widths.clone();
        g.case(label.clone(), args, use_null, true, |rust, p, st| unsafe {
            let inputs: Vec<P> = p[..taps].iter().map(|&x| x as P).collect();
            let ri = if indexed { p[taps] as P } else { std::ptr::null() };
            let out = p[taps + 1] as M;
            let f = match (dtype, rust) {
                (0, false) => c::ref_dflash_pack_taps_f16,
                (1, false) => c::ref_dflash_pack_taps_bf16,
                (2, false) => c::ref_dflash_pack_taps_f32,
                (0, true) => launch::dflash_pack_taps_f16,
                (1, true) => launch::dflash_pack_taps_bf16,
                _ => launch::dflash_pack_taps_f32,
            };
            let r = f(inputs.as_ptr(), w2.as_ptr(), taps as i32, ri, out, out_rows, total, row_start, st);
            let mut v = rc.get();
            if rust { v.1 = r } else { v.0 = r }
            rc.set(v);
        });
        let (a, b) = rc.get();
        g.check_eq(&label, "return", a, b);
    }
    // rejected arguments: both return cudaErrorInvalidValue and write nothing
    for &(taps, total, rows, start) in &[(0, 8, 1, 0), (65, 8, 1, 0), (1, 9, 1, 0), (1, 8, 0, 0), (1, 8, 1, -1)] {
        let widths = vec![8i32; (taps as usize).max(1)];
        let label = format!("dflash_pack_taps_f32 invalid taps={taps} width={total} rows={rows} start={start}");
        let rc = std::cell::Cell::new((0, 0));
        let args = vec![Arg::In(g.bytes(64 * 4)), Arg::Out("output", g.bytes(64 * 4))];
        g.case(label.clone(), args, false, false, |rust, p, st| unsafe {
            let inputs = vec![p[0] as P; widths.len()];
            let r = if rust {
                launch::dflash_pack_taps_f32(inputs.as_ptr(), widths.as_ptr(), taps, std::ptr::null(), p[1] as M, rows, total, start, st)
            } else {
                c::ref_dflash_pack_taps_f32(inputs.as_ptr(), widths.as_ptr(), taps, std::ptr::null(), p[1] as M, rows, total, start, st)
            };
            let mut v = rc.get();
            if rust { v.1 = r } else { v.0 = r }
            rc.set(v);
        });
        let (a, b) = rc.get();
        g.check_eq(&label, "return", a, b);
    }
}

fn context_keys(g: &mut Gate) {
    g.family("dflash_context_keys");
    for case in 0..60 {
        let dtype = (case % 3) as i32;
        let layers = g.pick(&[1, 2, 5]);
        let heads = g.pick(&[1, 3, 8]);
        let rows = g.pick(&[1, 7, 33]);
        let head_dim = g.pick(&[128, 128, 64, 96, 33, 256, 1100, 2]);
        let rot_dim = match g.rng.next() % 3 {
            0 => head_dim / 2,
            1 => (head_dim / 2).max(1) / 2 + 1,
            _ => 1,
        }
        .min(head_dim / 2)
        .max(1);
        if rot_dim * 2 > head_dim {
            continue;
        }
        let max_pos = g.pick(&[1usize, 64, 5000]);
        let n = (layers * heads * rows) as usize * head_dim as usize;
        let special = if case % 4 == 0 { 50 } else { 0 };
        let input = elems(g, dtype, n, -4.0, 4.0, special);
        let w = elems(g, dtype, layers as usize * head_dim as usize, 0.5, 1.5, special);
        let cos = elems(g, dtype, max_pos * rot_dim as usize, -1.0, 1.0, 0);
        let sin = elems(g, dtype, max_pos * rot_dim as usize, -1.0, 1.0, 0);
        let positions: Vec<u32> = (0..rows).map(|_| (g.rng.next() % max_pos as u64) as u32).collect();
        let eps = g.pick(&[1e-6f32, 1e-5, 0.0, 1e-30]);
        let out = g.bytes(n * esize(dtype));
        let label = format!("dflash_context_keys_{} layers={layers} heads={heads} rows={rows} head_dim={head_dim} rot_dim={rot_dim} eps={eps}", DT[dtype as usize]);
        let rc = std::cell::Cell::new((0, 0));
        let args = vec![Arg::In(input), Arg::In(w), Arg::In(cos), Arg::In(sin), Arg::In(u32s(&positions)), Arg::Out("output", out)];
        g.case(label.clone(), args, case % 7 == 0, true, |rust, p, st| unsafe {
            let f = match (dtype, rust) {
                (0, false) => c::ref_dflash_context_keys_f16,
                (1, false) => c::ref_dflash_context_keys_bf16,
                (2, false) => c::ref_dflash_context_keys_f32,
                (0, true) => launch::dflash_context_keys_f16,
                (1, true) => launch::dflash_context_keys_bf16,
                _ => launch::dflash_context_keys_f32,
            };
            let r = f(p[0] as P, p[1] as P, p[2] as P, p[3] as P, p[4] as P, p[5] as M, layers, heads, rows, head_dim, rot_dim, eps, st);
            let mut v = rc.get();
            if rust { v.1 = r } else { v.0 = r }
            rc.set(v);
        });
        let (a, b) = rc.get();
        g.check_eq(&label, "return", a, b);
    }
}

fn dynamic_conv(g: &mut Gate) {
    g.family("dynamic_conv");
    for case in 0..72 {
        let dtype = (case % 3) as i32;
        let ks = [2, 2, 1, 3, 4, 8, 9][case % 7];
        let batch = g.pick(&[1, 2, 3]);
        let seq = g.pick(&[1, 2, 8, 17]);
        let group = g.pick(&[1, 16, 64]);
        let hidden = group * g.pick(&[1, 4, 36]);
        let (b, s, h) = (batch as i64, seq as i64, hidden as i64);
        let groups = h / group as i64;
        let k = ks.max(1) as i64;
        // hidden [b, s, h] contiguous or [b, h, s] read through permuted strides; dynamic [b, s, k, g] or [b, s, g, k]
        let (hsb, hss, hsh) = if case % 2 == 0 { (s * h, h, 1) } else { (s * h, 1, s) };
        let (dsb, dss, dsk, dsg) = if case % 4 < 2 { (s * k * groups, k * groups, groups, 1) } else { (s * k * groups, k * groups, 1, k) };
        let (bsk, bsh) = if case % 3 == 0 { (h, 1) } else { (1, k) };
        let special = if case % 5 == 0 { 40 } else { 0 };
        let hid = elems(g, dtype, (b * s * h) as usize, -2.0, 2.0, special);
        let dynv = elems(g, dtype, (b * s * k * groups) as usize, -1.0, 1.0, special);
        let base = elems(g, dtype, (k * h) as usize, -1.0, 1.0, special);
        let out = g.bytes((b * s * h) as usize * esize(dtype));
        let label = format!("dynamic_conv_{} ks={ks} b={batch} s={seq} h={hidden} g={group} strides=({hsb},{hss},{hsh}) ({dsb},{dss},{dsk},{dsg}) ({bsk},{bsh})", DT[dtype as usize]);
        let rc = std::cell::Cell::new((0, 0));
        g.case(label.clone(), vec![Arg::In(hid), Arg::In(dynv), Arg::In(base), Arg::Out("output", out)], case % 6 == 0, ks <= 8, |rust, p, st| unsafe {
            let f = match (dtype, rust) {
                (0, false) => c::ref_dynamic_conv_f16,
                (1, false) => c::ref_dynamic_conv_bf16,
                (2, false) => c::ref_dynamic_conv_f32,
                (0, true) => launch::dynamic_conv_f16,
                (1, true) => launch::dynamic_conv_bf16,
                _ => launch::dynamic_conv_f32,
            };
            let r = f(p[0] as P, p[1] as P, p[2] as P, p[3] as M, batch, seq, hidden, group, ks, hsb, hss, hsh, dsb, dss, dsk, dsg, bsk, bsh, st);
            let mut v = rc.get();
            if rust { v.1 = r } else { v.0 = r }
            rc.set(v);
        });
        let (a, b2) = rc.get();
        g.check_eq(&label, "return", a, b2);
    }
}

fn greedy_select(g: &mut Gate) {
    g.family("dflash_greedy_select");
    for case in 0..48 {
        let batch = g.pick(&[1, 2, 4]);
        let positions = g.pick(&[1, 7, 15]);
        let rank = g.pick(&[256, 64, 33, 1]);
        let vocab = g.pick(&[300, 1000]);
        let k = g.pick(&[1, 4, 16, 100, 128]);
        let rows = (batch * positions) as usize;
        let mut packed = Vec::with_capacity(rows * 2 * k as usize);
        for _ in 0..rows {
            let mut vals: Vec<f32> = g.f32vec(k as usize, -5.0, 5.0, if case % 3 == 0 { 20 } else { 0 });
            if case % 4 == 1 {
                for v in vals.iter_mut() {
                    *v = (*v * 2.0).round() / 2.0;
                }
            }
            let ids: Vec<f32> = (0..k).map(|_| if g.rng.next() % 30 == 0 { (vocab + 5) as f32 } else { (g.rng.next() % vocab as u64) as f32 }).collect();
            packed.extend(vals);
            packed.extend(ids);
        }
        let (hd, pd, sd) = (g.pick(&[0, 1]), g.pick(&[0, 1]), g.pick(&[0, 1]));
        let tensor = |g: &mut Gate, dt: i32, n: usize| if dt == 1 { u16s(&g.h16vec(n, 1, -1.0, 1.0, 0)) } else { f32s(&g.f32vec(n, -1.0, 1.0, 0)) };
        let hidden = tensor(g, hd, rows * rank as usize);
        let pred = tensor(g, pd, vocab as usize * rank as usize);
        let succ = tensor(g, sd, vocab as usize * rank as usize);
        let anchors: Vec<u32> = (0..batch).map(|_| if g.rng.next() % 8 == 0 { vocab as u32 + 1 } else { (g.rng.next() % vocab as u64) as u32 }).collect();
        let out = g.bytes(rows * 4);
        let label = format!("dflash_greedy_select batch={batch} positions={positions} rank={rank} vocab={vocab} k={k} dtypes=({hd},{pd},{sd})");
        let args = vec![Arg::In(f32s(&packed)), Arg::In(hidden), Arg::In(pred), Arg::In(succ), Arg::In(u32s(&anchors)), Arg::Out("selected", out)];
        g.case(label, args, case % 5 == 0, true, |rust, p, st| unsafe {
            let f = if rust { launch::dflash_greedy_select } else { c::ref_dflash_greedy_select };
            f(p[0] as *const f32, p[1] as P, p[2] as P, p[3] as P, p[4] as *const u32, p[5] as *mut u32, batch, positions, rank, vocab, k, 2 * k, hd, pd, sd, st);
        });
    }
}

fn ranked_topk(g: &mut Gate) {
    g.family("topk_large_ranked");
    let (a, b) = unsafe { (c::ref_topk_large_ranked_state_words_per_row(), launch::topk_large_ranked_state_words_per_row()) };
    g.check_eq("topk_large_ranked_state_words_per_row", "return", a, b);
    for case in 0..96 {
        let dtype = (case % 3) as i32;
        let nrows = g.pick(&[1, 2, 7, 8]);
        let ncols = g.pick(&[201024, 200058, 5000, 2048 * 3, 100, 17]);
        let k = g.pick(&[1, 4, 7, 8, 12, 16, 17, 24, 32, 33, 64, 128]).min(ncols);
        let chunk = if case % 9 == 4 { 1024 } else { 2048 };
        let nblocks = (ncols + chunk - 1) / chunk;
        if nblocks * k > 47 * 1024 {
            continue;
        }
        let n = (nrows * ncols) as usize;
        // value patterns: random, coarse (many ties), signed zeros and infinities, NaN-heavy
        let data = match case % 4 {
            0 => elems(g, dtype, n, -20.0, 20.0, 0),
            1 => {
                let v: Vec<f32> = (0..n).map(|_| (g.rng.next() % 9) as f32 - 4.0).collect();
                if dtype == 2 { f32s(&v) } else { u16s(&v.iter().map(|&x| if dtype == 0 { f32_to_f16(x) } else { f32_to_bf16(x) }).collect::<Vec<_>>()) }
            }
            2 => elems(g, dtype, n, -1.0, 1.0, 3),
            _ => {
                let v: Vec<f32> = (0..n)
                    .map(|_| match g.rng.next() % 6 {
                        0 => f32::NAN,
                        1 => f32::NEG_INFINITY,
                        2 => -0.0,
                        3 => 0.0,
                        4 => f32::INFINITY,
                        _ => 1.0,
                    })
                    .collect();
                if dtype == 2 { f32s(&v) } else { u16s(&v.iter().map(|&x| if x.is_nan() { if dtype == 0 { 0x7e00 } else { 0x7fc0 } } else if dtype == 0 { f32_to_f16(x) } else { f32_to_bf16(x) }).collect::<Vec<_>>()) }
            }
        };
        let cand = (nrows * nblocks * k) as usize;
        let label = format!("topk_large_ranked_{} nrows={nrows} ncols={ncols} k={k} chunk={chunk} nblocks={nblocks} pattern={}", DT[dtype as usize], case % 4);
        let rc = std::cell::Cell::new((0, 0));
        let args = vec![
            Arg::In(data),
            Arg::Scratch(g.bytes(cand * 4)),
            Arg::Scratch(g.bytes(cand * 4)),
            Arg::Out("packed", g.bytes((nrows * 2 * k) as usize * 4)),
            // the radix program's per-CTA counts outlive the call but are rewritten before every use: scratch
            Arg::Scratch(vec![0u8; nrows as usize * a * 4]),
        ];
        g.case(label.clone(), args, case % 5 == 0, true, |rust, p, st| unsafe {
            let (bv, bi, po, ws) = (p[1] as *mut f32, p[2] as *mut u32, p[3] as *mut f32, p[4] as M);
            let r = match (dtype, rust) {
                (0, false) => c::ref_topk_large_ranked_f16_packed_batched(p[0] as P, bv, bi, po, ws, nrows, ncols, k, chunk, nblocks, st),
                (1, false) => c::ref_topk_large_ranked_bf16_packed_batched(p[0] as P, bv, bi, po, ws, nrows, ncols, k, chunk, nblocks, st),
                (2, false) => c::ref_topk_large_ranked_f32_packed_batched(p[0] as *const f32, bv, bi, po, ws, nrows, ncols, k, chunk, nblocks, st),
                (0, true) => launch::topk_large_ranked_f16_packed_batched(p[0] as P, bv, bi, po, ws, nrows, ncols, k, chunk, nblocks, st),
                (1, true) => launch::topk_large_ranked_bf16_packed_batched(p[0] as P, bv, bi, po, ws, nrows, ncols, k, chunk, nblocks, st),
                _ => launch::topk_large_ranked_f32_packed_batched(p[0] as *const f32, bv, bi, po, ws, nrows, ncols, k, chunk, nblocks, st),
            };
            let mut v = rc.get();
            if rust { v.1 = r } else { v.0 = r }
            rc.set(v);
        });
        let (x, y) = rc.get();
        g.check_eq(&label, "return", x, y);
    }
}

pub fn run() -> bool {
    let ctx = CudaContext::new(0).expect("cuda context");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.new_stream().expect("stream");
    let mut g = Gate { ctx, stream, rng: Rng(0x6466_6c61_7368_3221), calls: 0, bytes: 0, written: 0, elems: 0, failures: Vec::new(), family: "", fam_stats: Vec::new() };
    let only = std::env::var("GATE_ONLY").unwrap_or_default();
    let want = |f: &str| only.is_empty() || only.split(',').any(|o| f.contains(o));
    let rounds: usize = std::env::var("GATE_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    for _ in 0..rounds {
        if want("pack") {
            pack_taps(&mut g);
        }
        if want("keys") {
            context_keys(&mut g);
        }
        if want("conv") {
            dynamic_conv(&mut g);
        }
        if want("select") {
            greedy_select(&mut g);
        }
        if want("topk") {
            ranked_topk(&mut g);
        }
    }
    g.close_family();
    let mut launched = launch::launched_kernels();
    launched.sort();
    println!("oxide kernels launched: {}", launched.join(" "));
    let mut fams: Vec<(&str, usize, usize, usize)> = Vec::new();
    for &(f, c, b, x) in &g.fam_stats {
        if let Some(e) = fams.iter_mut().find(|e| e.0 == f) {
            e.1 += c;
            e.2 += b;
            e.3 += x;
        } else {
            fams.push((f, c, b, x));
        }
    }
    for (f, calls, bytes, fails) in &fams {
        println!("  {f:<24} {calls:>6} calls {bytes:>12} bytes {fails:>4} failing");
    }
    for f in g.failures.iter().take(60) {
        println!("  FAIL {f}");
    }
    println!(
        "coverage: {} writable bytes, {} written by the reference ({:.1}%)",
        g.elems, g.written, 100.0 * g.written as f64 / g.elems.max(1) as f64
    );
    let ok = g.failures.is_empty() && g.calls > 0;
    println!("dflash: {} launcher calls, {} bytes compared, {} failing -> {}", g.calls, g.bytes, g.failures.len(), if ok { "PASS" } else { "FAIL" });
    ok
}
