//! Gate for the flash-decode kernels (there is no nvcc twin to kdiff against: the kernel is new).
//!
//! (1) accuracy: every output against an f64 softmax(Q K^T * scale) V over the row's own keys, with
//!     the kernel's own bf16 inputs; bound |out - ref| <= 2^-8 |ref| + 2^-12 max|V| (bf16 output
//!     rounding is 2^-9 relative).
//! (2) row exactness, bit for bit: row r of an n-row launch (the MTP verify rows) against a 1-row
//!     launch of that row alone with kv_total = its own key count (the decode step), across chunk
//!     sizes and G instances. Keys past kv_total are NaN in the cache, so any read past the end
//!     poisons the output.
//! (3) mutation checks: the same comparison against the neighbouring key count, and across chunk
//!     sizes, must find differences (the bit-exact check is not vacuous).
//! (4) FD_TIME=1: time split + combine at the 35B shapes (16 heads, 2 KV heads, 256).
//! (5) the `_sel` kernels (QSA block bitmaps): an all-ones bitmap bit-identical to the plain kernels, random
//!     clustered selections against the f64 reference over the selected keys only, row exactness with each
//!     row's own bitmap, and a flipped block bit must change the output.
use kdiff::cuda_core::{CudaFunction, CudaStream, DeviceBuffer};
use kdiff::Rng;

const D: usize = 256;

fn bf16_bits(x: f32) -> u16 {
    // round to nearest even
    let b = x.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    (r >> 16) as u16
}
fn bf(x: u16) -> f64 {
    f32::from_bits((x as u32) << 16) as f64
}

struct Case {
    n_heads: usize,
    n_kv: usize,
    l: usize,     // kv_total
    rows: usize,  // query rows; row r sees l - rows + r + 1 keys
    cap: usize,   // cache capacity (>= l); keys l..cap are NaN
    qmul: f32,    // Q magnitude (peakiness of the softmax)
}

struct Data {
    q: Vec<u16>,  // [head][row][D]
    k: Vec<u16>,  // [kvh][cap][D]
    v: Vec<u16>,
}

fn make(r: &mut Rng, c: &Case) -> Data {
    let mut unif = |a: f32| -> u16 {
        let u = (r.next() >> 40) as f32 / (1u64 << 24) as f32;
        bf16_bits((2.0 * u - 1.0) * a)
    };
    let q: Vec<u16> = (0..c.n_heads * c.rows * D).map(|_| unif(2.0 * c.qmul)).collect();
    let mut k = vec![0x7fc1u16; c.n_kv * c.cap * D];
    let mut v = vec![0x7fc1u16; c.n_kv * c.cap * D];
    for h in 0..c.n_kv {
        for t in 0..c.l {
            for d in 0..D {
                k[(h * c.cap + t) * D + d] = unif(2.0);
                v[(h * c.cap + t) * D + d] = unif(1.0);
            }
        }
    }
    Data { q, k, v }
}

fn b8(x: u64) -> [u8; 8] {
    x.to_le_bytes()
}

struct Fns {
    g8: CudaFunction,
    g16: CudaFunction,
    g24: CudaFunction,
    comb: CudaFunction,
    f8: [CudaFunction; 3],
    /// g8, g16, g24 over bf16, then over F8E4M3
    sel: [CudaFunction; 6],
}

/// OCP e4m3 to f32 (finite codes; 0x7f / 0xff are NaN and never generated).
fn e4m3_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let (e, m) = (((b >> 3) & 0xf) as i32, (b & 7) as f32);
    if e == 0 { s * (m / 8.0) * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// One flash-decode call: split + combine for `rows` rows starting at query row `r0` of `dq`,
/// kv_total `l`, writing bf16 out [rows][n_heads][D]. Returns the host copy of out.
#[allow(clippy::too_many_arguments)]
fn call(st: &CudaStream, f: &Fns, c: &Case, dq: &DeviceBuffer<u8>, dk: &DeviceBuffer<u8>, dv: &DeviceBuffer<u8>,
       r0: usize, rows: usize, l: usize, chunk: usize, reps: usize) -> (Vec<u16>, f64) {
    call_k(st, f, c, dq, dk, dv, r0, rows, l, chunk, reps, false, None)
}

#[allow(clippy::too_many_arguments)]
fn call_k(st: &CudaStream, f: &Fns, c: &Case, dq: &DeviceBuffer<u8>, dk: &DeviceBuffer<u8>, dv: &DeviceBuffer<u8>,
       r0: usize, rows: usize, l: usize, chunk: usize, reps: usize, fp8: bool, sel: Option<(u64, usize)>) -> (Vec<u16>, f64) {
    call_kz(st, f, c, dq, dk, dv, r0, rows, l, chunk, reps, fp8, sel, 1)
}

/// `call_k` with the rows split over `z` blocks along grid z (rows / z rows each).
#[allow(clippy::too_many_arguments)]
fn call_kz(st: &CudaStream, f: &Fns, c: &Case, dq: &DeviceBuffer<u8>, dk: &DeviceBuffer<u8>, dv: &DeviceBuffer<u8>,
       r0: usize, rows: usize, l: usize, chunk: usize, reps: usize, fp8: bool, sel: Option<(u64, usize)>, z: usize) -> (Vec<u16>, f64) {
    call_kzd(st, f, c, dq, dk, dv, r0, rows, l, chunk, reps, fp8, sel, z, None)
}

/// `call_kz` with `dynk = Some((base, grid_l))`: the kernels read `base` past keys from device memory (given
/// `l - base` by value) and the grid covers `grid_l >= l` keys, as a captured CUDA graph runs them.
#[allow(clippy::too_many_arguments)]
fn call_kzd(st: &CudaStream, f: &Fns, c: &Case, dq: &DeviceBuffer<u8>, dk: &DeviceBuffer<u8>, dv: &DeviceBuffer<u8>,
       r0: usize, rows: usize, l: usize, chunk: usize, reps: usize, fp8: bool, sel: Option<(u64, usize)>, z: usize,
       dynk: Option<(usize, usize)>) -> (Vec<u16>, f64) {
    let n_rep = c.n_heads / c.n_kv;
    assert!(rows % z == 0);
    let rpb = rows / z;
    let g = n_rep * rpb;
    let gi = if g <= 8 { 0 } else if g <= 16 { 1 } else { 2 };
    let func = if sel.is_some() { &f.sel[gi + if fp8 { 3 } else { 0 }] } else { match (fp8, g <= 8, g <= 16) {
        (false, true, _) => &f.g8,
        (false, false, true) => &f.g16,
        (false, false, false) => &f.g24,
        (true, true, _) => &f.f8[0],
        (true, false, true) => &f.f8[1],
        (true, false, false) => &f.f8[2],
    } };
    assert!(g <= 24);
    let nchunks = dynk.map_or(l, |d| d.1).div_ceil(chunk);
    let base_buf = DeviceBuffer::from_host(st, &(dynk.map_or(0, |d| d.0) as u32).to_le_bytes()).unwrap();
    let (l_arg, kv_ptr) = match dynk { Some((b, _)) => (l - b, base_buf.cu_deviceptr()), None => (l, 0u64) };
    let nq = rows * c.n_heads;
    let part = DeviceBuffer::from_host(st, &vec![0xffu8; nq * nchunks * D * 4]).unwrap();
    let meta = DeviceBuffer::from_host(st, &vec![0xffu8; nq * nchunks * 2 * 4]).unwrap();
    let out = DeviceBuffer::from_host(st, &vec![0xffu8; nq * D * 2]).unwrap();
    let qp = dq.cu_deviceptr() + (r0 * D * 2) as u64;
    let scale = 1.0f32 / 16.0;
    let launch = || {
        let mut a: Vec<[u8; 8]> = vec![
            b8(qp), b8(dk.cu_deviceptr()), b8(dv.cu_deviceptr()), b8(part.cu_deviceptr()), b8(meta.cu_deviceptr()),
            b8(scale.to_bits() as u64), b8(n_rep as u64), b8(c.n_heads as u64), b8(l_arg as u64), b8(rpb as u64),
            b8(chunk as u64), b8(nchunks as u64), b8((c.rows * D) as u64), b8(D as u64),
            b8((c.cap * D) as u64), b8((c.cap * D) as u64),
        ];
        if let Some((ptr, ws)) = sel {
            a.push(b8(ptr));
            a.push(b8(ws as u64));
        }
        a.push(b8(kv_ptr));
        let mut p: Vec<*mut std::ffi::c_void> = a.iter_mut().map(|v| v.as_mut_ptr() as *mut std::ffi::c_void).collect();
        unsafe { kdiff::cuda_core::simt::launch_kernel_on_stream(func, (nchunks as u32, c.n_kv as u32, z as u32), (256, 1, 1), 0, st, &mut p).unwrap() };
        let mut b: Vec<[u8; 8]> = vec![
            b8(part.cu_deviceptr()), b8(meta.cu_deviceptr()), b8(out.cu_deviceptr()), b8(c.n_heads as u64), b8(rows as u64),
            b8(l_arg as u64), b8(chunk as u64), b8(nchunks as u64), b8((c.n_heads * D) as u64), b8(D as u64),
            b8(kv_ptr),
        ];
        let mut p: Vec<*mut std::ffi::c_void> = b.iter_mut().map(|v| v.as_mut_ptr() as *mut std::ffi::c_void).collect();
        unsafe { kdiff::cuda_core::simt::launch_kernel_on_stream(&f.comb, (c.n_heads as u32, rows as u32, 1), (256, 1, 1), 0, st, &mut p).unwrap() };
    };
    launch();
    st.synchronize().unwrap();
    let mut us = 0.0;
    if reps > 0 {
        for _ in 0..10 {
            launch();
        }
        st.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            launch();
        }
        st.synchronize().unwrap();
        us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    }
    let bytes = out.to_host_vec(st).unwrap();
    (bytes.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(), us)
}

/// f64 reference for query row r (0-based within the case's rows), all heads: [n_heads][D].
fn reference(c: &Case, dt: &Data, r: usize) -> Vec<f64> {
    reference_sel(c, dt, r, None)
}

fn picked(words: Option<&[u32]>, t: usize) -> bool {
    words.is_none_or(|w| (w[t / 128] >> ((t % 128) / 4)) & 1 != 0)
}

/// `reference` over the keys row r's bitmap `words` keeps.
fn reference_sel(c: &Case, dt: &Data, r: usize, words: Option<&[u32]>) -> Vec<f64> {
    let n_rep = c.n_heads / c.n_kv;
    let len = c.l - c.rows + r + 1;
    let mut out = vec![0f64; c.n_heads * D];
    for h in 0..c.n_heads {
        let kvh = h / n_rep;
        let qv: Vec<f64> = (0..D).map(|d| bf(dt.q[(h * c.rows + r) * D + d]) / 16.0).collect();
        let mut s = vec![0f64; len];
        let mut mx = f64::NEG_INFINITY;
        for (t, st) in s.iter_mut().enumerate() {
            if !picked(words, t) {
                *st = f64::NEG_INFINITY;
                continue;
            }
            let kr = &dt.k[(kvh * c.cap + t) * D..(kvh * c.cap + t + 1) * D];
            *st = (0..D).map(|d| qv[d] * bf(kr[d])).sum();
            mx = mx.max(*st);
        }
        let mut den = 0.0;
        for st in s.iter_mut() {
            *st = (*st - mx).exp();
            den += *st;
        }
        for (t, p) in s.iter().enumerate() {
            let vr = &dt.v[(kvh * c.cap + t) * D..(kvh * c.cap + t + 1) * D];
            for d in 0..D {
                out[h * D + d] += p * bf(vr[d]);
            }
        }
        for d in 0..D {
            out[h * D + d] /= den;
        }
    }
    out
}

pub fn run() -> bool {
    let root = std::env::var("FD_ROOT").unwrap_or_else(|_| format!("{}/src/titan-engine/oxide-kernels/flash-decode", std::env::var("HOME").unwrap()));
    let ctx = kdiff::cuda_core::CudaContext::new(0).expect("cuda context");
    let st = ctx.default_stream();
    let m = ctx.load_module_from_file(&format!("{root}/flash_decode.ptx")).expect("load flash_decode.ptx");
    let f = Fns {
        g8: m.load_function("flash_decode_split_g8").unwrap(),
        g16: m.load_function("flash_decode_split_g16").unwrap(),
        g24: m.load_function("flash_decode_split_g24").unwrap(),
        comb: m.load_function("flash_decode_combine").unwrap(),
        f8: [
            m.load_function("flash_decode_split_g8_fp8").unwrap(),
            m.load_function("flash_decode_split_g16_fp8").unwrap(),
            m.load_function("flash_decode_split_g24_fp8").unwrap(),
        ],
        sel: [
            m.load_function("flash_decode_split_g8_sel").unwrap(),
            m.load_function("flash_decode_split_g16_sel").unwrap(),
            m.load_function("flash_decode_split_g24_sel").unwrap(),
            m.load_function("flash_decode_split_g8_fp8_sel").unwrap(),
            m.load_function("flash_decode_split_g16_fp8_sel").unwrap(),
            m.load_function("flash_decode_split_g24_fp8_sel").unwrap(),
        ],
    };
    if !sel_gate(&st, &f) {
        return false;
    }
    // (0) F8E4M3 cache, bit for bit: the fp8 kernels against the bf16 kernels on the same cache cast to bf16
    {
        let (mut n8, mut bad8) = (0usize, 0usize);
        let mut rng = Rng(0x5EED_F8F8_0123_4567);
        for &(n_heads, n_kv) in &[(16usize, 2usize), (8, 1)] {
            for &l in &[1usize, 3, 128, 129, 1000, 4099, 13000] {
                let n_rep = n_heads / n_kv;
                for rows in 1..=(24 / n_rep).clamp(1, 3) {
                    if rows > l {
                        continue;
                    }
                    let c = Case { n_heads, n_kv, l, rows, cap: l + 37, qmul: 2.0 };
                    let base = make(&mut rng, &c);
                    let mut k8 = vec![0x7fu8; n_kv * c.cap * D];
                    let mut v8 = vec![0x7fu8; n_kv * c.cap * D];
                    let mut kb = vec![0x7fc1u16; n_kv * c.cap * D];
                    let mut vb = vec![0x7fc1u16; n_kv * c.cap * D];
                    for h in 0..n_kv {
                        for t in 0..l {
                            for d in 0..D {
                                let i = (h * c.cap + t) * D + d;
                                let mut pick = || loop {
                                    let b = (rng.next() >> 56) as u8;
                                    if b & 0x7f != 0x7f {
                                        break b;
                                    }
                                };
                                k8[i] = pick();
                                v8[i] = pick();
                                kb[i] = bf16_bits(e4m3_f32(k8[i]));
                                vb[i] = bf16_bits(e4m3_f32(v8[i]));
                            }
                        }
                    }
                    let dq = DeviceBuffer::from_host(&st, &kdiff::as_bytes(&base.q)).unwrap();
                    let (dkb, dvb) = (DeviceBuffer::from_host(&st, &kdiff::as_bytes(&kb)).unwrap(), DeviceBuffer::from_host(&st, &kdiff::as_bytes(&vb)).unwrap());
                    let (dk8, dv8) = (DeviceBuffer::from_host(&st, &k8).unwrap(), DeviceBuffer::from_host(&st, &v8).unwrap());
                    for &chunk in &[128usize, 256] {
                        let (a, _) = call_k(&st, &f, &c, &dq, &dkb, &dvb, 0, rows, l, chunk, 0, false, None);
                        let (b, _) = call_k(&st, &f, &c, &dq, &dk8, &dv8, 0, rows, l, chunk, 0, true, None);
                        let (bz, _) = call_kz(&st, &f, &c, &dq, &dk8, &dv8, 0, rows, l, chunk, 0, true, None, rows);
                        n8 += 1;
                        if b != bz {
                            bad8 += 1;
                            println!("FP8 Z-SPLIT MISMATCH heads {n_heads}/{n_kv} l {l} rows {rows} chunk {chunk}");
                        }
                        if a != b {
                            bad8 += 1;
                            let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                            println!("FP8 MISMATCH heads {n_heads}/{n_kv} l {l} rows {rows} chunk {chunk}: {diff} of {} values", a.len());
                        }
                    }
                }
            }
        }
        println!("fp8: {n8} launches bit-identical to the bf16 kernel on the cast cache: {}", if bad8 == 0 { "PASS" } else { "FAIL" });
        if bad8 > 0 {
            return false;
        }
    }
    let mut rng = Rng(0xF1A5_4DEC);
    let mut ok = true;
    let (mut n_acc, mut worst, mut n_exact, mut n_exact_fail, mut n_mut, mut n_mut_caught) = (0usize, 0f64, 0usize, 0usize, 0usize, 0usize);
    let quick = std::env::var("FD_QUICK").is_ok_and(|v| v == "1");
    let mut lens: Vec<usize> = vec![1, 2, 3, 4, 127, 128, 129, 130, 255, 256, 257, 511, 513, 1000, 4096, 4099];
    if !quick {
        lens.extend([13000, 28001]);
    }
    for &(n_heads, n_kv) in &[(16usize, 2usize), (16, 4), (8, 1)] {
        for &l in &lens {
            let n_rep = n_heads / n_kv;
            let max_rows = (24 / n_rep).clamp(1, 3);
            for rows in 1..=max_rows {
                if rows > l {
                    continue;
                }
                if (n_heads, n_kv) != (16, 2) && l > 4099 {
                    continue;
                }
                let qmul = if l % 2 == 0 { 1.0 } else { 3.0 };
                let c = Case { n_heads, n_kv, l, rows, cap: l + 37, qmul };
                let dt = make(&mut rng, &c);
                let dq = DeviceBuffer::from_host(&st, &kdiff::as_bytes(&dt.q)).unwrap();
                let dk = DeviceBuffer::from_host(&st, &kdiff::as_bytes(&dt.k)).unwrap();
                let dv = DeviceBuffer::from_host(&st, &kdiff::as_bytes(&dt.v)).unwrap();
                let chunks: &[usize] = if l > 2000 { &[256, 512] } else { &[128, 256, 512] };
                let mut outs = Vec::new();
                for &chunk in chunks {
                    let (o, _) = call(&st, &f, &c, &dq, &dk, &dv, 0, rows, l, chunk, 0);
                    // (1) accuracy
                    for r in 0..rows {
                        let rf = reference(&c, &dt, r);
                        let vmax = 1.0;
                        for i in 0..n_heads * D {
                            let got = bf(o[r * n_heads * D + i]);
                            let err = (got - rf[i]).abs();
                            let tol = rf[i].abs() / 256.0 + vmax / 4096.0;
                            worst = worst.max(err / tol);
                            n_acc += 1;
                            if !(err <= tol) {
                                if ok {
                                    println!("ACCURACY FAIL heads {n_heads}/{n_kv} L {l} rows {rows} chunk {chunk} row {r} i {i}: got {got} ref {}", rf[i]);
                                }
                                ok = false;
                            }
                        }
                    }
                    // (2) row exactness vs 1-row launches, (3) mutation: neighbouring key count
                    for r in 0..rows {
                        let own = l - rows + r + 1;
                        let (o1, _) = call(&st, &f, &c, &dq, &dk, &dv, r, 1, own, chunk, 0);
                        let row = &o[r * n_heads * D..(r + 1) * n_heads * D];
                        n_exact += 1;
                        if row != &o1[..] {
                            n_exact_fail += 1;
                            ok = false;
                            let nd = row.iter().zip(o1.iter()).filter(|(a, b)| a != b).count();
                            println!("ROW-EXACT FAIL heads {n_heads}/{n_kv} L {l} rows {rows} chunk {chunk} row {r}: {nd} of {} differ", row.len());
                        }
                        if own > 1 && rows > 1 {
                            let (om, _) = call(&st, &f, &c, &dq, &dk, &dv, r, 1, own - 1, chunk, 0);
                            n_mut += 1;
                            if row != &om[..] {
                                n_mut_caught += 1;
                            }
                        }
                    }
                    // (2c) device-read past keys under a grid sized past the call: bit-identical to the plain launch
                    let past = l - rows;
                    let (od, _) = call_kzd(&st, &f, &c, &dq, &dk, &dv, 0, rows, l, chunk, 0, false, None, 1, Some((past, l.next_multiple_of(1024) + chunk)));
                    n_exact += 1;
                    if od != o {
                        n_exact_fail += 1;
                        ok = false;
                        println!("DEVICE-BASE FAIL heads {n_heads}/{n_kv} L {l} rows {rows} chunk {chunk}");
                    }
                    // (2b) rows split over grid z: bit-identical to the one-block launch
                    if rows > 1 {
                        let (oz, _) = call_kz(&st, &f, &c, &dq, &dk, &dv, 0, rows, l, chunk, 0, false, None, rows);
                        n_exact += 1;
                        if oz != o {
                            n_exact_fail += 1;
                            ok = false;
                            println!("Z-SPLIT FAIL heads {n_heads}/{n_kv} L {l} rows {rows} chunk {chunk}");
                        }
                    }
                    outs.push(o);
                }
                if rows == 1 && n_heads == 16 && l > 256 {
                    let nd = outs[0].iter().zip(outs.last().unwrap().iter()).filter(|(a, b)| a != b).count();
                    println!("  L {l}: chunk {} vs {} differ in {nd} of {} outputs (summation order)", chunks[0], chunks[chunks.len() - 1], outs[0].len());
                }
            }
        }
    }
    println!("accuracy: {n_acc} outputs, worst err/tol {worst:.3}");
    println!("row exactness: {n_exact} rows compared bit for bit, {n_exact_fail} failing");
    println!("mutation (neighbouring key count): {n_mut_caught} of {n_mut} caught");
    if n_mut_caught * 10 < n_mut * 9 {
        println!("MUTATION CHECK WEAK");
        ok = false;
    }
    if std::env::var("FD_TIME").is_ok_and(|v| v == "1") {
        for &l in &[300usize, 600, 1200, 2400, 5000] {
            let c = Case { n_heads: 16, n_kv: 2, l, rows: 2, cap: l + 64, qmul: 1.0 };
            let dt = make(&mut rng, &c);
            let dq = DeviceBuffer::from_host(&st, &kdiff::as_bytes(&dt.q)).unwrap();
            let k8: Vec<u8> = (0..c.n_kv * c.cap * D).map(|i| (i * 37 % 120) as u8).collect();
            let (dk, dv) = (DeviceBuffer::from_host(&st, &k8).unwrap(), DeviceBuffer::from_host(&st, &k8).unwrap());
            for z in [1usize, 2] {
                let (_, us) = call_kz(&st, &f, &c, &dq, &dk, &dv, 0, 2, l, 256, 200, true, None, z);
                println!("  time fp8 L {l} rows 2 z {z}: {us:.1} us");
            }
        }
        for &l in &[2100usize, 4096, 13000, 28000, 60000] {
            let c = Case { n_heads: 16, n_kv: 2, l, rows: 3, cap: l + 64, qmul: 1.0 };
            let dt = make(&mut rng, &c);
            let dq = DeviceBuffer::from_host(&st, &kdiff::as_bytes(&dt.q)).unwrap();
            let dk = DeviceBuffer::from_host(&st, &kdiff::as_bytes(&dt.k)).unwrap();
            let dv = DeviceBuffer::from_host(&st, &kdiff::as_bytes(&dt.v)).unwrap();
            for &rows in &[1usize, 3] {
                for &chunk in &[128usize, 256, 512, 1024] {
                    let (_, us) = call(&st, &f, &c, &dq, &dk, &dv, 0, rows, l, chunk, 200);
                    let gb = (2 * l * D * 2 * 2) as f64 / (us * 1e3);
                    println!("  time L {l} rows {rows} chunk {chunk}: {us:.1} us ({gb:.0} GB/s of K+V)");
                }
            }
        }
    }
    println!("flash-decode gate: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

/// Bitmaps for `rows` rows over `l` keys, `ws` words each: runs of picked 4-key blocks (density about `dens`), each
/// row's last (partial) block always picked, as QSA's tail is.
fn bitmaps(rng: &mut Rng, rows: usize, l: usize, ws: usize, dens: f64) -> Vec<u32> {
    let mut b = vec![0u32; rows * ws];
    let nb = l.div_ceil(4);
    for r in 0..rows {
        let mut j = 0;
        while j < nb {
            let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            let run = 1 + (rng.next() >> 60) as usize;
            if u < dens / 4.0 {
                for jj in j..(j + run).min(nb) {
                    b[r * ws + jj / 32] |= 1 << (jj % 32);
                }
            }
            j += run;
        }
        let own = l - rows + r;
        b[r * ws + own / 128] |= 1 << ((own % 128) / 4);
    }
    b
}

/// (5): the `_sel` kernels.
fn sel_gate(st: &CudaStream, f: &Fns) -> bool {
    let mut rng = Rng(0x5E1E_C7ED);
    let (mut n_id, mut bad_id, mut n_acc, mut worst, mut n_ex, mut bad_ex, mut n_mut, mut caught) = (0usize, 0usize, 0usize, 0f64, 0usize, 0usize, 0usize, 0usize);
    let mut ok = true;
    for &(n_heads, n_kv) in &[(16usize, 2usize), (8, 1)] {
        let n_rep = n_heads / n_kv;
        for &l in &[3usize, 129, 1000, 2051, 4099, 13000] {
            for rows in 1..=(24 / n_rep).clamp(1, 3) {
                if rows > l {
                    continue;
                }
                let c = Case { n_heads, n_kv, l, rows, cap: l + 37, qmul: if l % 2 == 0 { 1.0 } else { 3.0 } };
                let dt = make(&mut rng, &c);
                let dq = DeviceBuffer::from_host(st, &kdiff::as_bytes(&dt.q)).unwrap();
                let dk = DeviceBuffer::from_host(st, &kdiff::as_bytes(&dt.k)).unwrap();
                let dv = DeviceBuffer::from_host(st, &kdiff::as_bytes(&dt.v)).unwrap();
                let ws = l.div_ceil(128) + 1;
                for &chunk in &[128usize, 512] {
                    // all ones: the plain kernel's bits
                    let ones = DeviceBuffer::from_host(st, &kdiff::as_bytes(&vec![u32::MAX; rows * ws])).unwrap();
                    let (a, _) = call_k(st, f, &c, &dq, &dk, &dv, 0, rows, l, chunk, 0, false, None);
                    let (b, _) = call_k(st, f, &c, &dq, &dk, &dv, 0, rows, l, chunk, 0, false, Some((ones.cu_deviceptr(), ws)));
                    n_id += 1;
                    if a != b {
                        bad_id += 1;
                        println!("SEL ALL-ONES MISMATCH heads {n_heads}/{n_kv} l {l} rows {rows} chunk {chunk}");
                    }
                    for &dens in &[0.05f64, 0.4] {
                        let bm = bitmaps(&mut rng, rows, l, ws, dens);
                        let dsel = DeviceBuffer::from_host(st, &kdiff::as_bytes(&bm)).unwrap();
                        let (o, _) = call_k(st, f, &c, &dq, &dk, &dv, 0, rows, l, chunk, 0, false, Some((dsel.cu_deviceptr(), ws)));
                        for r in 0..rows {
                            let rf = reference_sel(&c, &dt, r, Some(&bm[r * ws..(r + 1) * ws]));
                            for i in 0..n_heads * D {
                                let got = bf(o[r * n_heads * D + i]);
                                let err = (got - rf[i]).abs();
                                let tol = rf[i].abs() / 256.0 + 1.0 / 4096.0;
                                worst = worst.max(err / tol);
                                n_acc += 1;
                                if !(err <= tol) {
                                    if ok {
                                        println!("SEL ACCURACY FAIL heads {n_heads}/{n_kv} L {l} rows {rows} chunk {chunk} dens {dens} row {r} i {i}: got {got} ref {}", rf[i]);
                                    }
                                    ok = false;
                                }
                            }
                            let own = l - rows + r + 1;
                            let row_sel = dsel.cu_deviceptr() + (r * ws * 4) as u64;
                            let (o1, _) = call_k(st, f, &c, &dq, &dk, &dv, r, 1, own, chunk, 0, false, Some((row_sel, ws)));
                            n_ex += 1;
                            if o[r * n_heads * D..(r + 1) * n_heads * D] != o1[..] {
                                bad_ex += 1;
                                println!("SEL ROW-EXACT FAIL heads {n_heads}/{n_kv} L {l} rows {rows} chunk {chunk} row {r}");
                            }
                        }
                        // flip the lowest picked block of row 0 off: the output must move
                        if let Some(j) = (0..(l - rows + 1).div_ceil(4)).find(|&j| bm[j / 32] >> (j % 32) & 1 != 0) {
                            let mut bm2 = bm.clone();
                            bm2[j / 32] &= !(1 << (j % 32));
                            if bm2[..ws].iter().any(|&w| w != 0) {
                                let d2 = DeviceBuffer::from_host(st, &kdiff::as_bytes(&bm2)).unwrap();
                                let (o2, _) = call_k(st, f, &c, &dq, &dk, &dv, 0, rows, l, chunk, 0, false, Some((d2.cu_deviceptr(), ws)));
                                n_mut += 1;
                                if o2[..n_heads * D] != o[..n_heads * D] {
                                    caught += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!("sel: {n_id} all-ones launches, {bad_id} differing from the plain kernel");
    println!("sel: accuracy {n_acc} outputs, worst err/tol {worst:.3}; row exactness {n_ex} rows, {bad_ex} failing; flipped bit caught {caught} of {n_mut}");
    ok &= bad_id == 0 && bad_ex == 0 && caught * 10 >= n_mut * 9;
    if std::env::var("FD_TIME").is_ok_and(|v| v == "1") {
        for &l in &[30000usize, 100000] {
            let c = Case { n_heads: 16, n_kv: 2, l, rows: 1, cap: l + 64, qmul: 1.0 };
            let dt = make(&mut rng, &c);
            let dq = DeviceBuffer::from_host(st, &kdiff::as_bytes(&dt.q)).unwrap();
            let dk = DeviceBuffer::from_host(st, &kdiff::as_bytes(&dt.k)).unwrap();
            let dv = DeviceBuffer::from_host(st, &kdiff::as_bytes(&dt.v)).unwrap();
            let ws = l.div_ceil(128);
            let bm = bitmaps(&mut rng, 1, l, ws, 2048.0 / l as f64);
            let dsel = DeviceBuffer::from_host(st, &kdiff::as_bytes(&bm)).unwrap();
            let picked: u32 = bm.iter().map(|w| w.count_ones()).sum();
            let (_, dense) = call_k(st, f, &c, &dq, &dk, &dv, 0, 1, l, 512, 200, false, None);
            let (_, sparse) = call_k(st, f, &c, &dq, &dk, &dv, 0, 1, l, 512, 200, false, Some((dsel.cu_deviceptr(), ws)));
            println!("  sel time L {l}: dense {dense:.1} us, {} picked keys {sparse:.1} us", picked * 4);
        }
    }
    println!("flash-decode sel gate: {}", if ok { "PASS" } else { "FAIL" });
    ok
}
