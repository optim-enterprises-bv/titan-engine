//! Gate: `ink_attn_rows_g3` (one launch for T rows) against titan's `ink_attn_split` (ref/ink_ref.ptx, the NVRTC
//! source of mistralrs-core/src/titan_inkling.rs) launched once per row with T = 1, as decode runs it, at the split
//! count decode uses. Every byte of every row's partials must match.
use kdiff::Rng;
use kdiff::cuda_core::{CudaContext, DeviceBuffer, simt::launch_kernel_on_stream};
use std::ffi::c_void;

/// titan_inkling.rs: aim for this many (kv head, query, split) blocks, at least this many keys per split.
const ATTN_TARGET_BLOCKS: usize = 512;
const ATTN_MIN_KEYS: usize = 64;

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Case {
    t: usize,
    l: usize,
    cap: usize,
    ext: usize,
    start: usize,
    swa: bool,
    fp8: bool,
}

pub fn run() -> bool {
    let root = concat!(env!("CARGO_MANIFEST_DIR"));
    let ctx = CudaContext::new(0).expect("cuda context");
    let st = ctx.default_stream();
    let reference = ctx.load_module_from_ptx_src(&std::fs::read_to_string(format!("{root}/ref/ink_ref.ptx")).unwrap()).unwrap();
    let oxide = ctx.load_module_from_ptx_src(&std::fs::read_to_string(format!("{root}/ink_attn_rows.ptx")).unwrap()).unwrap();
    let fref = reference.load_function("ink_attn_split").unwrap();
    let fox = oxide.load_function("ink_attn_rows_g3").unwrap();
    let mut rng = Rng(0x1a77_e5);
    let (h, hkv, d) = (24usize, 8usize, 128usize);
    let mut cases = Vec::new();
    for &t in &[1usize, 2, 3, 4, 5, 7, 8] {
        for &l in &[1usize, 37, 640, 1032, 5000, 25000] {
            for &(swa, fp8) in &[(false, true), (true, true), (false, false), (true, false)] {
                if swa && l > 1032 {
                    continue;
                }
                let cap = if l % 3 == 0 { l } else { l + 96 };
                let start = if swa { 3000 + l } else { l.saturating_sub(t) + rng.next() as usize % 3 };
                cases.push(Case { t, l, cap, ext: if l % 2 == 0 { 1024 } else { 63 }, start, swa, fp8 });
            }
        }
    }
    let (mut calls, mut bytes, mut fails) = (0usize, 0usize, 0usize);
    for c in &cases {
        let es = if c.fp8 { 1 } else { 2 };
        let kvlen = hkv * c.cap * d * es;
        let kv = |rng: &mut Rng| -> Vec<u8> {
            if c.fp8 {
                // F8E4M3 bytes without NaN (0x7F / 0xFF)
                (0..kvlen).map(|_| { let b = (rng.next() & 0xFF) as u8; if b & 0x7F == 0x7F { b ^ 1 } else { b } }).collect()
            } else {
                (0..kvlen / 2).flat_map(|_| { let x = ((rng.next() % 2000) as f32 / 1000.0 - 1.0).to_bits(); (((x >> 16) as u16).to_le_bytes()) }).collect()
            }
        };
        let kb = kv(&mut rng);
        let vb = kv(&mut rng);
        let qf: Vec<f32> = (0..c.t * h * d).map(|_| (rng.next() % 2000) as f32 / 1000.0 - 1.0).collect();
        let tf: Vec<f32> = (0..c.t * h * (c.ext + 1)).map(|_| (rng.next() % 4000) as f32 / 1000.0 - 2.0).collect();
        let splits = (ATTN_TARGET_BLOCKS / hkv).clamp(1, c.l.div_ceil(ATTN_MIN_KEYS).max(1));
        let part_len = c.t * h * splits * 130;
        let init: Vec<f32> = (0..part_len).map(|i| f32::from_bits(0x7fc0_0000 | i as u32 & 0xff)).collect();
        let up = |b: &[u8]| DeviceBuffer::from_host(&st, b).unwrap();
        let (dq, dk, dv, dt) = (up(&f32s(&qf)), up(&kb), up(&vb), up(&f32s(&tf)));
        let (pr, po) = (up(&f32s(&init)), up(&f32s(&init)));
        let end = c.start + c.t;
        let first_key = (end - c.l) as i32;
        // K/V views (Hkv, L, 128) over a (Hkv, cap, 128) cache: the last L rows of each head's buffer
        let off = (c.cap - c.l) * d * es;
        let (kh, kj) = ((c.cap * d) as i64, d as i64);
        let scale = 1.0f32 / (d as f32).sqrt();
        let (swa_i, n_swa, fp8_i) = (i32::from(c.swa), 1024i32, i32::from(c.fp8));
        let (hi, hkvi, li, exti, si) = (h as i32, hkv as i32, c.l as i32, c.ext as i32, splits as i32);
        for r in 0..c.t {
            let mut a = [
                (dq.cu_deviceptr() + (r * h * d * 4) as u64).to_le_bytes(),
                (dk.cu_deviceptr() + off as u64).to_le_bytes(),
                (dv.cu_deviceptr() + off as u64).to_le_bytes(),
                kh.to_le_bytes(), kj.to_le_bytes(), kh.to_le_bytes(), kj.to_le_bytes(),
                (dt.cu_deviceptr() + (r * h * (c.ext + 1) * 4) as u64).to_le_bytes(),
                (pr.cu_deviceptr() + (r * h * splits * 130 * 4) as u64).to_le_bytes(),
                1u64.to_le_bytes(), (hi as u64).to_le_bytes(), (hkvi as u64).to_le_bytes(), (li as u64).to_le_bytes(),
                (exti as u64).to_le_bytes(), ((c.start + r) as u64).to_le_bytes(), (first_key as u32 as u64).to_le_bytes(),
                (swa_i as u64).to_le_bytes(), (n_swa as u64).to_le_bytes(), (scale.to_bits() as u64).to_le_bytes(),
                (si as u64).to_le_bytes(), (fp8_i as u64).to_le_bytes(),
            ];
            let mut ptrs: Vec<*mut c_void> = a.iter_mut().map(|x| x.as_mut_ptr() as *mut c_void).collect();
            unsafe { launch_kernel_on_stream(&fref, (hkv as u32, 1, splits as u32), (128, 1, 1), 0, &st, &mut ptrs).unwrap() };
        }
        let mut a = [
            dq.cu_deviceptr().to_le_bytes(),
            (dk.cu_deviceptr() + off as u64).to_le_bytes(),
            (dv.cu_deviceptr() + off as u64).to_le_bytes(),
            kh.to_le_bytes(), kj.to_le_bytes(), kh.to_le_bytes(), kj.to_le_bytes(),
            dt.cu_deviceptr().to_le_bytes(),
            po.cu_deviceptr().to_le_bytes(),
            (c.t as u64).to_le_bytes(), (hi as u64).to_le_bytes(), (hkvi as u64).to_le_bytes(), (li as u64).to_le_bytes(),
            (exti as u64).to_le_bytes(), (c.start as u64).to_le_bytes(), (first_key as u32 as u64).to_le_bytes(),
            (swa_i as u64).to_le_bytes(), (n_swa as u64).to_le_bytes(), (scale.to_bits() as u64).to_le_bytes(),
            (si as u64).to_le_bytes(), (fp8_i as u64).to_le_bytes(),
        ];
        let mut ptrs: Vec<*mut c_void> = a.iter_mut().map(|x| x.as_mut_ptr() as *mut c_void).collect();
        unsafe {
            launch_kernel_on_stream(&fox, (hkv as u32, splits as u32, c.t.div_ceil(crate::ROWS) as u32), (128, 1, 1), 0, &st, &mut ptrs).unwrap()
        };
        st.synchronize().unwrap();
        let x = pr.to_host_vec(&st).unwrap();
        let y = po.to_host_vec(&st).unwrap();
        calls += 1;
        bytes += x.len();
        let bad = x.iter().zip(&y).filter(|(a, b)| a != b).count();
        if bad > 0 {
            fails += 1;
            let i = x.iter().zip(&y).position(|(a, b)| a != b).unwrap() & !3;
            println!(
                "  FAIL t={} l={} cap={} ext={} start={} swa={} fp8={} splits={splits}: {bad} bytes differ (first word {}: ref {:08x} oxide {:08x})",
                c.t, c.l, c.cap, c.ext, c.start, c.swa, c.fp8, i / 4,
                u32::from_le_bytes(x[i..i + 4].try_into().unwrap()), u32::from_le_bytes(y[i..i + 4].try_into().unwrap())
            );
        }
    }
    let ok = fails == 0 && calls > 0;
    println!("ink-attn-rows: {calls} cases, {bytes} bytes compared, {fails} failing -> {}", if ok { "PASS (bit-identical)" } else { "FAIL" });
    ok
}
