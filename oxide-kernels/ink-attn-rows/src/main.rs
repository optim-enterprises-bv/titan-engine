//! Inkling 2's decode attention for several query rows at once (speculative verification), in cuda-oxide.
//!
//! `ink_attn_rows_g3`: the arithmetic of titan's `ink_attn_split` (mistralrs-core/src/titan_inkling.rs, compiled by
//! NVRTC: default options, contracted FMAs, `__expf` as `ex2.approx`), for up to 4 query rows per block: grid
//! (Hkv, S, ceil(T / 4)), 128 threads. Each warp walks keys `j0 + warp, j0 + warp + 4, ..` of its split exactly as the
//! one-row kernel does and updates every row's running max / sum / accumulator from the same loaded key and value, so
//! K/V are read once per 4 rows instead of once per row. Every row's partial `(max, sum, acc[128])` is bit-identical to
//! a one-row `ink_attn_split` launch for that row with the same split count: a verification row then equals the decode
//! step it checks. The partials feed the existing `ink_attn_combine`. G = H / Hkv = 3 (Inkling-2-Mini).
//!
//! Gate (src/gate.rs): the NVRTC source built by ref/build_ref.sh, launched once per row, against one launch here.
#![allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]
#![allow(unsafe_op_in_unsafe_fn)]
mod gate;

use cuda_device::{SharedArray, kernel, ptx_asm, thread, warp};
use cuda_host::cuda_module;

/// Query rows per block.
pub const ROWS: usize = 4;
/// Query heads per KV head.
pub const G: usize = 3;
/// Row-head states per block.
pub const RG: usize = ROWS * G;

#[cuda_module]
mod kernels {
    use super::*;

    const FULL: u32 = 0xffff_ffff;
    const LOG2E: f32 = f32::from_bits(0x3FB8_AA3B);

    // the reference's PTX, op for op (no `.rn` where it has none, so ptxas contracts the same way)
    #[inline(always)]
    fn mul(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("mul.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
        r
    }
    #[inline(always)]
    fn add(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("add.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
        r
    }
    #[inline(always)]
    fn sub(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("sub.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
        r
    }
    #[inline(always)]
    fn fma(a: f32, b: f32, c: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("fma.rn.f32 %0, %1, %2, %3;", out("=f") r, in("f") a, in("f") b, in("f") c, options(register_only)) };
        r
    }
    #[inline(always)]
    fn fmax(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("max.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
        r
    }
    /// `__expf(x)`: `ex2.approx.f32(x * log2e)`.
    #[inline(always)]
    fn expf(x: f32) -> f32 {
        let y = mul(x, LOG2E);
        let r: f32;
        unsafe { ptx_asm!("ex2.approx.f32 %0, %1;", out("=f") r, in("f") y, options(register_only)) };
        r
    }
    /// `v > -3.0e38f` as the reference compiles it (`setp.leu.f32` against 0fFF61B1E6, negated).
    #[inline(always)]
    fn gt_floor(v: f32) -> bool {
        let r: u32;
        unsafe {
            ptx_asm!("{ .reg .pred p; setp.leu.f32 p, %1, 0fFF61B1E6; selp.u32 %0, 0, 1, p; }", out("=r") r, in("f") v, options(register_only))
        };
        r != 0
    }
    #[inline(always)]
    fn cvt_f32_u32(u: u32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("cvt.rn.f32.u32 %0, %1;", out("=f") r, in("r") u, options(register_only)) };
        r
    }
    #[inline(always)]
    fn warp_sum(mut v: f32) -> f32 {
        let mut o = 16u32;
        while o > 0 {
            v = add(v, warp::shuffle_xor_f32_sync(FULL, v, o));
            o >>= 1;
        }
        v
    }
    /// F8E4M3 (bias 7, no infinities) to f32, exact (the reference's `e4m3f`).
    #[inline(always)]
    fn e4m3f(b: u32) -> f32 {
        let s = (b & 0x80) << 24;
        let e = (b >> 3) & 0xF;
        let m = b & 7;
        if e == 0 {
            return f32::from_bits(s | mul(cvt_f32_u32(m), f32::from_bits(0x3B00_0000)).to_bits());
        }
        f32::from_bits(s | ((e + 120) << 23) | (m << 20))
    }
    /// Four K/V values at element `e` of a BF16 or F8E4M3 cache (the reference's `kv4`).
    #[inline(always)]
    unsafe fn kv4(base: *const u8, e: i64, fp8: bool) -> [f32; 4] {
        if fp8 {
            let w = *(base.offset(e as isize) as *const u32);
            return [e4m3f(w & 0xFF), e4m3f((w >> 8) & 0xFF), e4m3f((w >> 16) & 0xFF), e4m3f(w >> 24)];
        }
        let p = (base as *const u16).offset(e as isize);
        [
            f32::from_bits((*p as u32) << 16),
            f32::from_bits((*p.add(1) as u32) << 16),
            f32::from_bits((*p.add(2) as u32) << 16),
            f32::from_bits((*p.add(3) as u32) << 16),
        ]
    }

    /// `ink_attn_split` for up to `ROWS` rows (`blockIdx.z` picks the group), `G` = 3 query heads per KV head.
    #[kernel]
    pub unsafe fn ink_attn_rows_g3(
        q: *const f32, k: *const u8, v: *const u8, kh: i64, kj: i64, vh: i64, vj: i64, table: *const f32, part: *mut f32,
        T: i32, H: i32, Hkv: i32, L: i32, ext: i32, start: i32, first_key: i32, swa: i32, n_swa: i32, scale: f32, S: i32,
        fp8: i32,
    ) {
        static mut SM: SharedArray<f32, { 4 * RG }> = SharedArray::UNINIT;
        static mut SS: SharedArray<f32, { 4 * RG }> = SharedArray::UNINIT;
        static mut SA: SharedArray<f32, { 4 * RG * 128 }> = SharedArray::UNINIT;
        let sm = SharedArray::as_raw_mut_ptr(&raw mut SM);
        let ss = SharedArray::as_raw_mut_ptr(&raw mut SS);
        let sa = SharedArray::as_raw_mut_ptr(&raw mut SA);
        let _ = Hkv;
        let hk = thread::blockIdx_x() as i32;
        let sp = thread::blockIdx_y() as i32;
        let r0 = thread::blockIdx_z() as i32 * ROWS as i32;
        let tid = thread::threadIdx_x() as i32;
        let lane = tid & 31;
        let warp_id = tid >> 5;
        let chunk = (L + S - 1) / S;
        let j0 = sp * chunk;
        let j1 = if j0 + chunk < L { j0 + chunk } else { L };
        let fp8 = fp8 != 0;

        let mut live = [false; ROWS];
        let mut p = [0i32; ROWS];
        let mut qv = [[0f32; 4]; RG];
        let mut tb = [core::ptr::null::<f32>(); RG];
        let mut m = [0f32; RG];
        let mut s = [0f32; RG];
        let mut a = [[0f32; 4]; RG];
        let mut i = 0usize;
        while i < ROWS {
            cuda_device::thread::__unroll_config::<0>();
            let ti = r0 + i as i32;
            live[i] = ti < T;
            p[i] = start + ti;
            let mut g = 0usize;
            while g < G {
                cuda_device::thread::__unroll_config::<0>();
                let x = i * G + g;
                if live[i] {
                    let h = hk * G as i32 + g as i32;
                    let qp = q.offset(((ti as i64 * H as i64 + h as i64) * 128 + lane as i64 * 4) as isize);
                    qv[x] = [*qp, *qp.add(1), *qp.add(2), *qp.add(3)];
                    tb[x] = table.offset(((ti as i64 * H as i64 + h as i64) * (ext as i64 + 1)) as isize);
                }
                m[x] = f32::from_bits(0xFF7F_FFFF);
                s[x] = 0.0;
                a[x] = [0.0; 4];
                g += 1;
            }
            i += 1;
        }

        let mut j = j0 + warp_id;
        while j < j1 {
            let kp = first_key + j;
            let mut ok = [false; ROWS];
            let mut any = false;
            let mut i = 0usize;
            while i < ROWS {
                cuda_device::thread::__unroll_config::<0>();
                ok[i] = live[i] & !(kp > p[i] || (swa != 0 && p[i] - kp >= n_swa));
                any |= ok[i];
                i += 1;
            }
            if any {
                let kf = kv4(k, hk as i64 * kh + j as i64 * kj + lane as i64 * 4, fp8);
                let vf = kv4(v, hk as i64 * vh + j as i64 * vj + lane as i64 * 4, fp8);
                let mut i = 0usize;
                while i < ROWS {
                    cuda_device::thread::__unroll_config::<0>();
                    if ok[i] {
                        let dist = p[i] - kp;
                        let idx = if dist < ext { dist } else { ext };
                        let mut g = 0usize;
                        while g < G {
                            cuda_device::thread::__unroll_config::<0>();
                            let x = i * G + g;
                            let mut dot = mul(qv[x][1], kf[1]);
                            dot = fma(qv[x][0], kf[0], dot);
                            dot = fma(qv[x][2], kf[2], dot);
                            dot = fma(qv[x][3], kf[3], dot);
                            dot = warp_sum(dot);
                            let logit = fma(scale, dot, *tb[x].offset(idx as isize));
                            let mn = fmax(m[x], logit);
                            let c = expf(sub(m[x], mn));
                            let e = expf(sub(logit, mn));
                            s[x] = fma(c, s[x], e);
                            a[x][0] = fma(e, vf[0], mul(c, a[x][0]));
                            a[x][1] = fma(e, vf[1], mul(c, a[x][1]));
                            a[x][2] = fma(e, vf[2], mul(c, a[x][2]));
                            a[x][3] = fma(e, vf[3], mul(c, a[x][3]));
                            m[x] = mn;
                            g += 1;
                        }
                    }
                    i += 1;
                }
            }
            j += 4;
        }

        let mut x = 0usize;
        while x < RG {
            cuda_device::thread::__unroll_config::<0>();
            if lane == 0 {
                *sm.add(warp_id as usize * RG + x) = m[x];
                *ss.add(warp_id as usize * RG + x) = s[x];
            }
            let base = (warp_id as usize * RG + x) * 128 + lane as usize * 4;
            *sa.add(base) = a[x][0];
            *sa.add(base + 1) = a[x][1];
            *sa.add(base + 2) = a[x][2];
            *sa.add(base + 3) = a[x][3];
            x += 1;
        }
        thread::sync_threads();
        let d = tid as usize;
        let mut x = 0usize;
        while x < RG {
            cuda_device::thread::__unroll_config::<0>();
            let i = x / G;
            if live[i] {
                let mut big = fmax(*sm.add(x), f32::from_bits(0xFF7F_FFFF));
                big = fmax(big, *sm.add(RG + x));
                big = fmax(big, *sm.add(2 * RG + x));
                big = fmax(big, *sm.add(3 * RG + x));
                let mut s2 = 0f32;
                let mut acc = 0f32;
                let mut w = 0usize;
                while w < 4 {
                    cuda_device::thread::__unroll_config::<0>();
                    let mw = *sm.add(w * RG + x);
                    let c = if gt_floor(mw) { expf(sub(mw, big)) } else { 0.0 };
                    s2 = fma(c, *ss.add(w * RG + x), s2);
                    acc = fma(c, *sa.add((w * RG + x) * 128 + d), acc);
                    w += 1;
                }
                let ti = r0 + i as i32;
                let h = hk * G as i32 + (x % G) as i32;
                let pr = part.offset((((ti as i64 * H as i64 + h as i64) * S as i64 + sp as i64) * 130) as isize);
                if d == 0 {
                    *pr = big;
                    *pr.add(1) = s2;
                }
                *pr.add(2 + d) = acc;
            }
            x += 1;
        }
    }
}

fn main() {
    std::process::exit(if gate::run() { 0 } else { 1 });
}
