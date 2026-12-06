//! titan-fused: fused decode-step kernels for titan-engine (cuda-oxide).
//!
//! `titan_moe_epilogue_f32` replaces the end of a qwen35moe MoE layer, eight launches per layer in the decode graph:
//! `bmul` (routed outputs x routing weights), `fast_sum` (over the top-k), `usigmoid` (shared-expert gate logit),
//! `bmul` (shared expert x gate), `badd` (routed + shared), `badd` (+ the attention residual). It runs the same f32
//! operations in the same order as those candle kernels:
//!   - fast_sum with block size b = next_pow2(k): thread t starts from 0.0 and adds its one element (t < k), then the
//!     shared-memory tree s = b/2, b/4, .., 1 adds slot t + s into slot t;
//!   - sigmoid as candle-unary's `sigmoid_f32` (libdevice expf split, rcp.rn);
//!   - every mul / add `.rn` (candle-kernels are built without fast-math, and separate kernels never contract).
//! mistral.rs embeds titan_fused.ptx (mistralrs-core/src/models/titan_fused_oxide.ptx) and checks it against the
//! unfused ops on live data with TITAN_FUSED_CHECK=1 (graphs off).
#![allow(non_snake_case, clippy::missing_safety_doc, dead_code)]

use cuda_device::{convert, float, kernel, ptx_asm, thread, warp, SharedArray};
use cuda_host::cuda_module;

#[cuda_module]
pub mod kernels {
    use super::*;

    pub const KMAX: usize = 16;

    #[inline(always)]
    fn cvt_sat_f32(x: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("cvt.sat.f32.f32 %0, %1;", out("=f") r, in("f") x, options(register_only)); }
        r
    }

    /// candle-unary's libdevice `expf` split before its final multiply: expf(x) = e * s.
    #[inline(always)]
    fn expf_parts(x: f32) -> (f32, f32) {
        let t = cvt_sat_f32(float::fma_rn_f32(x, f32::from_bits(0x3BBB989D), 0.5));
        let j = float::fma_rm_f32(t, f32::from_bits(0x437C0000), f32::from_bits(0x4B400001));
        let k = float::add_rn_f32(j, f32::from_bits(0xCB40007F));
        let r = float::fma_rn_f32(x, f32::from_bits(0x3FB8AA3B), -k);
        let r = float::fma_rn_f32(x, f32::from_bits(0x32A57060), r);
        let s = f32::from_bits(j.to_bits() << 23);
        (float::ex2_approx_ftz_f32(r), s)
    }

    /// candle-unary `sigmoid_f32`.
    #[inline(always)]
    fn sigmoid_f32(x: f32) -> f32 {
        let (e, s) = expf_parts(-x);
        float::rcp_rn_f32(float::fma_rn_f32(e, s, 1.0))
    }

    #[inline(always)]
    fn max_f32(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("max.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)); }
        r
    }
    #[inline(always)]
    fn min_f32(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("min.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)); }
        r
    }

    /// `x` rounded to the nearest integer, ties to even (`cvt.rni`, as `f32::round_ties_even`).
    #[inline(always)]
    fn rint_f32(x: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("cvt.rni.f32.f32 %0, %1;", out("=f") r, in("f") x, options(register_only)); }
        r
    }

    /// e^x from IEEE operations only (no MUFU approximations), so the CPU twin (`titan_cpu::exp_portable`) computes the
    /// same bits: n = rint(x log2 e), r = x - n ln2 (two fma), Taylor to r^7 by Horner fma, times 2^n. x clamped to
    /// [-87, 88] (2^n stays a normal number).
    #[inline(always)]
    pub fn exp_portable(x: f32) -> f32 {
        let x = min_f32(max_f32(x, -87.0), 88.0);
        let n = rint_f32(float::mul_rn_f32(x, f32::from_bits(0x3fb8aa3b)));
        let r = float::fma_rn_f32(-n, f32::from_bits(0x3f317200), x);
        let r = float::fma_rn_f32(-n, f32::from_bits(0x35bfbe8e), r);
        let mut p = f32::from_bits(0x39500d01); // 1/5040
        p = float::fma_rn_f32(p, r, f32::from_bits(0x3ab60b61)); // 1/720
        p = float::fma_rn_f32(p, r, f32::from_bits(0x3c088889)); // 1/120
        p = float::fma_rn_f32(p, r, f32::from_bits(0x3d2aaaab)); // 1/24
        p = float::fma_rn_f32(p, r, f32::from_bits(0x3e2aaaab)); // 1/6
        p = float::fma_rn_f32(p, r, 0.5);
        p = float::fma_rn_f32(p, r, 1.0);
        p = float::fma_rn_f32(p, r, 1.0);
        let s = f32::from_bits((((n as i32) + 127) as u32) << 23);
        float::mul_rn_f32(p, s)
    }

    /// SwiGLU of the tiered experts: out[i] = (g / (1 + e^-g)) * u, IEEE ops and `exp_portable`, bit-identical to the
    /// CPU twin's `titan_cpu::silu_mul`. grid ceil(n / 256), block 256.
    #[kernel]
    pub unsafe fn titan_swiglu_f32(g: *const f32, u: *const f32, out: *mut f32, n: u32) {
        let i = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if i >= n {
            return;
        }
        let x = *g.add(i as usize);
        let e = exp_portable(-x);
        let s = float::div_rn_f32(x, float::add_rn_f32(1.0, e));
        *out.add(i as usize) = float::mul_rn_f32(s, *u.add(i as usize));
    }

    /// candle-reduce's `warp_sum`: shfl.bfly 16, 8, 4, 2, 1, add.rn.
    #[inline(always)]
    fn warp_sum(mut x: f32) -> f32 {
        let mut m = 16;
        while m > 0 {
            x = float::add_rn_f32(x, warp::shuffle_xor_f32_sync(0xffff_ffff, x, m));
            m >>= 1;
        }
        x
    }

    /// Residual add + RMSNorm of the decode trunk in one pass: s = f32(y) + r (badd_f32's add.f32), written to `sum`;
    /// RMSNorm of s with candle-reduce `rmsnorm_f32`'s exact order (thread partials by fma.rn over a stride of
    /// `block_size`, warp_sum, the 32 warp sums through shared memory and warp_sum again when block_size > 32,
    /// div.rn by ncols, rsqrt.approx(mean + eps), out = (scale * s) * alpha with mul.rn) written to `out`, and its
    /// cvt.rn bf16 narrowing to `outb` (the matvec input, `narrow_matvec`). One launch for cast_bf16_f32 (y), badd_f32,
    /// rmsnorm_f32 and cast_f32_bf16. grid = rows, block = block_size (candle: 1024 for ncols >= 1024, else 32).
    #[inline(always)]
    unsafe fn add_rmsnorm<L: Fn(isize) -> f32>(
        ly: L, r: *const f32, alpha: *const f32, sum: *mut f32, out: *mut f32, outb: *mut u16, ncols: i32, block_size: i32, eps: f32,
    ) {
        static mut S_SUM: SharedArray<f32, 32> = SharedArray::UNINIT;
        let row = thread::blockIdx_x() as i32;
        let tid = thread::threadIdx_x() as i32;
        let base = row.wrapping_mul(ncols);
        let mut tmp = 0.0f32;
        let mut col = tid;
        while col < ncols {
            let i = base.wrapping_add(col) as isize;
            let x = ly(i) + *r.offset(i);
            *sum.offset(i) = x;
            tmp = float::fma_rn_f32(x, x, tmp);
            col = col.wrapping_add(block_size);
        }
        tmp = warp_sum(tmp);
        if block_size > 32 {
            let s_sum = SharedArray::as_raw_mut_ptr(&raw mut S_SUM);
            let warp_id = thread::threadIdx_x() / 32;
            let lane_id = thread::threadIdx_x() % 32;
            if lane_id == 0 {
                *s_sum.add(warp_id as usize) = tmp;
            }
            thread::sync_threads();
            tmp = *s_sum.add(lane_id as usize);
            tmp = warp_sum(tmp);
        }
        let mean = float::div_rn_f32(tmp, ncols as f32);
        let scale = float::rsqrt_approx_f32(float::add_rn_f32(mean, eps));
        let mut col = tid;
        while col < ncols {
            let i = base.wrapping_add(col) as isize;
            let x = ly(i) + *r.offset(i);
            let v = float::mul_rn_f32(float::mul_rn_f32(scale, x), *alpha.offset(col as isize));
            *out.offset(i) = v;
            if !outb.is_null() {
                let b: u16;
                ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") b, in("f") v, options(register_only));
                *outb.offset(i) = b;
            }
            col = col.wrapping_add(block_size);
        }
    }

    /// `add_rmsnorm` with a bf16 `y` (a narrowed projection's output, widened exactly).
    #[kernel]
    pub unsafe fn titan_add_rmsnorm_bf16y(
        y: *const u16, r: *const f32, alpha: *const f32, sum: *mut f32, out: *mut f32, outb: *mut u16, ncols: i32, block_size: i32, eps: f32,
    ) {
        add_rmsnorm(|i| f32::from_bits((*y.offset(i) as u32) << 16), r, alpha, sum, out, outb, ncols, block_size, eps)
    }

    /// `add_rmsnorm` with an f32 `y`.
    #[kernel]
    pub unsafe fn titan_add_rmsnorm_f32y(
        y: *const f32, r: *const f32, alpha: *const f32, sum: *mut f32, out: *mut f32, outb: *mut u16, ncols: i32, block_size: i32, eps: f32,
    ) {
        add_rmsnorm(|i| *y.offset(i), r, alpha, sum, out, outb, ncols, block_size, eps)
    }

    /// GDN prefill causal conv + SiLU, token-major: `x` `[B, S, C]` (strides in elements, any layout), `weight`
    /// `[C, K]`, `state` `[B, C, K]` (the previous chunk's last K inputs), output `[B, S, C]` contiguous and the new
    /// state `[B, C, K]`. Window position `p < 0` reads `state[K + p]` when `carry`, else 0 (the zero-padded full
    /// conv). Per element the same instructions as the mistralrs-core-cuda port of `causal_conv1d_full_kernel`
    /// (`acc = fma.rn.ftz(x, w, acc)` over the window in order, `silu_rcp`, cvt to the 16-bit type), so a chunk gives
    /// the bits of the transpose + conv + transpose (+ cat of the carried rows) it replaces.
    /// grid (ceil(C / 256), S, B), block 256; the pos == 0 threads also write the new state.
    #[inline(always)]
    unsafe fn conv_full_tm<const BF: bool>(
        x: *const u16, sxb: i64, sxs: i64, sxc: i64, weight: *const u16, state: *const u16, carry: i32,
        out: *mut u16, state_out: *mut u16, nb: i32, nc: i32, ns: i32, k: i32,
    ) {
        let ch = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as i32;
        let pos = thread::blockIdx_y() as i32;
        let b = thread::blockIdx_z() as i32;
        if ch >= nc || pos >= ns || b >= nb {
            return;
        }
        let tof = |v: u16| -> f32 {
            if BF { f32::from_bits((v as u32) << 16) } else { convert::cvt_f32_f16x2_lo(v as u32) }
        };
        let to16 = |v: f32| -> u16 {
            if BF { convert::cvt_bf16x2_f32(v, 0.0) as u16 } else { convert::cvt_f16x2_f32(v, 0.0) as u16 }
        };
        let xb = x.offset((b as i64 * sxb + ch as i64 * sxc) as isize);
        let st = state.offset((((b as i64) * nc as i64 + ch as i64) * k as i64) as isize);
        let w = weight.offset((ch as i64 * k as i64) as isize);
        let mut acc = 0f32;
        let mut i = 0;
        while i < k {
            let src = pos - (k - 1) + i;
            let xv = if src >= 0 {
                tof(*xb.offset((src as i64 * sxs) as isize))
            } else if carry != 0 {
                tof(*st.offset((k + src) as isize))
            } else {
                0.0
            };
            acc = float::fma_rn_ftz_f32(xv, tof(*w.offset(i as isize)), acc);
            i += 1;
        }
        const LOG2E: f32 = f32::from_bits(0x3fb8aa3b);
        let e = float::ex2_approx_ftz_f32(float::mul_rn_ftz_f32(acc, -LOG2E));
        let r = float::mul_rn_ftz_f32(acc, float::rcp_approx_ftz_f32(float::add_rn_ftz_f32(e, 1.0)));
        *out.offset((((b as i64 * ns as i64) + pos as i64) * nc as i64 + ch as i64) as isize) = to16(r);
        if pos == 0 {
            // the last K inputs (the carried state ahead of a short chunk, else zeros), as save_conv_state keeps them
            let so = state_out.offset((((b as i64) * nc as i64 + ch as i64) * k as i64) as isize);
            let mut j = 0;
            while j < k {
                let src = ns - k + j;
                *so.offset(j as isize) = if src >= 0 {
                    *xb.offset((src as i64 * sxs) as isize)
                } else if carry != 0 {
                    *st.offset((k + src) as isize)
                } else {
                    0
                };
                j += 1;
            }
        }
    }
    #[kernel]
    pub unsafe fn titan_conv1d_full_tm_bf16(
        x: *const u16, sxb: i64, sxs: i64, sxc: i64, weight: *const u16, state: *const u16, carry: i32,
        out: *mut u16, state_out: *mut u16, nb: i32, nc: i32, ns: i32, k: i32,
    ) {
        conv_full_tm::<true>(x, sxb, sxs, sxc, weight, state, carry, out, state_out, nb, nc, ns, k)
    }
    #[kernel]
    pub unsafe fn titan_conv1d_full_tm_f16(
        x: *const u16, sxb: i64, sxs: i64, sxc: i64, weight: *const u16, state: *const u16, carry: i32,
        out: *mut u16, state_out: *mut u16, nb: i32, nc: i32, ns: i32, k: i32,
    ) {
        conv_full_tm::<false>(x, sxb, sxs, sxc, weight, state, carry, out, state_out, nb, nc, ns, k)
    }

    /// Dense SwiGLU of a decode step, bf16 in and out: out[i] = bf16(mulf(silu(g[i]), u[i])) with g, u widened exactly.
    /// One launch for what was cast_bf16_f32 (g), cast_bf16_f32 (u), fused_glu4_f32k / fused_glu_f32k (silu, act 0)
    /// and cast_f32_bf16 (the narrowing before the down projection), with the same instructions: silu(x) =
    /// x * rcp.approx.ftz(ex2.approx.ftz(x * -log2e) + 1) (mul/add .rn.ftz), the product mul.rn.ftz, cvt.rn.bf16.f32.
    /// grid ceil(n / 256), block 256.
    #[kernel]
    pub unsafe fn titan_glu_silu_bf16(g: *const u16, u: *const u16, out: *mut u16, n: u32) {
        let i = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if i >= n {
            return;
        }
        let gf = f32::from_bits((*g.add(i as usize) as u32) << 16);
        let uf = f32::from_bits((*u.add(i as usize) as u32) << 16);
        let e = float::ex2_approx_ftz_f32(float::mul_rn_ftz_f32(gf, f32::from_bits(0xbfb8aa3b)));
        let s = float::mul_rn_ftz_f32(gf, float::rcp_approx_ftz_f32(float::add_rn_ftz_f32(e, 1.0)));
        let h = float::mul_rn_ftz_f32(s, uf);
        let r: u16;
        ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") r, in("f") h, options(register_only));
        *out.add(i as usize) = r;
    }

    /// out[r][h] = (sum_k routed[r][k][h] * w[r][k] + shared[r][h] * sigmoid(glogit[r])) + x[r][h]
    /// grid (ceil(hidden / 256), rows), block 256; k <= 16.
    #[kernel]
    pub unsafe fn titan_moe_epilogue_f32(
        routed: *const f32, w: *const f32, shared: *const f32, glogit: *const f32, x: *const f32, out: *mut f32,
        hidden: u32, k: u32,
    ) {
        let h = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if h >= hidden {
            return;
        }
        let r = thread::blockIdx_y();
        let (hd, kk) = (hidden as usize, k as usize);
        let base = r as usize * kk * hd + h as usize;
        // fast_sum's slots: block size next_pow2(k), slot t = 0.0 + element t (t < k), else 0.0
        let mut b = 1usize;
        while b < kk {
            b *= 2;
        }
        let mut s = [0f32; KMAX];
        let mut t = 0usize;
        while t < kk {
            let p = float::mul_rn_f32(*routed.add(base + t * hd), *w.add(r as usize * kk + t));
            s[t] = float::add_rn_f32(0.0, p);
            t += 1;
        }
        let mut step = b / 2;
        while step > 0 {
            let mut i = 0usize;
            while i < step {
                s[i] = float::add_rn_f32(s[i], s[i + step]);
                i += 1;
            }
            step /= 2;
        }
        let o = r as usize * hd + h as usize;
        // null shared: the routed sum alone; null x: no residual
        let mut c = s[0];
        if !shared.is_null() {
            let g = sigmoid_f32(*glogit.add(r as usize));
            c = float::add_rn_f32(c, float::mul_rn_f32(*shared.add(o), g));
        }
        if !x.is_null() {
            c = float::add_rn_f32(c, *x.add(o));
        }
        *out.add(o) = c;
    }

    /// candle fast_sum's shared-memory tree over the block: slot t += slot t + s for s = blockDim / 2, ..., 1.
    #[inline(always)]
    unsafe fn block_tree_sum(sh: *mut f32, tid: usize) -> f32 {
        let mut s = (thread::blockDim_x() / 2) as usize;
        while s > 0 {
            thread::sync_threads();
            if tid < s {
                *sh.add(tid) = float::add_rn_f32(*sh.add(tid), *sh.add(tid + s));
            }
            s >>= 1;
        }
        thread::sync_threads();
        *sh
    }

    #[inline(always)]
    fn sqrt_rn_f32(x: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("sqrt.rn.f32 %0, %1;", out("=f") r, in("f") x, options(register_only)); }
        r
    }

    /// qwen4exp `grouped_rms`: each `e`-wide group of x, times its `w` slice; candle's sqr, fast_sum (block of
    /// min(1024, e).next_pow2() threads), mean and eps affines (fma), sqrt.rn, rcp.rn and two mul.rn, in that order.
    /// grid = rows * hc groups, block as fast_sum.
    #[kernel]
    pub unsafe fn titan_grouped_rms_f32(x: *const f32, w: *const f32, out: *mut f32, e: u32, hc: u32, inv_e: f32, eps: f32) {
        static mut SH: SharedArray<f32, 1024> = SharedArray::UNINIT;
        let sh = SharedArray::as_raw_mut_ptr(&raw mut SH);
        let grp = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let bdim = thread::blockDim_x() as usize;
        let e = e as usize;
        let base = grp * e;
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < e {
            let v = *x.add(base + i);
            acc = float::add_rn_f32(acc, float::mul_rn_f32(v, v));
            i += bdim;
        }
        *sh.add(tid) = acc;
        let sum = block_tree_sum(sh, tid);
        let mean = float::fma_rn_f32(sum, inv_e, 0.0);
        let inv = float::rcp_rn_f32(sqrt_rn_f32(float::fma_rn_f32(mean, 1.0, eps)));
        let wb = (grp % hc as usize) * e;
        let mut i = tid;
        while i < e {
            *out.add(base + i) = float::mul_rn_f32(float::mul_rn_f32(*x.add(base + i), inv), *w.add(wb + i));
            i += bdim;
        }
    }

    /// GDN output norm with a sigmoid gate (qwen4exp `RmsNormGated::forward`, sigmoid): per `e`-wide row of bf16 `x`,
    /// candle's widen, sqr, fast_sum tree (block of min(1024, e).next_pow2() threads), mean and eps affines (fma),
    /// sqrt.rn, div.rn, times the widened bf16 weight, times sigmoid(widened z) (mul.rn), narrowed by cvt.rn. grid = rows.
    #[kernel]
    pub unsafe fn titan_gdn_norm_sigmoid_bf16(x: *const u16, z: *const u16, w: *const u16, out: *mut u16, e: u32, inv_e: f32, eps: f32) {
        static mut SH: SharedArray<f32, 1024> = SharedArray::UNINIT;
        let sh = SharedArray::as_raw_mut_ptr(&raw mut SH);
        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let bdim = thread::blockDim_x() as usize;
        let e = e as usize;
        let base = row * e;
        let wide = |v: u16| f32::from_bits((v as u32) << 16);
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < e {
            let v = wide(*x.add(base + i));
            acc = float::add_rn_f32(acc, float::mul_rn_f32(v, v));
            i += bdim;
        }
        *sh.add(tid) = acc;
        let sum = block_tree_sum(sh, tid);
        let mean = float::fma_rn_f32(sum, inv_e, 0.0);
        let sd = sqrt_rn_f32(float::fma_rn_f32(mean, 1.0, eps));
        let mut i = tid;
        while i < e {
            let v = float::div_rn_f32(wide(*x.add(base + i)), sd);
            let v = float::mul_rn_f32(float::mul_rn_f32(v, wide(*w.add(i))), sigmoid_f32(wide(*z.add(base + i))));
            let b: u16;
            ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") b, in("f") v, options(register_only));
            *out.add(base + i) = b;
            i += bdim;
        }
    }

    /// qwen4exp `HcMix::mix` gates from `li` `(rows, rank + hc)` (hc 0 without inject): lo = silu(li[.., :rank] / hc) and
    /// inject = sigmoid(li[.., rank:] / hc) * 2 (affines as fma, candle-unary silu / sigmoid). grid ceil(rows * (rank + hc) / 256).
    #[kernel]
    pub unsafe fn titan_hc_gates_f32(li: *const f32, lo: *mut f32, inject: *mut f32, rows: u32, rank: u32, hc: u32, inv_hc: f32) {
        let i = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let w = (rank + hc) as usize;
        if i >= rows as usize * w {
            return;
        }
        let (r, c) = (i / w, i % w);
        let v = float::fma_rn_f32(*li.add(i), inv_hc, 0.0);
        if c < rank as usize {
            let (ex, s) = expf_parts(-v);
            *lo.add(r * rank as usize + c) = float::div_rn_f32(v, float::fma_rn_f32(ex, s, 1.0));
        } else if !inject.is_null() {
            *inject.add(r * hc as usize + c - rank as usize) = float::fma_rn_f32(sigmoid_f32(v), 2.0, 0.0);
        }
    }

    /// qwen4exp mixed input: out[r, j] = mean over the hc streams g of xn[r, g, j] * sigmoid(glogit[r, g, j]); the
    /// streams summed as fast_sum's tree (power-of-two hc <= 32), then the 1 / hc affine. grid ceil(rows * e / 256).
    #[kernel]
    pub unsafe fn titan_hc_mix_f32(xn: *const f32, glogit: *const f32, out: *mut f32, rows: u32, e: u32, hc: u32, inv_hc: f32) {
        let i = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let e = e as usize;
        if i >= rows as usize * e {
            return;
        }
        let (r, j) = (i / e, i % e);
        let hc = hc as usize;
        let mut p = [0f32; 32];
        let mut g = 0usize;
        while g < hc {
            let o = (r * hc + g) * e + j;
            p[g] = float::add_rn_f32(0.0, float::mul_rn_f32(*xn.add(o), sigmoid_f32(*glogit.add(o))));
            g += 1;
        }
        let mut step = hc / 2;
        while step > 0 {
            let mut t = 0usize;
            while t < step {
                p[t] = float::add_rn_f32(p[t], p[t + step]);
                t += 1;
            }
            step /= 2;
        }
        *out.add(i) = float::fma_rn_f32(p[0], inv_hc, 0.0);
    }

    /// qwen4exp `hc_combine`: y[r, g, j] = x[r, g, j] + o[r, j] * w[r, g] (mul.rn, add.rn); `o` f32, or bf16 when
    /// `o_bf16` (widened exactly). grid ceil(rows * hc * e / 256).
    #[kernel]
    pub unsafe fn titan_hc_combine_f32(x: *const f32, o: *const f32, ob: *const u16, w: *const f32, y: *mut f32, rows: u32, e: u32, hc: u32) {
        let i = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let (e, hc) = (e as usize, hc as usize);
        if i >= rows as usize * hc * e {
            return;
        }
        let (r, g, j) = (i / (hc * e), i / e % hc, i % e);
        let ov = if ob.is_null() { *o.add(r * e + j) } else { f32::from_bits((*ob.add(r * e + j) as u32) << 16) };
        *y.add(i) = float::add_rn_f32(*x.add(i), float::mul_rn_f32(ov, *w.add(r * hc + g)));
    }

    /// Four f32 at a 16-byte aligned `p` in one read-only load.
    #[inline(always)]
    unsafe fn ld_f32x4(p: *const f32) -> [f32; 4] {
        let (a, b, c, d): (f32, f32, f32, f32);
        ptx_asm!("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];", out("=f") a, out("=f") b, out("=f") c, out("=f") d, in("l") p as u64);
        [a, b, c, d]
    }

    const Q8_0_BYTES: usize = 34;
    const Q8_0_BLOCK: usize = 32;
    /// Values a thread takes per step (two u16 loads; a block's quants are only 2-byte aligned).
    const MV_VEC: usize = 4;

    /// y[r, o] = sum_k w[o, k] * x[r, k] for a Q8_0 `w` `(n, k)` and `rows` <= R f32 rows of `x`: the f32 products of
    /// the dequantized weights (no activation quantization). Each output's K is split over `tpr` threads (power of
    /// two, 32..=256) in groups of MV_VEC values: thread j takes groups j, j + tpr, .. (fma per row), then a warp
    /// butterfly and the warps' sums in order, so the result does not depend on the launch. block 256 = 256 / tpr
    /// outputs, grid ceil(n / that).
    #[inline(always)]
    unsafe fn q8_0_matvec<const R: usize>(w: *const u8, x: *const f32, y: *mut f32, n: u32, k: u32, rows: u32, tpr: u32) {
        static mut SH: SharedArray<f32, 64> = SharedArray::UNINIT;
        let sh = SharedArray::as_raw_mut_ptr(&raw mut SH);
        let tid = thread::threadIdx_x() as usize;
        let tpr = tpr as usize;
        let (sub, local) = (tid % tpr, tid / tpr);
        let per_block = thread::blockDim_x() as usize / tpr;
        let out = thread::blockIdx_x() as usize * per_block + local;
        let (n, k, rows) = (n as usize, k as usize, rows as usize);
        let mut acc = [0f32; R];
        if out < n {
            let rb = w.add(out * (k / Q8_0_BLOCK) * Q8_0_BYTES);
            let groups = k / MV_VEC;
            let mut g = sub;
            while g < groups {
                let e = g * MV_VEC;
                let blk = rb.add((e / Q8_0_BLOCK) * Q8_0_BYTES);
                let dbits = *(blk as *const u16);
                let d: f32;
                ptx_asm!("cvt.f32.f16 %0, %1;", out("=f") d, in("h") dbits, options(register_only));
                let qp = blk.add(2 + e % Q8_0_BLOCK) as *const u16;
                let (lo, hi) = (*qp, *qp.add(1));
                let q = [(lo & 0xff) as u8 as i8, (lo >> 8) as u8 as i8, (hi & 0xff) as u8 as i8, (hi >> 8) as u8 as i8];
                // a row's MV_VEC values as one 16-byte load (x is 16-byte aligned, e a multiple of 4)
                let mut xv = [[0f32; MV_VEC]; R];
                let mut r = 0usize;
                while r < R {
                    thread::__unroll_config(0);
                    if r < rows {
                        xv[r] = ld_f32x4(x.add(r * k + e));
                    }
                    r += 1;
                }
                let mut v = 0usize;
                while v < MV_VEC {
                    thread::__unroll_config(0);
                    let wv = float::mul_rn_f32(d, q[v] as f32);
                    let mut r = 0usize;
                    while r < R {
                        thread::__unroll_config(0);
                        if r < rows {
                            acc[r] = float::fma_rn_f32(wv, xv[r][v], acc[r]);
                        }
                        r += 1;
                    }
                    v += 1;
                }
                g += tpr;
            }
        }
        let (warp, lane) = (tid / 32, tid % 32);
        let wpr = tpr / 32;
        let mut r = 0usize;
        while r < R {
            let s = warp_sum(acc[r]);
            if wpr > 1 {
                if lane == 0 {
                    *sh.add(warp) = s;
                }
                thread::sync_threads();
                if sub == 0 && out < n && r < rows {
                    let mut t = *sh.add(warp);
                    let mut i = 1usize;
                    while i < wpr {
                        t = float::add_rn_f32(t, *sh.add(warp + i));
                        i += 1;
                    }
                    *y.add(r * n + out) = t;
                }
                thread::sync_threads();
            } else if sub == 0 && out < n && r < rows {
                *y.add(r * n + out) = s;
            }
            r += 1;
        }
    }

    #[kernel]
    pub unsafe fn titan_q8_0_matvec_r1(w: *const u8, x: *const f32, y: *mut f32, n: u32, k: u32, rows: u32, tpr: u32) {
        q8_0_matvec::<1>(w, x, y, n, k, rows, tpr)
    }
    #[kernel]
    pub unsafe fn titan_q8_0_matvec_r2(w: *const u8, x: *const f32, y: *mut f32, n: u32, k: u32, rows: u32, tpr: u32) {
        q8_0_matvec::<2>(w, x, y, n, k, rows, tpr)
    }
    #[kernel]
    pub unsafe fn titan_q8_0_matvec_r4(w: *const u8, x: *const f32, y: *mut f32, n: u32, k: u32, rows: u32, tpr: u32) {
        q8_0_matvec::<4>(w, x, y, n, k, rows, tpr)
    }
    #[kernel]
    pub unsafe fn titan_q8_0_matvec_r8(w: *const u8, x: *const f32, y: *mut f32, n: u32, k: u32, rows: u32, tpr: u32) {
        q8_0_matvec::<8>(w, x, y, n, k, rows, tpr)
    }

    /// Descending-order key: a larger float gives a smaller key (sign-flip ordering, inverted).
    #[inline(always)]
    fn desc_key(x: f32) -> u32 {
        let b = x.to_bits();
        !(if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 })
    }

    #[inline(always)]
    fn desc_value(d: u32) -> f32 {
        let a = !d;
        f32::from_bits(if a & 0x8000_0000 != 0 { a & 0x7FFF_FFFF } else { !a })
    }

    /// QSA selection threshold: out[row] = the row's element at descending rank min((pos + row + 1) / ratio, top)
    /// .max(1) - 1, the value a full descending sort puts there. Radix select over 8-bit digits of `desc_key`: per
    /// digit a shared histogram of the keys still matching the prefix, then thread 0 walks the bins to the rank.
    /// grid = rows, block = 256 (one thread per bin).
    #[kernel]
    pub unsafe fn titan_kth_desc_f32(scores: *const f32, out: *mut f32, n: u32, pos: u32, ratio: u32, top: u32) {
        static mut HIST: SharedArray<u32, 256> = SharedArray::UNINIT;
        static mut STATE: SharedArray<u32, 2> = SharedArray::UNINIT;
        let hist = SharedArray::as_raw_mut_ptr(&raw mut HIST);
        let state = SharedArray::as_raw_mut_ptr(&raw mut STATE);
        let row = thread::blockIdx_x();
        let tid = thread::threadIdx_x() as usize;
        let bdim = thread::blockDim_x() as usize;
        let base = scores.add(row as usize * n as usize);
        let see = (pos + row + 1) / ratio;
        let rank = (if see < top { see } else { top }).max(1) - 1;
        if tid == 0 {
            *state = 0;
            *state.add(1) = rank;
        }
        let mut mask = 0u32;
        let mut shift = 24u32;
        loop {
            *hist.add(tid) = 0;
            thread::sync_threads();
            let prefix = *state;
            let mut i = tid;
            while i < n as usize {
                let d = desc_key(*base.add(i));
                if d & mask == prefix {
                    let sa = cuda_device::shared::cvta_generic_to_shared_u32(hist.add(((d >> shift) & 0xFF) as usize) as *const u8);
                    ptx_asm!("red.shared.add.u32 [%0], 1;", in("r") sa, clobber("memory"));
                }
                i += bdim;
            }
            thread::sync_threads();
            if tid == 0 {
                let mut r = *state.add(1);
                let mut b = 0usize;
                while b < 255 && *hist.add(b) <= r {
                    r -= *hist.add(b);
                    b += 1;
                }
                *state = prefix | ((b as u32) << shift);
                *state.add(1) = r;
            }
            thread::sync_threads();
            mask |= 0xFF << shift;
            if shift == 0 {
                break;
            }
            shift -= 8;
        }
        if tid == 0 {
            *out.add(row as usize) = desc_value(*state);
        }
    }
}

fn main() {
    println!("titan-fused: kernels only (gated in titan with TITAN_FUSED_CHECK=1)");
}
