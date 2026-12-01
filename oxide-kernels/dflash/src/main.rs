//! mistral.rs v0.9.4's DFlash CUDA kernels (mistralrs-core/src/cuda/{dflash_context,dflash_selector,dynamic_conv}.cu
//! and the ranked large-vocabulary top-k of sort.cu / radix_topk.cuh) in cuda-oxide, plus (src/launch.rs) pure-Rust
//! twins of their extern "C" host launchers. Bit-identical to the nvcc build (`-O3 --use_fast_math`, sm_120a),
//! checked launcher-by-launcher by the gate in src/gate.rs against ref/libref_dflash.a.
//!
//! Fast-math arithmetic is written as the reference PTX has it (`mul.ftz` / `add.ftz` / `sub.ftz` without `.rn`,
//! `div.approx.ftz`, `rsqrt.approx.ftz`, explicit `fma.rn.ftz`), so ptxas sees the same fusion opportunities.
//!
//! Ranked top-k: the reference picks one of three programs at run time (FlashInfer's cooperative radix select, a
//! cub block radix sort, or the generic per-chunk argmax). The first two produce one well-defined answer (values
//! ordered by their IEEE bit order with -0 < +0, ties to the lower index, NaN and -inf never selected, empty slots
//! `(-inf, 0)`), computed here by a per-chunk then per-row selection on 64-bit keys; the third is ported as is.
#![allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]
#![allow(unsafe_op_in_unsafe_fn)]
mod gate;
pub mod launch;

use cuda_device::{DynamicSharedArray, SharedArray, kernel, ptx_asm, thread, warp};
use cuda_host::cuda_module;

pub use launch::{MAX_TAPS, TapPackArgs};

#[cuda_module]
mod kernels {
    use super::*;

    const FULL: u32 = 0xffff_ffff;
    /// The ordered key of -inf (`Traits<float>::neg_inf_ordered`): keys at or below it are never selected.
    const NEG_INF_ORDERED: u32 = 0x007f_ffff;

    // ------------------------------------------------------------------------------------------
    // fast-math primitives, as the reference PTX spells them

    #[inline(always)]
    pub fn mul_nr(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("mul.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn add_nr(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("add.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn sub_nr(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("sub.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn fma_rn(a: f32, b: f32, c: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("fma.rn.ftz.f32 %0, %1, %2, %3;", out("=f") r, in("f") a, in("f") b, in("f") c, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn div_approx(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("div.approx.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn rsqrt(a: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("rsqrt.approx.ftz.f32 %0, %1;", out("=f") r, in("f") a, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn cvt_f32_s32(a: i32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("cvt.rn.f32.s32 %0, %1;", out("=f") r, in("r") a, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn cvt_f32_u32(a: u32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("cvt.rn.f32.u32 %0, %1;", out("=f") r, in("r") a, options(register_only)) };
        r
    }
    /// `static_cast<uint32_t>(float)` under fast-math.
    #[inline(always)]
    pub fn cvt_u32_f32(a: f32) -> u32 {
        let r: u32;
        unsafe { ptx_asm!("cvt.rzi.ftz.u32.f32 %0, %1;", out("=r") r, in("f") a, options(register_only)) };
        r
    }
    /// `a > b` as `setp.gt.ftz.f32`.
    #[inline(always)]
    pub fn gt(a: f32, b: f32) -> bool {
        let r: u32;
        unsafe {
            ptx_asm!("{ .reg .pred p; setp.gt.ftz.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }", out("=r") r, in("f") a, in("f") b, options(register_only))
        };
        r != 0
    }
    #[inline(always)]
    pub fn bf16_f32(h: u16) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("cvt.f32.bf16 %0, %1;", out("=f") r, in("h") h, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn f32_bf16(v: f32) -> u16 {
        let r: u16;
        unsafe { ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") r, in("f") v, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn f16_f32(h: u16) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("cvt.f32.f16 %0, %1;", out("=f") r, in("h") h, options(register_only)) };
        r
    }
    #[inline(always)]
    pub fn f32_f16(v: f32) -> u16 {
        let r: u16;
        unsafe { ptx_asm!("cvt.rn.f16.f32 %0, %1;", out("=h") r, in("f") v, options(register_only)) };
        r
    }

    #[inline(always)]
    fn tid_x() -> i32 {
        thread::threadIdx_x() as i32
    }
    #[inline(always)]
    fn bid_x() -> i32 {
        thread::blockIdx_x() as i32
    }
    #[inline(always)]
    fn bid_y() -> i32 {
        thread::blockIdx_y() as i32
    }
    #[inline(always)]
    fn bdim_x() -> i32 {
        thread::blockDim_x() as i32
    }

    /// An element type: widened to f32 and narrowed back as the reference's `to_float` / `from_float` do.
    pub trait Dt: Copy {
        fn f(self) -> f32;
        fn t(v: f32) -> Self;
    }
    impl Dt for f32 {
        #[inline(always)]
        fn f(self) -> f32 {
            self
        }
        #[inline(always)]
        fn t(v: f32) -> Self {
            v
        }
    }
    #[repr(transparent)]
    #[derive(Clone, Copy)]
    pub struct Bf(pub u16);
    impl Dt for Bf {
        #[inline(always)]
        fn f(self) -> f32 {
            bf16_f32(self.0)
        }
        #[inline(always)]
        fn t(v: f32) -> Self {
            Bf(f32_bf16(v))
        }
    }
    #[repr(transparent)]
    #[derive(Clone, Copy)]
    pub struct Hf(pub u16);
    impl Dt for Hf {
        #[inline(always)]
        fn f(self) -> f32 {
            f16_f32(self.0)
        }
        #[inline(always)]
        fn t(v: f32) -> Self {
            Hf(f32_f16(v))
        }
    }

    #[inline(always)]
    unsafe fn ld<D: Dt>(p: *const D, i: i64) -> f32 {
        (*p.offset(i as isize)).f()
    }
    #[inline(always)]
    unsafe fn st<D: Dt>(p: *mut D, i: i64, v: f32) {
        *p.offset(i as isize) = D::t(v);
    }

    // ==========================================================================================
    // dflash_context.cu

    #[inline(always)]
    unsafe fn pack_taps<R: Copy>(
        args: &TapPackArgs, row_indices: *const u32, output: *mut R, taps: i32, output_rows: i32, output_width: i32, row_start: i32,
    ) {
        let tap = bid_y();
        if tap >= taps {
            return;
        }
        let width = *args.widths.get_unchecked(tap as usize);
        let index = bid_x() as i64 * bdim_x() as i64 + tid_x() as i64;
        let elements = output_rows as i64 * width as i64;
        if index >= elements {
            return;
        }
        let output_row = (index / width as i64) as i32;
        let column = (index % width as i64) as i32;
        let source_row = if row_indices.is_null() { row_start.wrapping_add(output_row) } else { *row_indices.offset(output_row as isize) as i32 };
        let input = *args.inputs.get_unchecked(tap as usize) as *const R;
        let offset = *args.offsets.get_unchecked(tap as usize);
        *output.offset((output_row as i64 * output_width as i64 + offset as i64 + column as i64) as isize) =
            *input.offset((source_row as i64 * width as i64 + column as i64) as isize);
    }

    /// `dflash_pack_taps_kernel<__half>` and `<__nv_bfloat16>` (a 16-bit copy).
    #[kernel]
    pub unsafe fn dflash_pack_taps_b16(
        args: TapPackArgs, row_indices: *const u32, output: *mut u16, taps: i32, output_rows: i32, output_width: i32, row_start: i32,
    ) {
        pack_taps::<u16>(&args, row_indices, output, taps, output_rows, output_width, row_start)
    }
    /// `dflash_pack_taps_kernel<float>` (a 32-bit copy).
    #[kernel]
    pub unsafe fn dflash_pack_taps_b32(
        args: TapPackArgs, row_indices: *const u32, output: *mut u32, taps: i32, output_rows: i32, output_width: i32, row_start: i32,
    ) {
        pack_taps::<u32>(&args, row_indices, output, taps, output_rows, output_width, row_start)
    }

    #[inline(always)]
    unsafe fn context_keys<D: Dt>(
        input: *const D, norm_weights: *const D, cos: *const D, sin: *const D, positions: *const u32, output: *mut D, heads: i32,
        rows: i32, head_dim: i32, rot_dim: i32, eps: f32,
    ) {
        static mut RED: SharedArray<f32, 1024> = SharedArray::UNINIT;
        let red = SharedArray::as_raw_mut_ptr(&raw mut RED);
        let tid = tid_x();
        let bd = bdim_x();
        let row = bid_x();
        let token = row % rows;
        let tmp = row / rows;
        let layer = tmp / heads;
        let base = row as i64 * head_dim as i64;

        let mut sum = 0f32;
        let mut column = tid;
        while column < head_dim {
            let v = ld(input, base + column as i64);
            sum = fma_rn(v, v, sum);
            column += bd;
        }
        *red.offset(tid as isize) = sum;
        thread::sync_threads();
        let mut stride = bd / 2;
        while stride > 0 {
            if tid < stride {
                let other = *red.offset((tid + stride) as isize);
                let own = *red.offset(tid as isize);
                *red.offset(tid as isize) = add_nr(other, own);
            }
            thread::sync_threads();
            stride >>= 1;
        }

        let inv_rms = rsqrt(add_nr(eps, div_approx(*red, cvt_f32_s32(head_dim))));
        let weight = norm_weights.offset((layer as i64 * head_dim as i64) as isize);
        let rope_base = *positions.offset(token as isize) as i64 * rot_dim as i64;
        let mut offset = tid;
        while offset < rot_dim {
            let xi = offset as i64;
            let yi = (rot_dim + offset) as i64;
            let nx = D::t(mul_nr(mul_nr(inv_rms, ld(input, base + xi)), ld(weight, xi)));
            let ny = D::t(mul_nr(mul_nr(inv_rms, ld(input, base + yi)), ld(weight, yi)));
            let x = nx.f();
            let y = ny.f();
            let c = ld(cos, rope_base + offset as i64);
            let s = ld(sin, rope_base + offset as i64);
            st(output, base + xi, sub_nr(mul_nr(x, c), mul_nr(y, s)));
            st(output, base + yi, fma_rn(y, c, mul_nr(x, s)));
            offset += bd;
        }
        let mut column = rot_dim * 2 + tid;
        while column < head_dim {
            let v = mul_nr(mul_nr(inv_rms, ld(input, base + column as i64)), ld(weight, column as i64));
            st(output, base + column as i64, v);
            column += bd;
        }
    }

    #[kernel]
    pub unsafe fn dflash_context_keys_f32(
        input: *const f32, norm_weights: *const f32, cos: *const f32, sin: *const f32, positions: *const u32, output: *mut f32,
        heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32,
    ) {
        context_keys::<f32>(input, norm_weights, cos, sin, positions, output, heads, rows, head_dim, rot_dim, eps)
    }
    #[kernel]
    pub unsafe fn dflash_context_keys_bf16(
        input: *const Bf, norm_weights: *const Bf, cos: *const Bf, sin: *const Bf, positions: *const u32, output: *mut Bf,
        heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32,
    ) {
        context_keys::<Bf>(input, norm_weights, cos, sin, positions, output, heads, rows, head_dim, rot_dim, eps)
    }
    #[kernel]
    pub unsafe fn dflash_context_keys_f16(
        input: *const Hf, norm_weights: *const Hf, cos: *const Hf, sin: *const Hf, positions: *const u32, output: *mut Hf,
        heads: i32, rows: i32, head_dim: i32, rot_dim: i32, eps: f32,
    ) {
        context_keys::<Hf>(input, norm_weights, cos, sin, positions, output, heads, rows, head_dim, rot_dim, eps)
    }

    // ==========================================================================================
    // dynamic_conv.cu

    /// `dynamic_conv_kernel<T, KS>`: KS 2, or 0 for a runtime kernel size up to 8.
    #[inline(always)]
    unsafe fn dynamic_conv<D: Dt, const KS: usize>(
        hidden: *const D, dynamic: *const D, base: *const D, output: *mut D, batch: i32, sequence_length: i32, hidden_size: i32,
        group_size: i32, kernel_size: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64,
    ) {
        let index = bid_x() as i64 * bdim_x() as i64 + tid_x() as i64;
        let elements = batch as i64 * sequence_length as i64 * hidden_size as i64;
        if index >= elements {
            return;
        }
        let channel = (index % hidden_size as i64) as i32;
        let row = index / hidden_size as i64;
        let position = (row % sequence_length as i64) as i32;
        let batch_index = (row / sequence_length as i64) as i32;
        let group = channel / group_size;
        let taps = if KS == 0 { kernel_size } else { KS as i32 };
        let bound: usize = if KS == 0 { 8 } else { KS };
        let mut result = 0f32;
        let mut o = 0usize;
        while o < bound {
            let offset = o as i32;
            o += 1;
            if offset >= taps || offset > position {
                continue;
            }
            let hi = batch_index as i64 * hsb + (position - offset) as i64 * hss + channel as i64 * hsh;
            let di = batch_index as i64 * dsb + position as i64 * dss + offset as i64 * dsk + group as i64 * dsg;
            let bi = offset as i64 * bsk + channel as i64 * bsh;
            let value = ld(hidden, hi);
            let weight = add_nr(ld(base, bi), ld(dynamic, di));
            result = fma_rn(value, weight, result);
        }
        st(output, index, result);
    }

    #[kernel]
    pub unsafe fn dynamic_conv_f32_k2(
        hidden: *const f32, dynamic: *const f32, base: *const f32, output: *mut f32, batch: i32, sequence_length: i32, hidden_size: i32,
        group_size: i32, kernel_size: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64,
    ) {
        dynamic_conv::<f32, 2>(hidden, dynamic, base, output, batch, sequence_length, hidden_size, group_size, kernel_size, hsb, hss, hsh, dsb, dss, dsk, dsg, bsk, bsh)
    }
    #[kernel]
    pub unsafe fn dynamic_conv_f32_k0(
        hidden: *const f32, dynamic: *const f32, base: *const f32, output: *mut f32, batch: i32, sequence_length: i32, hidden_size: i32,
        group_size: i32, kernel_size: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64,
    ) {
        dynamic_conv::<f32, 0>(hidden, dynamic, base, output, batch, sequence_length, hidden_size, group_size, kernel_size, hsb, hss, hsh, dsb, dss, dsk, dsg, bsk, bsh)
    }
    #[kernel]
    pub unsafe fn dynamic_conv_bf16_k2(
        hidden: *const Bf, dynamic: *const Bf, base: *const Bf, output: *mut Bf, batch: i32, sequence_length: i32, hidden_size: i32,
        group_size: i32, kernel_size: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64,
    ) {
        dynamic_conv::<Bf, 2>(hidden, dynamic, base, output, batch, sequence_length, hidden_size, group_size, kernel_size, hsb, hss, hsh, dsb, dss, dsk, dsg, bsk, bsh)
    }
    #[kernel]
    pub unsafe fn dynamic_conv_bf16_k0(
        hidden: *const Bf, dynamic: *const Bf, base: *const Bf, output: *mut Bf, batch: i32, sequence_length: i32, hidden_size: i32,
        group_size: i32, kernel_size: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64,
    ) {
        dynamic_conv::<Bf, 0>(hidden, dynamic, base, output, batch, sequence_length, hidden_size, group_size, kernel_size, hsb, hss, hsh, dsb, dss, dsk, dsg, bsk, bsh)
    }
    #[kernel]
    pub unsafe fn dynamic_conv_f16_k2(
        hidden: *const Hf, dynamic: *const Hf, base: *const Hf, output: *mut Hf, batch: i32, sequence_length: i32, hidden_size: i32,
        group_size: i32, kernel_size: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64,
    ) {
        dynamic_conv::<Hf, 2>(hidden, dynamic, base, output, batch, sequence_length, hidden_size, group_size, kernel_size, hsb, hss, hsh, dsb, dss, dsk, dsg, bsk, bsh)
    }
    #[kernel]
    pub unsafe fn dynamic_conv_f16_k0(
        hidden: *const Hf, dynamic: *const Hf, base: *const Hf, output: *mut Hf, batch: i32, sequence_length: i32, hidden_size: i32,
        group_size: i32, kernel_size: i32, hsb: i64, hss: i64, hsh: i64, dsb: i64, dss: i64, dsk: i64, dsg: i64, bsk: i64, bsh: i64,
    ) {
        dynamic_conv::<Hf, 0>(hidden, dynamic, base, output, batch, sequence_length, hidden_size, group_size, kernel_size, hsb, hss, hsh, dsb, dss, dsk, dsg, bsk, bsh)
    }

    // ==========================================================================================
    // dflash_selector.cu

    /// `selector_load`: dtype 1 is BF16, anything else F32.
    #[inline(always)]
    unsafe fn selector_load(data: *const u8, index: u64, dtype: i32) -> f32 {
        if dtype == 1 { bf16_f32(*(data as *const u16).offset(index as isize)) } else { *(data as *const f32).offset(index as isize) }
    }

    #[inline(always)]
    fn warp_sum(mut value: f32) -> f32 {
        let mut offset = 16u32;
        while offset > 0 {
            value = add_nr(value, warp::shuffle_down_f32_sync(FULL, value, offset));
            offset >>= 1;
        }
        value
    }

    /// `dflash_greedy_select_kernel` (256 threads, one block per sequence).
    #[kernel]
    pub unsafe fn dflash_greedy_select(
        packed_topk: *const f32, projected_hidden: *const u8, predecessor_codebook: *const u8, successor_codebook: *const u8,
        anchors: *const u32, selected: *mut u32, batch: i32, positions: i32, rank: i32, vocab: i32, k: i32, packed_width: i32,
        hidden_dtype: i32, predecessor_dtype: i32, successor_dtype: i32,
    ) {
        static mut SCORES: SharedArray<f32, 128> = SharedArray::UNINIT;
        static mut PRED: SharedArray<u32, 1> = SharedArray::UNINIT;
        let scores = SharedArray::as_raw_mut_ptr(&raw mut SCORES);
        let pred = SharedArray::as_raw_mut_ptr(&raw mut PRED);
        let sequence = bid_x();
        if sequence >= batch {
            return;
        }
        let tid = tid_x();
        if tid == 0 {
            *pred = *anchors.offset(sequence as isize);
        }
        thread::sync_threads();
        let lane = tid % 32;
        let warp_id = tid / 32;
        let warps = bdim_x() / 32;
        let mut position = 0;
        while position < positions {
            let row = sequence * positions + position;
            let hidden_row = row as u64 * rank as u64;
            let predecessor = *pred;
            let predecessor_row = predecessor as u64 * rank as u64;
            let packed_row = packed_topk.offset((row as i64 * packed_width as i64) as isize);
            let mut slot = warp_id;
            while slot < k {
                let candidate = cvt_u32_f32(*packed_row.offset((k + slot) as isize));
                let mut score = f32::NEG_INFINITY;
                if predecessor < vocab as u32 && candidate < vocab as u32 {
                    let mut dot = 0f32;
                    let successor_row = candidate as u64 * rank as u64;
                    let mut column = lane;
                    while column < rank {
                        let p = selector_load(predecessor_codebook, predecessor_row + column as u64, predecessor_dtype);
                        let h = selector_load(projected_hidden, hidden_row + column as u64, hidden_dtype);
                        let s = selector_load(successor_codebook, successor_row + column as u64, successor_dtype);
                        dot = fma_rn(mul_nr(p, h), s, dot);
                        column += 32;
                    }
                    dot = warp_sum(dot);
                    if lane == 0 {
                        score = add_nr(dot, *packed_row.offset(slot as isize));
                    }
                }
                if lane == 0 {
                    *scores.offset(slot as isize) = score;
                }
                slot += warps;
            }
            thread::sync_threads();
            if tid == 0 {
                let mut best_score = f32::NEG_INFINITY;
                let mut best_slot = 0;
                let mut s = 0;
                while s < k {
                    let score = *scores.offset(s as isize);
                    if gt(score, best_score) {
                        best_score = score;
                        best_slot = s;
                    }
                    s += 1;
                }
                let next = cvt_u32_f32(*packed_row.offset((k + best_slot) as isize));
                *pred = next;
                *selected.offset(row as isize) = next;
            }
            thread::sync_threads();
            position += 1;
        }
    }

    // ==========================================================================================
    // sort.cu: ranked large-vocabulary top-k

    /// `Traits<float>::to_ordered`: NaN maps to the -inf key.
    #[inline(always)]
    fn ordered(v: f32) -> u32 {
        if v != v {
            return NEG_INF_ORDERED;
        }
        let b = v.to_bits();
        if b & 0x8000_0000 != 0 { !b } else { b ^ 0x8000_0000 }
    }
    #[inline(always)]
    fn from_ordered(o: u32) -> f32 {
        f32::from_bits(if o & 0x8000_0000 != 0 { o ^ 0x8000_0000 } else { !o })
    }
    /// Selection key: larger is better; NaN and -inf are 0 (never selected); ties go to the lower index.
    #[inline(always)]
    fn select_key(v: f32, index: u32) -> u64 {
        let o = ordered(v);
        if o <= NEG_INF_ORDERED { 0 } else { ((o as u64) << 32) | (!index) as u64 }
    }

    /// Block-wide maximum of `key`, returned to every thread.
    #[inline(always)]
    unsafe fn block_max_key(mut key: u64, hi: *mut u32, lo: *mut u32) -> u64 {
        let tid = tid_x();
        let mut mask = 16u32;
        while mask > 0 {
            let oh = warp::shuffle_xor_sync(FULL, (key >> 32) as u32, mask);
            let ol = warp::shuffle_xor_sync(FULL, key as u32, mask);
            let other = ((oh as u64) << 32) | ol as u64;
            if other > key {
                key = other;
            }
            mask >>= 1;
        }
        let warps = (bdim_x() + 31) / 32;
        if tid % 32 == 0 {
            *hi.offset((tid / 32) as isize) = (key >> 32) as u32;
            *lo.offset((tid / 32) as isize) = key as u32;
        }
        thread::sync_threads();
        let mut best = 0u64;
        let mut w = 0;
        while w < warps {
            let k = ((*hi.offset(w as isize) as u64) << 32) | *lo.offset(w as isize) as u64;
            if k > best {
                best = k;
            }
            w += 1;
        }
        thread::sync_threads();
        best
    }

    /// Per-chunk ranked candidates: the `k` best keys of `[chunk * chunk_size, ..)` in order, `(-inf, 0)` when none is left.
    #[inline(always)]
    unsafe fn ranked_stage1<D: Dt>(input: *const D, block_values: *mut f32, block_indices: *mut u32, ncols: i32, k: i32, chunk_size: i32) {
        static mut HI: SharedArray<u32, 32> = SharedArray::UNINIT;
        static mut LO: SharedArray<u32, 32> = SharedArray::UNINIT;
        let hi = SharedArray::as_raw_mut_ptr(&raw mut HI);
        let lo = SharedArray::as_raw_mut_ptr(&raw mut LO);
        let row = bid_y() as u64;
        let chunk = bid_x();
        let stride = thread::gridDim_x() as u64 * k as u64;
        let input = input.offset((row * ncols as u64) as isize);
        let values = block_values.offset((row * stride + chunk as u64 * k as u64) as isize);
        let indices = block_indices.offset((row * stride + chunk as u64 * k as u64) as isize);
        let start = chunk * chunk_size;
        let end = if start + chunk_size < ncols { start + chunk_size } else { ncols };
        let tid = tid_x();
        let bd = bdim_x();
        let mut last = u64::MAX;
        let mut ki = 0;
        while ki < k {
            let mut best = 0u64;
            let mut i = start + tid;
            while i < end {
                let key = select_key(ld(input, i as i64), i as u32);
                if key < last && key > best {
                    best = key;
                }
                i += bd;
            }
            let b = block_max_key(best, hi, lo);
            last = b;
            if tid == 0 {
                *values.offset(ki as isize) = if b == 0 { f32::NEG_INFINITY } else { from_ordered((b >> 32) as u32) };
                *indices.offset(ki as isize) = if b == 0 { 0 } else { !(b as u32) };
            }
            ki += 1;
        }
    }

    #[kernel]
    pub unsafe fn ranked_stage1_f32(input: *const f32, block_values: *mut f32, block_indices: *mut u32, ncols: i32, k: i32, chunk_size: i32) {
        ranked_stage1::<f32>(input, block_values, block_indices, ncols, k, chunk_size)
    }
    #[kernel]
    pub unsafe fn ranked_stage1_bf16(input: *const Bf, block_values: *mut f32, block_indices: *mut u32, ncols: i32, k: i32, chunk_size: i32) {
        ranked_stage1::<Bf>(input, block_values, block_indices, ncols, k, chunk_size)
    }
    #[kernel]
    pub unsafe fn ranked_stage1_f16(input: *const Hf, block_values: *mut f32, block_indices: *mut u32, ncols: i32, k: i32, chunk_size: i32) {
        ranked_stage1::<Hf>(input, block_values, block_indices, ncols, k, chunk_size)
    }

    /// Per-row merge of the chunks' candidates into the packed `[values (k), indices as f32 (k)]` row.
    #[kernel]
    pub unsafe fn ranked_stage2(block_values: *const f32, block_indices: *const u32, packed_out: *mut f32, nblocks: i32, k: i32) {
        static mut HI: SharedArray<u32, 32> = SharedArray::UNINIT;
        static mut LO: SharedArray<u32, 32> = SharedArray::UNINIT;
        let hi = SharedArray::as_raw_mut_ptr(&raw mut HI);
        let lo = SharedArray::as_raw_mut_ptr(&raw mut LO);
        let row = bid_x() as u64;
        let n = nblocks * k;
        let values = block_values.offset((row * n as u64) as isize);
        let indices = block_indices.offset((row * n as u64) as isize);
        let packed = packed_out.offset((row * 2 * k as u64) as isize);
        let tid = tid_x();
        let bd = bdim_x();
        let mut last = u64::MAX;
        let mut ki = 0;
        while ki < k {
            let mut best = 0u64;
            let mut i = tid;
            while i < n {
                let key = select_key(*values.offset(i as isize), *indices.offset(i as isize));
                if key < last && key > best {
                    best = key;
                }
                i += bd;
            }
            let b = block_max_key(best, hi, lo);
            last = b;
            if tid == 0 {
                *packed.offset(ki as isize) = if b == 0 { f32::NEG_INFINITY } else { from_ordered((b >> 32) as u32) };
                *packed.offset((k + ki) as isize) = if b == 0 { 0.0 } else { cvt_f32_u32(!(b as u32)) };
            }
            ki += 1;
        }
    }

    // ------------------------------------------------------------------------------------------
    // the generic program (topk_large_stage1<T, true, false> + topk_large_stage2_f32_packed<true, false>)

    /// `a == b` as `setp.eq.ftz.f32` (-0 equals +0, a denormal equals zero).
    #[inline(always)]
    pub fn eq(a: f32, b: f32) -> bool {
        let r: u32;
        unsafe {
            ptx_asm!("{ .reg .pred p; setp.eq.ftz.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }", out("=r") r, in("f") a, in("f") b, options(register_only))
        };
        r != 0
    }

    /// v0.9.4 `warp_reduce_max_with_idx<float>`: shfl.down, take the other lane's pair if its value is greater, or
    /// equal with a lower valid index.
    #[inline(always)]
    fn warp_max_idx(mut val: f32, mut idx: i32) -> (f32, i32) {
        let mut o = 16u32;
        while o > 0 {
            let ov = f32::from_bits(warp::shuffle_down_sync(FULL, val.to_bits(), o));
            let oi = warp::shuffle_down_sync(FULL, idx as u32, o) as i32;
            if gt(ov, val) || (eq(ov, val) && oi >= 0 && (idx < 0 || oi < idx)) {
                val = ov;
                idx = oi;
            }
            o >>= 1;
        }
        (val, idx)
    }

    /// Block argmax of (val, idx): warp results in shared memory, warp 0 again. The result is valid in thread 0.
    #[inline(always)]
    unsafe fn block_argmax(v: f32, ix: i32, wm: *mut u32, wi: *mut i32) -> (f32, i32) {
        let tid = tid_x();
        let (wmax, widx) = warp_max_idx(v, ix);
        let warp_id = tid / 32;
        let lane = tid % 32;
        let num_warps = (bdim_x() + 31) / 32;
        if lane == 0 {
            *wm.offset(warp_id as isize) = wmax.to_bits();
            *wi.offset(warp_id as isize) = widx;
        }
        thread::sync_threads();
        let mut r = (0f32, 0i32);
        if tid < 32 {
            let val = if tid < num_warps { f32::from_bits(*wm.offset(tid as isize)) } else { f32::NEG_INFINITY };
            let idx = if tid < num_warps { *wi.offset(tid as isize) } else { -1 };
            r = warp_max_idx(val, idx);
        }
        r
    }

    #[inline(always)]
    unsafe fn generic_stage1<D: Dt>(input: *const D, block_values: *mut f32, block_indices: *mut u32, ncols: i32, k: i32, chunk_size: i32) {
        static mut WM: SharedArray<u32, 32> = SharedArray::UNINIT;
        static mut WI: SharedArray<i32, 32> = SharedArray::UNINIT;
        let wm = SharedArray::as_raw_mut_ptr(&raw mut WM);
        let wi = SharedArray::as_raw_mut_ptr(&raw mut WI);
        let row = bid_y() as u64;
        let chunk = bid_x();
        let stride = thread::gridDim_x() as u64 * k as u64;
        let input = input.offset((row * ncols as u64) as isize);
        let block_values = block_values.offset((row * stride) as isize);
        let block_indices = block_indices.offset((row * stride) as isize);
        let start = chunk.wrapping_mul(chunk_size);
        let e = start.wrapping_add(chunk_size);
        let end = if e < ncols { e } else { ncols };
        let width = if end - start > 0 { end - start } else { 0 };
        let tid = tid_x();
        let bs = bdim_x();
        let s_used = DynamicSharedArray::<u8>::get_raw();
        let mut i = tid;
        while i < chunk_size {
            *s_used.offset(i as isize) = 0;
            i += bs;
        }
        thread::sync_threads();
        let mut ki = 0;
        while ki < k {
            let mut lmax = f32::NEG_INFINITY;
            let mut lidx = -1i32;
            let mut l = tid;
            while l < width {
                let c = ld(input, (start + l) as i64);
                if *s_used.offset(l as isize) == 0 && c == c && gt(c, lmax) {
                    lmax = c;
                    lidx = start + l;
                }
                l += bs;
            }
            let (fmax, fidx) = block_argmax(lmax, lidx, wm, wi);
            if tid == 0 {
                let at = chunk.wrapping_mul(k).wrapping_add(ki) as isize;
                *block_values.offset(at) = fmax;
                *block_indices.offset(at) = if fidx >= 0 { fidx as u32 } else { 0 };
                if fidx >= start && fidx < end {
                    *s_used.offset((fidx - start) as isize) = 1;
                }
            }
            thread::sync_threads();
            ki += 1;
        }
    }

    #[kernel]
    pub unsafe fn generic_stage1_f32(input: *const f32, block_values: *mut f32, block_indices: *mut u32, ncols: i32, k: i32, chunk_size: i32) {
        generic_stage1::<f32>(input, block_values, block_indices, ncols, k, chunk_size)
    }
    #[kernel]
    pub unsafe fn generic_stage1_bf16(input: *const Bf, block_values: *mut f32, block_indices: *mut u32, ncols: i32, k: i32, chunk_size: i32) {
        generic_stage1::<Bf>(input, block_values, block_indices, ncols, k, chunk_size)
    }
    #[kernel]
    pub unsafe fn generic_stage1_f16(input: *const Hf, block_values: *mut f32, block_indices: *mut u32, ncols: i32, k: i32, chunk_size: i32) {
        generic_stage1::<Hf>(input, block_values, block_indices, ncols, k, chunk_size)
    }

    #[kernel]
    pub unsafe fn generic_stage2(block_values: *const f32, block_indices: *const u32, packed_out: *mut f32, nblocks: i32, k: i32) {
        static mut WM: SharedArray<u32, 32> = SharedArray::UNINIT;
        static mut WI: SharedArray<i32, 32> = SharedArray::UNINIT;
        let wm = SharedArray::as_raw_mut_ptr(&raw mut WM);
        let wi = SharedArray::as_raw_mut_ptr(&raw mut WI);
        let tid = tid_x();
        let bs = bdim_x();
        let n_cand = nblocks.wrapping_mul(k);
        let row = bid_x() as u64;
        let block_values = block_values.offset((row * n_cand as u64) as isize);
        let block_indices = block_indices.offset((row * n_cand as u64) as isize);
        let packed_out = packed_out.offset((row * 2 * k as u64) as isize);
        let s_used = DynamicSharedArray::<u8>::get_raw();
        let mut i = tid;
        while i < n_cand {
            *s_used.offset(i as isize) = 0;
            i += bs;
        }
        thread::sync_threads();
        let mut ki = 0;
        while ki < k {
            let mut lmax = f32::NEG_INFINITY;
            let mut lpos = -1i32;
            let mut pos = tid;
            while pos < n_cand {
                let c = *block_values.offset(pos as isize);
                if *s_used.offset(pos as isize) == 0 && c == c && gt(c, lmax) {
                    lmax = c;
                    lpos = pos;
                }
                pos += bs;
            }
            let (fmax, fpos) = block_argmax(lmax, lpos, wm, wi);
            if tid == 0 {
                *packed_out.offset(ki as isize) = fmax;
                *packed_out.offset((k + ki) as isize) = if fpos >= 0 { cvt_f32_u32(*block_indices.offset(fpos as isize)) } else { 0.0 };
                if fpos >= 0 {
                    *s_used.offset(fpos as isize) = 1;
                }
            }
            thread::sync_threads();
            ki += 1;
        }
    }
}

fn main() {
    std::process::exit(if gate::run() { 0 } else { 1 });
}
