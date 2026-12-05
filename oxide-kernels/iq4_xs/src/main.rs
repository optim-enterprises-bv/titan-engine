//! GGML IQ4_XS (type 23) CUDA kernels in cuda-oxide, ported from llama.cpp acecd56 under the
//! reference's own parameter ABI and bit-identical to its nvcc build (nvcc 13.3, -O3
//! -use_fast_math, sm_120a; the cubins in ref/ are the same ones the iq4_nl port gates against,
//! and their SASS is identical to the kernels shipped in ~/ai/llama.cpp/build/bin/libggml-cuda.so):
//!
//! - `iq4_xs_dequant_{f32,f16,bf16}` = `dequantize_block_iq4_xs<dst_t>` (convert.cu
//!   `dequantize_row_iq4_xs_cuda`: grid ceil(k / 256), block 32). One block per 256 values: tid/8
//!   is the 32-value group, tid%8 the value-octet; the group scale is
//!   `((scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)` minus 32, so the
//!   table lookup is scaled by `d * (ls - 32)` rather than by `d` alone as in IQ4_NL.
//! - `iq4_xs_mmvq_<n>` = `mul_mat_vec_q<GGML_TYPE_IQ4_XS, n, has_fusion=false, small_k, false>`
//!   (mmvq.cu, table MMVQ_PARAMETERS_GENERIC): block (32, nwarps), nwarps 4 for n <= 4 and 2 for
//!   n 5..8, 1 row per CUDA block for n == 1 (4 with small_k), 2 otherwise. qi 32, vdr 4: eight
//!   threads per block, 4 * nwarps blocks per iteration, `kqs = 4 * (tid % 8)`.
//!   vec_dot_iq4_xs_q8_1: four `get_int_b4(bq4->qs, iqs + j)` words, each -> 8 table bytes via
//!   `get_int_from_table_16`, two dp4a per word against q8_1 word j and j+4 of the block at
//!   `iqs/4`, then the group scale, then `d_x * d_y * sumi`.
//!
//! Parameter ABI: the reference's by-value structs are passed as their fields (same param-space
//! offsets): `ggml_cuda_mm_fusion_args_device` = 5 x u64 + u32 glu_op + f32 glu_limit (48 bytes,
//! offset 24), each `uint3` = 3 x u32. The gate launches both sides from one packed parameter
//! buffer (CU_LAUNCH_PARAM_BUFFER_POINTER), so the bytes are identical by construction.
//!
//! Not ported (not reached by candle / mistral.rs): the has_fusion=true instances (fused
//! gate/bias/GLU), the halve_iters instance (DGX Spark table only) and `mul_mat_vec_q_moe`
//! (multi-token MUL_MAT_ID).
#![allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]
mod gate;

use cuda_device::{SharedArray, convert, device, dotprod, kernel, ptx_asm, thread, warp};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    #[inline(always)]
    pub fn h2f(bits: u32) -> f32 {
        convert::cvt_f32_f16x2_lo(bits & 0xFFFF)
    }
    /// fast-math `a * b` [FMUL.FTZ].
    #[inline(always)]
    pub fn mul(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("mul.rn.ftz.f32 %0, %1, %2; //\t\x0b\x0c\r\n", out("=f") r, in("f") a, in("f") b, options(register_only)); }
        r
    }
    /// fast-math `a + b` [FADD.FTZ].
    #[inline(always)]
    pub fn add(a: f32, b: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("add.rn.ftz.f32 %0, %1, %2; //\t\x0b\x0c\r\n", out("=f") r, in("f") a, in("f") b, options(register_only)); }
        r
    }
    /// fast-math contraction [FFMA.FTZ].
    #[inline(always)]
    pub fn fma(a: f32, b: f32, c: f32) -> f32 {
        let r: f32;
        unsafe { ptx_asm!("fma.rn.ftz.f32 %0, %1, %2, %3; //\t\x0b\x0c\r\n", out("=f") r, in("f") a, in("f") b, in("f") c, options(register_only)); }
        r
    }
    #[inline(always)]
    pub fn f2h(x: f32) -> u16 {
        let r: u16;
        unsafe { ptx_asm!("cvt.rn.f16.f32 %0, %1;", out("=h") r, in("f") x, options(register_only)); }
        r
    }
    #[inline(always)]
    pub fn f2bf(x: f32) -> u16 {
        let r: u16;
        unsafe { ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") r, in("f") x, options(register_only)); }
        r
    }
    /// `__byte_perm(a, b, s)`: prmt with the selector masked to its 3-bit byte indices.
    #[inline(always)]
    pub fn byte_perm(a: u32, b: u32, s: u32) -> u32 {
        let r: u32;
        let s = s & 0x7777;
        unsafe { ptx_asm!("prmt.b32 %0, %1, %2, %3;", out("=r") r, in("r") a, in("r") b, in("r") s, options(register_only)); }
        r
    }
    #[inline(always)]
    pub fn dp4a(a: u32, b: u32, c: i32) -> i32 {
        dotprod::dp4a_s32(a, b, c)
    }
    /// llama.cpp fastdiv: `(__umulhi(n, mp) + n) >> L`.
    #[inline(always)]
    pub fn fastdiv(n: u32, mp: u32, l: u32) -> u32 {
        let hi = ((n as u64 * mp as u64) >> 32) as u32;
        hi.wrapping_add(n) >> l
    }

    /// Output element types.
    pub trait Dst: Copy {
        unsafe fn st(p: *mut Self, v: f32);
    }
    impl Dst for f32 {
        #[inline(always)]
        unsafe fn st(p: *mut f32, v: f32) {
            *p = v;
        }
    }
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct H(pub u16);
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct B(pub u16);
    impl Dst for H {
        #[inline(always)]
        unsafe fn st(p: *mut H, v: f32) {
            *(p as *mut u16) = f2h(v);
        }
    }
    impl Dst for B {
        #[inline(always)]
        unsafe fn st(p: *mut B, v: f32) {
            *(p as *mut u16) = f2bf(v);
        }
    }

    /// `kvalues_iq4nl` as the four little-endian words `get_int_from_table_16` reads.
    pub const TABLE: [u32; 4] = [0xBFAD9881, 0xF6EADDCF, 0x26190D01, 0x71594535];
    pub const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    /// IQ4_XS block layout: half d, u16 scales_h, 4 x u8 scales_l, 128 nibble bytes.
    pub const BLOCK_BYTES: usize = 136;
    /// Values per block (`QK_K`), 32-value groups per block, q8_1 blocks per block.
    pub const GROUPS: usize = 8;

    #[inline(always)]
    pub fn kv(i: u32) -> f32 {
        // select chain over the 16 entries keeps the table out of local memory
        let mut v = 0i32;
        let mut k = 0;
        while k < 16 {
            if i == k as u32 {
                v = KV[k] as i32;
            }
            k += 1;
        }
        v as f32
    }

    /// Raw 6-bit group scale from `scales_l` / `scales_h` (the reference subtracts 32 only in the
    /// vec-dot path, where it stays an integer multiply).
    #[inline(always)]
    pub unsafe fn group_scale6(x: *const u8, group: usize) -> u32 {
        let lo = *x.add(4 + group / 2) as u32;
        let hi = *(x.add(2) as *const u16) as u32;
        ((lo >> (4 * (group as u32 % 2))) & 0xF) | (((hi >> (2 * group as u32)) & 3) << 4)
    }

    /// `dequantize_block_iq4_xs<dst_t>`: one 256-value block per CUDA block of 32 threads.
    #[inline(always)]
    pub unsafe fn dequant<D: Dst, const MUT: u32>(vx: *const u8, yy: *mut D) {
        let i = thread::blockIdx_x() as u64;
        let tid = thread::threadIdx_x();
        let il = (tid / 8) as u64;
        let ib = (tid % 8) as u64;
        let x = vx.add((i * BLOCK_BYTES as u64) as usize);
        let y = yy.add((i * 256 + 32 * ib + 4 * il) as usize);
        let q4 = x.add(8 + 16 * ib as usize + 4 * il as usize);
        let scale = group_scale6(x, ib as usize) as i32 - 32;
        let d = mul(h2f(*(x as *const u16) as u32), scale as f32);
        let mut j = 0;
        while j < 4 {
            let q = *q4.add(j) as u32;
            // MUT 1 (gate mutant): low / high nibble swapped
            let (lo, hi) = if MUT == 1 { (q >> 4, q & 0xf) } else { (q & 0xf, q >> 4) };
            D::st(y.add(j), mul(d, kv(lo)));
            D::st(y.add(j + 16), mul(d, kv(hi)));
            j += 1;
        }
    }

    #[kernel]
    pub unsafe fn iq4_xs_dequant_f32(vx: *const u8, y: *mut f32) {
        dequant::<f32, 0>(vx, y)
    }
    /// Gate mutant (never launched by candle): nibbles swapped.
    #[kernel]
    pub unsafe fn iq4_xs_dequant_f32_mut(vx: *const u8, y: *mut f32) {
        dequant::<f32, 1>(vx, y)
    }
    #[kernel]
    pub unsafe fn iq4_xs_dequant_f16(vx: *const u8, y: *mut u16) {
        dequant::<H, 0>(vx, y as *mut H)
    }
    #[kernel]
    pub unsafe fn iq4_xs_dequant_bf16(vx: *const u8, y: *mut u16) {
        dequant::<B, 0>(vx, y as *mut B)
    }

    /// `get_int_from_table_16(q4, kvalues_iq4nl)`: (bytes of the low nibbles, of the high nibbles).
    #[inline(always)]
    pub fn table16(q4: u32) -> (u32, u32) {
        let sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
        let lo0 = byte_perm(TABLE[0], TABLE[1], q4);
        let hi0 = byte_perm(TABLE[2], TABLE[3], q4);
        let t0 = byte_perm(lo0, hi0, sel);
        let lo1 = byte_perm(TABLE[0], TABLE[1], q4 >> 16);
        let hi1 = byte_perm(TABLE[2], TABLE[3], q4 >> 16);
        let t1 = byte_perm(lo1, hi1, sel >> 16);
        (byte_perm(t0, t1, 0x6420), byte_perm(t0, t1, 0x7531))
    }

    /// `tmp += vec_dot_iq4_xs_q8_1(vx, yb, kbx, iqs)`: one 32-value group of block `kbx`,
    /// `iqs` = 4 * group. `yb` is the q8_1 block at `kbx * (QK_K / 32) + iqs / 4`. The reference
    /// compiles the accumulate-and-return as a single FFMA, so the product must not be rounded
    /// separately (`fma(d, sumi, acc)`), or the sum drifts a few ulp per block over K.
    #[inline(always)]
    /// Gate mutants (MUT != 0, never launched by candle): 1 = q8_1 words j / j+4 paired with the
    /// wrong nibble half, 2 = scales_h bits taken one bit too high, 3 = group bias 31 instead of 32.
    pub unsafe fn vdot_acc<const MUT: u32>(vx: *const u8, yb: *const u8, kbx: i32, iqs: i32, acc: f32) -> f32 {
        // every global load first (weights, activations, scales), then the arithmetic: one call's loads are in flight
        // together instead of in dependent waves
        let xb = vx.offset((kbx as isize).wrapping_mul(BLOCK_BYTES as isize));
        let qs = xb.add(8 + (iqs as usize) * 4) as *const u32;
        let q8 = yb.add(4) as *const u32;
        let w = [*qs, *qs.add(1), *qs.add(2), *qs.add(3)];
        let y8 = [*q8, *q8.add(1), *q8.add(2), *q8.add(3), *q8.add(4), *q8.add(5), *q8.add(6), *q8.add(7)];
        let g = (iqs as usize) / 4;
        let sc_lo = *xb.add(4 + g / 2) as u32;
        let sc_hi = *(xb.add(2) as *const u16) as u32;
        let dx = *(xb as *const u16) as u32;
        let dy = *(yb as *const u16) as u32;
        let mut sumi = 0i32;
        let mut l = 0usize;
        while l < 4 {
            let (vx0, vy0) = if MUT == 1 { let (a, b) = table16(w[l]); (b, a) } else { table16(w[l]) };
            sumi = dp4a(vx0, y8[l], sumi);
            sumi = dp4a(vy0, y8[l + 4], sumi);
            l += 1;
        }
        // Reference order: the group bias is an integer multiply of the dp4a sum, and only
        // `d_x * d_y` is folded into a float -- associating it the other way drifts 1-2 ulp.
        // Reference: `sumi *= ls - 32` stays an integer multiply; only `d_x * d_y` is float.
        let ls = if MUT == 2 {
            (((sc_lo >> (4 * (g as u32 % 2))) & 0xF) | (((sc_hi >> (2 * g as u32 + 1)) & 3) << 4)) as i32 - 32
        } else {
            (((sc_lo >> (4 * (g as u32 % 2))) & 0xF) | (((sc_hi >> (2 * g as u32)) & 3) << 4)) as i32 - if MUT == 3 { 31 } else { 32 }
        };
        let sumi = sumi.wrapping_mul(ls);
        let d = mul(h2f(dx), h2f(dy));
        fma(d, sumi as f32, acc)
    }

    /// Compile-time loop bounds (`#[unroll]` needs literal trip counts after monomorphization;
    /// Warp-row hooks (gen_warp_row.py): the 16-value table lives in registers, nothing to stage in shared memory.
    pub const GRID_W: u32 = 0;
    #[inline(always)]
    pub fn grid_w(_e: u32) -> u32 {
        0
    }
    #[inline(always)]
    pub unsafe fn vdot_w<const MUT: u32>(_gt: *const u32, vx: *const u8, yb: *const u8, kbx: i32, iqs: i32, acc: f32) -> f32 {
        vdot_acc::<MUT>(vx, yb, kbx, iqs, acc)
    }

    /// `tmp[j][i]` then stays in registers). `qi / vdr` = 8 threads per block, vdr = 4.
    pub struct K<const NC: usize, const SMALL_K: bool>;
    impl<const NC: usize, const SMALL_K: bool> K<NC, SMALL_K> {
        pub const NW: i32 = if NC <= 4 { 4 } else { 2 };
        pub const NW1: i32 = if NC <= 4 { 3 } else { 1 };
        pub const RPB: usize = if NC == 1 { if SMALL_K { 4 } else { 1 } } else { 2 };
        pub const BLOCKS_PER_ITER: i32 = 4 * Self::NW;
    }

    /// `mul_mat_vec_q<IQ4_XS, NC, false, SMALL_K, false>` (MMVQ_PARAMETERS_GENERIC).
    #[device]
    pub unsafe fn mmvq<const NC: usize, const SMALL_K: bool, const MUT: u32, const OB: bool>(
        vx: *const u8, vy: *const u8, ids: *const i32, dst: *mut f32, ncols_x: u32,
        nchannels_y_mp: u32, nchannels_y_l: u32, nchannels_y_d: u32,
        stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32,
        channel_ratio_mp: u32, channel_ratio_l: u32,
        stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32,
        sample_ratio_mp: u32, sample_ratio_l: u32,
        stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32,
    ) {
        // tmp_shared[nwarps-1][NC][rows_per_block][32]: at most 768 floats.
        static mut TMP_SHARED: SharedArray<f32, 768> = SharedArray::UNINIT;
        const QK: i32 = 256;
        const TPB: i32 = 8;
        let nwarps: i32 = K::<NC, SMALL_K>::NW;
        let rpb: i32 = K::<NC, SMALL_K>::RPB as i32;
        let tx = thread::threadIdx_x() as i32;
        let ty = thread::threadIdx_y() as i32;
        let tid = 32 * ty + tx;
        let row0 = rpb.wrapping_mul(thread::blockIdx_x() as i32);
        let blocks_per_row_x = (ncols_x / QK as u32) as i32;

        let channel_dst = thread::blockIdx_y();
        let (channel_x, channel_y) = if NC == 1 && !ids.is_null() {
            let cx = *ids.add(channel_dst as usize) as u32;
            let q = fastdiv(channel_dst, nchannels_y_mp, nchannels_y_l);
            (cx, channel_dst.wrapping_sub(q.wrapping_mul(nchannels_y_d)))
        } else {
            (fastdiv(channel_dst, channel_ratio_mp, channel_ratio_l), channel_dst)
        };
        let sample_dst = thread::blockIdx_z();
        let sample_x = fastdiv(sample_dst, sample_ratio_mp, sample_ratio_l);
        let sample_y = sample_dst;

        let mut tmp = [[0f32; 4]; NC];
        let y = vy
            .add(sample_y.wrapping_mul(stride_sample_y) as usize * 36)
            .add(channel_y.wrapping_mul(stride_channel_y) as usize * 36);
        let kbx_offset = sample_x
            .wrapping_mul(stride_sample_x)
            .wrapping_add(channel_x.wrapping_mul(stride_channel_x))
            .wrapping_add((row0 as u32).wrapping_mul(stride_row_x));

        let mut kbx = tid / TPB;
        while kbx < blocks_per_row_x {
            // y block that aligns with kbx: kbx * (QK_K / QK8_1)
            let kby = 8 * kbx;
            let kqs = 4 * (tid % TPB);
            let mut j = 0;
            #[unroll]
            while j < NC {
                let yi = (j as u32).wrapping_mul(stride_col_y).wrapping_add((kby + kqs / 4) as u32);
                let yb = y.add(yi as usize * 36);
                let mut i = 0;
                #[unroll]
                while i < K::<NC, SMALL_K>::RPB {
                    let xk = kbx_offset.wrapping_add((i as u32).wrapping_mul(stride_row_x)).wrapping_add(kbx as u32) as i32;
                    tmp[j][i] = vdot_acc::<MUT>(vx, yb, xk, kqs, tmp[j][i]);
                    i += 1;
                }
                j += 1;
            }
            kbx += K::<NC, SMALL_K>::BLOCKS_PER_ITER;
        }

        let sh = SharedArray::as_raw_mut_ptr(&raw mut TMP_SHARED);
        let idx = |l: i32, j: usize, i: usize| ((l as usize * NC + j) * rpb as usize + i) * 32 + tx as usize;
        if ty > 0 {
            let mut j = 0;
            #[unroll]
            while j < NC {
                let mut i = 0;
                #[unroll]
                while i < K::<NC, SMALL_K>::RPB {
                    *sh.add(idx(ty - 1, j, i)) = tmp[j][i];
                    i += 1;
                }
                j += 1;
            }
        }
        thread::sync_threads();
        if ty > 0 {
            return;
        }

        // the row offset in elements (applied in f32 or, for bf16 out, in u16 units)
        let dbase = (
            sample_dst
                .wrapping_mul(stride_sample_dst)
                .wrapping_add(channel_dst.wrapping_mul(stride_channel_dst))
                .wrapping_add(row0 as u32) as usize
        );
        let dst16 = (dst as *mut u16).add(dbase);
        let dst = dst.add(dbase);
        let mut j = 0;
        #[unroll]
        while j < NC {
            let mut i = 0;
            #[unroll]
            while i < K::<NC, SMALL_K>::RPB {
                let mut l = 0;
                #[unroll]
                while l < K::<NC, SMALL_K>::NW1 {
                    tmp[j][i] = add(tmp[j][i], *sh.add(idx(l, j, i)));
                    l += 1;
                }
                let mut k = 0;
                #[unroll]
                while k < 5 {
                    tmp[j][i] = add(tmp[j][i], warp::shuffle_xor_f32_sync(0xffff_ffff, tmp[j][i], 16 >> k));
                    k += 1;
                }
                if tx == i as i32 && (rpb == 1 || (row0 as u32).wrapping_add(i as u32) < stride_col_dst) {
                    let o = (j as u32).wrapping_mul(stride_col_dst).wrapping_add(i as u32);
                    if OB {
                        // bf16 out (`<fmt>_mmvq_1[_small_k]_bf16o`): rounded as candle's cast_f32_bf16 rounds
                        *dst16.add(o as usize) = f2bf(tmp[j][i]);
                    } else {
                        *dst.add(o as usize) = tmp[j][i];
                    }
                }
                i += 1;
            }
            j += 1;
        }
    }

    // One entry per reference instance. Params: vx, vy, ids, fusion{x_bias, gate, gate_bias,
    // x_scale, gate_scale: u64; glu_op: u32; glu_limit: f32}, dst, ncols_x, nchannels_y(uint3),
    // stride_row_x, stride_col_y, stride_col_dst, channel_ratio(uint3), stride_channel_{x,y,dst},
    // WARP-ROW BEGIN (gen_warp_row.py)

    /// Warps per CUDA block of the warp-row kernels.
    pub const WPB: usize = 4;

    /// Titan's warp-row matvec: one warp computes what one CUDA block of `mmvq` computes (`RPB` rows of one column
    /// group), `WPB` warps per CUDA block, so the block-wide costs (lookup-table copy, barrier) are shared by `WPB`
    /// row groups and the cross-warp reduction happens in registers instead of through shared memory.
    ///
    /// Bit-identical to `mmvq`: lane `l` keeps one accumulator per reference warp `v` and walks exactly the blocks
    /// reference thread `(v, l)` walks, in the same order (`kbx = 4v + l/8 + 4*NW*t`, `kqs = 4*(l%8)`), then
    /// sums them `((a0 + a1) + a2) + a3` as the reference adds its shared-memory partials, then the same
    /// xor-shuffle tree. A `GRID_W`-word lookup table is read from a shared-memory copy: a warp's 32 scattered
    /// lookups cost a few bank-conflict replays there, against an L1 wavefront per distinct 128-byte line from
    /// global.
    ///
    /// `nvb` (the reference ABI's otherwise unused `ids_stride` slot) = number of row groups, `ceil(nrows/RPB)`;
    /// launch `(ceil(nvb / WPB), channels, samples)` blocks of `(32, WPB)`.
    #[device]
    pub unsafe fn mmvq_w<const NC: usize, const SMALL_K: bool, const MUT: u32, const OB: bool>(
        vx: *const u8, vy: *const u8, ids: *const i32, dst: *mut f32, ncols_x: u32,
        nchannels_y_mp: u32, nchannels_y_l: u32, nchannels_y_d: u32,
        stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32,
        channel_ratio_mp: u32, channel_ratio_l: u32,
        stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32,
        sample_ratio_mp: u32, sample_ratio_l: u32,
        stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32,
    ) {
        static mut GRID_SHARED: SharedArray<u32, { if GRID_W == 0 { 4 } else { GRID_W as usize } }, 16> = SharedArray::UNINIT;
        const QKB: i32 = 256;
        const TPB: i32 = 8; // qi / vdr
        let nw = K::<NC, SMALL_K>::NW;
        let rpb = K::<NC, SMALL_K>::RPB as u32;
        let tx = thread::threadIdx_x() as i32;
        let ty = thread::threadIdx_y() as i32;
        let sh = SharedArray::as_raw_mut_ptr(&raw mut GRID_SHARED) as *mut u32;
        if GRID_W > 0 {
            let mut e = (32 * ty + tx) as u32;
            while e < GRID_W {
                *sh.add(e as usize) = grid_w(e);
                e += 32 * WPB as u32;
            }
            thread::sync_threads();
        }
        let gt = sh as *const u32;
        let vb = thread::blockIdx_x().wrapping_mul(WPB as u32).wrapping_add(ty as u32);
        if vb >= nvb {
            return;
        }
        let row0 = rpb.wrapping_mul(vb);
        let blocks_per_row_x = (ncols_x / QKB as u32) as i32;

        let channel_dst = thread::blockIdx_y();
        let (channel_x, channel_y) = if NC == 1 && !ids.is_null() {
            let cx = *ids.add(channel_dst as usize) as u32;
            let q = fastdiv(channel_dst, nchannels_y_mp, nchannels_y_l);
            (cx, channel_dst.wrapping_sub(q.wrapping_mul(nchannels_y_d)))
        } else {
            (fastdiv(channel_dst, channel_ratio_mp, channel_ratio_l), channel_dst)
        };
        let sample_dst = thread::blockIdx_z();
        let sample_x = fastdiv(sample_dst, sample_ratio_mp, sample_ratio_l);
        let sample_y = sample_dst;

        // acc[j][i][v]: column j, row i of the group, reference warp v
        let mut acc = [[[0f32; 4]; 4]; NC];
        let y = vy
            .add(sample_y.wrapping_mul(stride_sample_y) as usize * 36)
            .add(channel_y.wrapping_mul(stride_channel_y) as usize * 36);
        let kbx_offset = sample_x
            .wrapping_mul(stride_sample_x)
            .wrapping_add(channel_x.wrapping_mul(stride_channel_x))
            .wrapping_add(row0.wrapping_mul(stride_row_x));

        let kqs = 4 * (tx % TPB);
        let mut kb0 = 0i32;
        while kb0 < blocks_per_row_x {
            let mut v = 0usize;
            #[unroll]
            while v < 4 {
                let kbx = kb0 + 4 * v as i32 + tx / TPB;
                if (v as i32) < nw && kbx < blocks_per_row_x {
                    let kby = 8 * kbx;
                    let mut j = 0;
                    #[unroll]
                    while j < NC {
                        let yi = (j as u32).wrapping_mul(stride_col_y).wrapping_add((kby + kqs / 4) as u32);
                        let yb = y.add(yi as usize * 36);
                        let mut i = 0;
                        #[unroll]
                        while i < K::<NC, SMALL_K>::RPB {
                            let xk = kbx_offset.wrapping_add((i as u32).wrapping_mul(stride_row_x)).wrapping_add(kbx as u32) as i32;
                            acc[j][i][v] = vdot_w::<MUT>(gt, vx, yb, xk, kqs, acc[j][i][v]);
                            i += 1;
                        }
                        j += 1;
                    }
                }
                v += 1;
            }
            kb0 += K::<NC, SMALL_K>::BLOCKS_PER_ITER;
        }

        let dbase = sample_dst
            .wrapping_mul(stride_sample_dst)
            .wrapping_add(channel_dst.wrapping_mul(stride_channel_dst))
            .wrapping_add(row0) as usize;
        let dst16 = (dst as *mut u16).add(dbase);
        let dst = dst.add(dbase);
        let mut j = 0;
        #[unroll]
        while j < NC {
            let mut i = 0;
            #[unroll]
            while i < K::<NC, SMALL_K>::RPB {
                let mut t = acc[j][i][0];
                let mut l = 1;
                #[unroll]
                while l < 4 {
                    if (l as i32) < nw {
                        t = add(t, acc[j][i][l]);
                    }
                    l += 1;
                }
                let mut k = 0;
                #[unroll]
                while k < 5 {
                    t = add(t, warp::shuffle_xor_f32_sync(0xffff_ffff, t, 16 >> k));
                    k += 1;
                }
                if tx == i as i32 && (rpb == 1 || row0.wrapping_add(i as u32) < stride_col_dst) {
                    let o = (j as u32).wrapping_mul(stride_col_dst).wrapping_add(i as u32);
                    if OB {
                        // bf16 out: rounded as candle's cast_f32_bf16 rounds
                        *dst16.add(o as usize) = f2bf(t);
                    } else {
                        *dst.add(o as usize) = t;
                    }
                }
                i += 1;
            }
            j += 1;
        }
    }

    /// `mmvq_w` with `R` rows per warp instead of the reference's `RPB`: a row's sum only depends on the walk of its
    /// own blocks (set by `NW`), so the bits stay the reference's, while each activation load serves `R` rows.
    /// Stores the rows the reference stores, `< min(stride_col_dst, nrows rounded up to RPB)`; rows past that read the
    /// last stored row. `nrows` sits in the ABI's ids_stride slot; launch `ceil(ceil(nrows / R) / WPB)` blocks.
    #[device]
    pub unsafe fn mmvq_g<const NC: usize, const R: usize>(
        vx: *const u8, vy: *const u8, dst: *mut f32, ncols_x: u32,
        stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32,
        channel_ratio_mp: u32, channel_ratio_l: u32,
        stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32,
        sample_ratio_mp: u32, sample_ratio_l: u32,
        stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nrows: u32,
    ) {
        static mut GRID_SHARED_G: SharedArray<u32, { if GRID_W == 0 { 4 } else { GRID_W as usize } }, 16> = SharedArray::UNINIT;
        const QKB: i32 = 256;
        const TPB: i32 = 8; // qi / vdr
        let nw = K::<NC, false>::NW;
        let tx = thread::threadIdx_x() as i32;
        let ty = thread::threadIdx_y() as i32;
        let sh = SharedArray::as_raw_mut_ptr(&raw mut GRID_SHARED_G) as *mut u32;
        if GRID_W > 0 {
            let mut e = (32 * ty + tx) as u32;
            while e < GRID_W {
                *sh.add(e as usize) = grid_w(e);
                e += 32 * WPB as u32;
            }
            thread::sync_threads();
        }
        let gt = sh as *const u32;
        let rpb = K::<NC, false>::RPB as u32;
        let lim = nrows.div_ceil(rpb).wrapping_mul(rpb);
        let lim = if lim < stride_col_dst { lim } else { stride_col_dst };
        let vb = thread::blockIdx_x().wrapping_mul(WPB as u32).wrapping_add(ty as u32);
        let row0 = (R as u32).wrapping_mul(vb);
        if row0 >= lim {
            return;
        }
        let blocks_per_row_x = (ncols_x / QKB as u32) as i32;
        let channel_dst = thread::blockIdx_y();
        let channel_x = fastdiv(channel_dst, channel_ratio_mp, channel_ratio_l);
        let sample_dst = thread::blockIdx_z();
        let sample_x = fastdiv(sample_dst, sample_ratio_mp, sample_ratio_l);
        let y = vy
            .add(sample_dst.wrapping_mul(stride_sample_y) as usize * 36)
            .add(channel_dst.wrapping_mul(stride_channel_y) as usize * 36);
        let xbase = sample_x.wrapping_mul(stride_sample_x).wrapping_add(channel_x.wrapping_mul(stride_channel_x));
        let mut xrow = [0u32; R];
        let mut i = 0;
        #[unroll]
        while i < R {
            let r = row0.wrapping_add(i as u32);
            let r = if r < lim { r } else { lim - 1 };
            xrow[i] = xbase.wrapping_add(r.wrapping_mul(stride_row_x));
            i += 1;
        }

        let mut acc = [[[0f32; 4]; R]; NC];
        let kqs = 4 * (tx % TPB);
        let mut kb0 = 0i32;
        while kb0 < blocks_per_row_x {
            let mut v = 0usize;
            #[unroll]
            while v < 4 {
                let kbx = kb0 + 4 * v as i32 + tx / TPB;
                if (v as i32) < nw && kbx < blocks_per_row_x {
                    let kby = 8 * kbx;
                    let mut j = 0;
                    #[unroll]
                    while j < NC {
                        let yi = (j as u32).wrapping_mul(stride_col_y).wrapping_add((kby + kqs / 4) as u32);
                        let yb = y.add(yi as usize * 36);
                        let mut i = 0;
                        #[unroll]
                        while i < R {
                            acc[j][i][v] = vdot_w::<0>(gt, vx, yb, xrow[i].wrapping_add(kbx as u32) as i32, kqs, acc[j][i][v]);
                            i += 1;
                        }
                        j += 1;
                    }
                }
                v += 1;
            }
            kb0 += K::<NC, false>::BLOCKS_PER_ITER;
        }

        let dst = dst.add(sample_dst
            .wrapping_mul(stride_sample_dst)
            .wrapping_add(channel_dst.wrapping_mul(stride_channel_dst))
            .wrapping_add(row0) as usize);
        let mut j = 0;
        #[unroll]
        while j < NC {
            let mut i = 0;
            #[unroll]
            while i < R {
                let mut t = acc[j][i][0];
                let mut l = 1;
                #[unroll]
                while l < 4 {
                    if (l as i32) < nw {
                        t = add(t, acc[j][i][l]);
                    }
                    l += 1;
                }
                let mut k = 0;
                #[unroll]
                while k < 5 {
                    t = add(t, warp::shuffle_xor_f32_sync(0xffff_ffff, t, 16 >> k));
                    k += 1;
                }
                if tx == i as i32 && row0.wrapping_add(i as u32) < lim {
                    *dst.add((j as u32).wrapping_mul(stride_col_dst).wrapping_add(i as u32) as usize) = t;
                }
                i += 1;
            }
            j += 1;
        }
    }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w1(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<1, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w1_bf16o(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<1, false, 0, true>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w1_small_k(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<1, true, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w1_small_k_bf16o(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<1, true, 0, true>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w2(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<2, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w3(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<3, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<4, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w5(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<5, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w6(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<6, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w7(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<7, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_w8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { mmvq_w::<8, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g2r4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<2, 4>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g2r8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<2, 8>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g3r4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<3, 4>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g3r8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<3, 8>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g4r4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<4, 4>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g4r8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<4, 8>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g5r4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<5, 4>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g5r8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<5, 8>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g6r4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<6, 4>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g6r8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<6, 8>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g7r4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<7, 4>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g7r8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<7, 8>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g8r4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<8, 4>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_g8r8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, nvb: u32) { let _ = ids; mmvq_g::<8, 8>(vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst, nvb) }
    // WARP-ROW END
    // sample_ratio(uint3), stride_sample_{x,y,dst}, ids_stride.
    // GENERATED KERNELS BEGIN
    #[kernel] pub unsafe fn iq4_xs_mmvq_1(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<1, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_1_bf16o(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<1, false, 0, true>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_1_small_k(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<1, true, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_1_small_k_bf16o(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<1, true, 0, true>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_2(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<2, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_3(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<3, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_4(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<4, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_5(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<5, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_6(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<6, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_7(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<7, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_8(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<8, false, 0, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    // GENERATED KERNELS END
    // gate mutants (never launched by candle)
    #[kernel] pub unsafe fn iq4_xs_mmvq_1_mut1(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<1, false, 1, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_1_mut2(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<1, false, 2, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
    #[kernel] pub unsafe fn iq4_xs_mmvq_1_mut3(vx: *const u8, vy: *const u8, ids: *const i32, _f0: u64, _f1: u64, _f2: u64, _f3: u64, _f4: u64, _glu_op: u32, _glu_limit: f32, dst: *mut f32, ncols_x: u32, ncy_mp: u32, ncy_l: u32, ncy_d: u32, stride_row_x: u32, stride_col_y: u32, stride_col_dst: u32, cr_mp: u32, cr_l: u32, _cr_d: u32, stride_channel_x: u32, stride_channel_y: u32, stride_channel_dst: u32, sr_mp: u32, sr_l: u32, _sr_d: u32, stride_sample_x: u32, stride_sample_y: u32, stride_sample_dst: u32, _ids_stride: u32) { mmvq::<1, false, 3, false>(vx, vy, ids, dst, ncols_x, ncy_mp, ncy_l, ncy_d, stride_row_x, stride_col_y, stride_col_dst, cr_mp, cr_l, stride_channel_x, stride_channel_y, stride_channel_dst, sr_mp, sr_l, stride_sample_x, stride_sample_y, stride_sample_dst) }
}

fn main() {
    std::process::exit(if gate::run() { 0 } else { 1 });
}
