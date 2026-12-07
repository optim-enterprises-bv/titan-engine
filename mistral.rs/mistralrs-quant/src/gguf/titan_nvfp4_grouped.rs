//! NVFP4 expert products of a verification window: the window's (row, expert) tasks grouped by resident slot on the
//! device, then each slot's 16-row weight tiles read once for every task routed to it, on mma.m16n8k16 s8 (the E2M1
//! codes as their doubled int8 values, as ggml's NVFP4 dot). The nibble-to-int8 fragment is Basalt's
//! `nvfp4_frag_s8` (src/kernels/cuda/nvfp4_grouped_mma.cuh, MIT, Copyright (c) 2026 Jesus Gulfo).

use candle_core::cuda::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use candle_core::cuda::{CudaDevice, WrapErr};
use candle_core::Result;

use crate::utils::slice_ptr;

const SRC: &str = r#"
// tasks t < tasks: slot_map[ids[t]] (>= nslots: not resident). ids_src / ids_dst: the resident tasks ordered by
// (slot, task); groups[i]: the i-th non-empty slot as slot << 16 | first << 8 | count, then 0xffffffff to `tasks`
// entries. One block of DISPATCH_THREADS (>= tasks): a task's place is its rank among the others, no serial scan
extern "C" __global__ void titan_nv_dispatch(const unsigned* ids, const unsigned* slot_map, int tasks, int topk,
                                             int per_task, int nslots, unsigned* ids_src, unsigned* ids_dst,
                                             unsigned* groups) {
    __shared__ unsigned slot_of[64], sorted[64], warp_n[2];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    unsigned slot = 0xffffffffu;
    if (tid < tasks) {
        slot = slot_map[ids[tid]];
        if (slot >= (unsigned)nslots) slot = 0xffffffffu;
    }
    slot_of[tid] = slot;
    __syncthreads();
    int pos = -1;
    if (slot != 0xffffffffu) {
        pos = 0;
        for (int t = 0; t < tasks; ++t) {
            const unsigned o = slot_of[t];
            pos += o < slot || (o == slot && t < tid);
        }
        sorted[pos] = slot;
        ids_src[pos] = per_task ? tid : tid / topk;
        ids_dst[pos] = tid;
    }
    const unsigned nres = __syncthreads_count(slot != 0xffffffffu);
    const bool start = tid < (int)nres && (tid == 0 || sorted[tid] != sorted[tid - 1]);
    const unsigned m = __ballot_sync(0xffffffffu, start);
    if (lane == 0) warp_n[wid] = __popc(m);
    __syncthreads();
    const unsigned ng = warp_n[0] + warp_n[1];
    if (start) {
        const unsigned gi = (wid ? warp_n[0] : 0u) + __popc(m & ((1u << lane) - 1u));
        unsigned c = 1;
        while (tid + c < nres && sorted[tid + c] == sorted[tid]) ++c;
        groups[gi] = (sorted[tid] << 16) | ((unsigned)tid << 8) | c;
    }
    if (tid >= (int)ng && tid < tasks) groups[tid] = 0xffffffffu;
}

__device__ __forceinline__ unsigned nv_frag_s8(unsigned q4, int t) {
    const unsigned nibs = (t & 2) ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
    const unsigned sel = (nibs & 0x0Fu) | ((nibs >> 4) & 0xF0u) | ((nibs >> 8) & 0xF00u) | ((nibs >> 12) & 0xF000u);
    const unsigned lo = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const unsigned hi = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    return __byte_perm(lo, hi, 0x3210u | ((sel & 0x8888u) >> 1));
}

// ggml_ue4m3_to_fp32: the UE4M3 value halved, bit 7 ignored, 0x7F as 0
__device__ __forceinline__ float ue4m3_half(unsigned x) {
    x &= 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const unsigned e = x >> 3, m = x & 7u;
    return e ? __int_as_float((int)(((e + 119u) << 23) | (m << 20))) : (float)m * 0.0009765625f;
}

__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ void mma_s8_k16(int (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

// grid (n / 16, tasks): block y is group y, its 16 weight rows split over 4 warps along K (warp w takes the NVFP4
// blocks b = w mod 4), summed in shared memory. out[ids_dst[p] * n + row] for every task p of the group (resident tasks
// only: the others are written by the CPU paths)
extern "C" __global__ void titan_nvfp4_grouped(const unsigned char* w, unsigned long long expert_bytes,
                                               const unsigned char* xq, int q8_row_bytes, const unsigned* ids_src,
                                               const unsigned* ids_dst, const unsigned* groups, float* out, int n,
                                               int k) {
    __shared__ float part[4][32][4];
    const unsigned gp = groups[blockIdx.y];
    if (gp == 0xffffffffu) return;
    const unsigned slot = gp >> 16, first = (gp >> 8) & 0xFFu, cnt = gp & 0xFFu;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 16;
    const int row_bytes = k / 64 * 36, nb = k / 64;
    const unsigned char* wa = w + (unsigned long long)slot * expert_bytes + (unsigned long long)(row0 + g) * row_bytes;
    const unsigned char* wb = wa + 8 * row_bytes;
    for (unsigned c0 = 0; c0 < cnt; c0 += 8) {
        const unsigned cg = c0 + g, ca = c0 + 2 * t, cb = ca + 1;
        const unsigned char* xg = cg < cnt ? xq + (unsigned long long)ids_src[first + cg] * q8_row_bytes : nullptr;
        const unsigned char* xa = ca < cnt ? xq + (unsigned long long)ids_src[first + ca] * q8_row_bytes : nullptr;
        const unsigned char* xb = cb < cnt ? xq + (unsigned long long)ids_src[first + cb] * q8_row_bytes : nullptr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = warp; b < nb; b += 4) {
            const unsigned* ba = (const unsigned*)(wa + b * 36);
            const unsigned* bb = (const unsigned*)(wb + b * 36);
            unsigned qa[4], qbw[4], xw[4];
            const unsigned da = __ldg(ba), db = __ldg(bb);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                qa[s] = __ldg(ba + 1 + 2 * s + (t & 1));
                qbw[s] = __ldg(bb + 1 + 2 * s + (t & 1));
                xw[s] = xg ? __ldg((const unsigned*)(xg + (2 * b + (s >> 1)) * 36 + 4 + 16 * (s & 1) + 4 * t)) : 0u;
            }
            const float d8a0 = xa ? h2f(*(const unsigned short*)(xa + 2 * b * 36)) : 0.0f;
            const float d8a1 = xa ? h2f(*(const unsigned short*)(xa + (2 * b + 1) * 36)) : 0.0f;
            const float d8b0 = xb ? h2f(*(const unsigned short*)(xb + 2 * b * 36)) : 0.0f;
            const float d8b1 = xb ? h2f(*(const unsigned short*)(xb + (2 * b + 1) * 36)) : 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int si[4];
                mma_s8_k16(si, nv_frag_s8(qa[s], t), nv_frag_s8(qbw[s], t), xw[s]);
                const float d4a = ue4m3_half((da >> (8 * s)) & 0xFFu), d4b = ue4m3_half((db >> (8 * s)) & 0xFFu);
                const float d8a = (s >> 1) ? d8a1 : d8a0, d8b = (s >> 1) ? d8b1 : d8b0;
                acc[0] += d8a * d4a * (float)si[0];
                acc[1] += d8b * d4a * (float)si[1];
                acc[2] += d8a * d4b * (float)si[2];
                acc[3] += d8b * d4b * (float)si[3];
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) part[warp][lane][i] = acc[i];
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = (part[0][lane][i] + part[1][lane][i]) + (part[2][lane][i] + part[3][lane][i]);
            if (ca < cnt) {
                float* o = out + (unsigned long long)ids_dst[first + ca] * n + row0 + g;
                o[0] = acc[0];
                o[8] = acc[2];
            }
            if (cb < cnt) {
                float* o = out + (unsigned long long)ids_dst[first + cb] * n + row0 + g;
                o[0] = acc[1];
                o[8] = acc[3];
            }
        }
        __syncthreads();
    }
}
"#;

/// Threads of the dispatch block: at least the most tasks a window has.
const DISPATCH_THREADS: u32 = 64;
/// Most tasks one window groups.
pub(crate) const MAX_TASKS: usize = DISPATCH_THREADS as usize;
/// Weight rows of one block of the grouped kernel (one m16 tile, K split over its 4 warps).
const BLOCK_ROWS: usize = 16;
const BLOCK_THREADS: u32 = 128;
/// Values of one NVFP4 block.
const QK: usize = 64;

fn ptx() -> Result<&'static str> {
    use std::sync::OnceLock;
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    PTX.get_or_init(|| {
        let opts = candle_core::cuda::cudarc::nvrtc::safe::CompileOptions { arch: Some("sm_80"), ..Default::default() };
        candle_core::cuda::cudarc::nvrtc::safe::compile_ptx_with_opts(SRC, opts)
            .map(|p| p.to_src())
            .map_err(|e| format!("{e:?}"))
    })
    .as_ref()
    .map(String::as_str)
    .map_err(|e| candle_core::Error::msg(format!("titan_nvfp4_grouped NVRTC compile failed: {e}")))
}

/// Whether a `[experts, n, k]` NVFP4 stack fits the grouped kernel's tiling.
pub(crate) fn supports(n: usize, k: usize) -> bool {
    n % BLOCK_ROWS == 0 && k % QK == 0
}

/// The grouped window: `xq` the q8_1 input rows (`q8_row_bytes` apart), `ids_ptr` the `tasks` expert ids,
/// `slots_ptr` the resident slots of `expert_bytes` each. Returns `[tasks, n]` f32 with the resident tasks' rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(
    dev: &CudaDevice,
    slots_ptr: u64,
    expert_bytes: usize,
    slot_map: &CudaSlice<u32>,
    nslots: usize,
    xq: &CudaSlice<u8>,
    q8_row_bytes: usize,
    ids_ptr: u64,
    tasks: usize,
    topk: usize,
    per_task: bool,
    n: usize,
    k: usize,
) -> Result<CudaSlice<f32>> {
    let ids_src = unsafe { dev.alloc::<u32>(tasks)? };
    let ids_dst = unsafe { dev.alloc::<u32>(tasks)? };
    let groups = unsafe { dev.alloc::<u32>(tasks)? };
    let out = unsafe { dev.alloc::<f32>(tasks * n)? };
    let (map_ptr, g0) = slice_ptr(slot_map, 0);
    let (src_ptr, g1) = slice_ptr(&ids_src, 0);
    let (dst_ptr, g2) = slice_ptr(&ids_dst, 0);
    let (grp_ptr, g3) = slice_ptr(&groups, 0);
    let (xq_ptr, g4) = slice_ptr(xq, 0);
    let (out_ptr, g5) = slice_ptr(&out, 0);
    let f = dev.get_or_load_custom_func("titan_nv_dispatch", "titan_nvfp4_grouped", ptx()?)?;
    let (tasks_i, topk_i, per_i, ns_i) = (tasks as i32, topk as i32, per_task as i32, nslots as i32);
    let mut b = f.builder();
    b.arg(&ids_ptr).arg(&map_ptr).arg(&tasks_i).arg(&topk_i).arg(&per_i).arg(&ns_i).arg(&src_ptr).arg(&dst_ptr).arg(&grp_ptr);
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (DISPATCH_THREADS, 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(cfg) }.w()?;
    let f = dev.get_or_load_custom_func("titan_nvfp4_grouped", "titan_nvfp4_grouped", ptx()?)?;
    let (eb, qrb, n_i, k_i) = (expert_bytes as u64, q8_row_bytes as i32, n as i32, k as i32);
    let mut b = f.builder();
    b.arg(&slots_ptr).arg(&eb).arg(&xq_ptr).arg(&qrb).arg(&src_ptr).arg(&dst_ptr).arg(&grp_ptr).arg(&out_ptr).arg(&n_i).arg(&k_i);
    let cfg = LaunchConfig { grid_dim: ((n / BLOCK_ROWS) as u32, tasks as u32, 1), block_dim: (BLOCK_THREADS, 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(cfg) }.w()?;
    drop((g0, g1, g2, g3, g4, g5));
    Ok(out)
}
