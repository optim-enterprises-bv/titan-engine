//! Tensor-core expert products of a verification window: the window's (row, expert) tasks are grouped by resident
//! slot on the device (graph-capturable, no host round trip), then one grouped MMQ launch over the resident slots.

use candle_core::cuda::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use candle_core::cuda::{CudaDevice, WrapErr};
use candle_core::Result;

use crate::utils::slice_ptr;

const SRC: &str = r#"
// tasks t < tasks: slot_map[ids[t]] (>= nslots: not resident). bounds[s]: first dispatch row of slot s, bounds[nslots]
// the count; dispatch rows of a slot are its tasks in task order; rows past the count read input row 0 and are unused
extern "C" __global__ void titan_moe_dispatch(const unsigned* ids, const unsigned* slot_map, int tasks, int topk,
                                              int per_task, int nslots, unsigned* ids_src, unsigned* ids_dst,
                                              unsigned* bounds) {
    extern __shared__ unsigned sh[];
    const int tid = threadIdx.x;
    for (int s = tid; s <= nslots; s += blockDim.x) sh[s] = 0;
    __syncthreads();
    unsigned slot = 0xffffffffu;
    if (tid < tasks) {
        slot = slot_map[ids[tid]];
        if (slot < (unsigned)nslots) atomicAdd(&sh[slot + 1], 1u); else slot = 0xffffffffu;
    }
    __syncthreads();
    if (tid == 0) {
        unsigned acc = 0;
        for (int s = 0; s <= nslots; ++s) { acc += sh[s]; sh[s] = acc; }
    }
    __syncthreads();
    for (int s = tid; s <= nslots; s += blockDim.x) bounds[s] = sh[s];
    if (slot != 0xffffffffu) {
        unsigned r = 0;
        for (int t = 0; t < tid; ++t) r += slot_map[ids[t]] == slot;
        const unsigned pos = sh[slot] + r;
        ids_src[pos] = per_task ? tid : tid / topk;
        ids_dst[pos] = tid;
    }
    for (int p = (int)sh[nslots] + tid; p < tasks; p += blockDim.x) { ids_src[p] = 0; ids_dst[p] = 0; }
}
"#;

/// Threads of the dispatch block: at least the most tasks a window has.
const DISPATCH_THREADS: u32 = 64;

fn ptx() -> Result<&'static str> {
    use std::sync::OnceLock;
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    PTX.get_or_init(|| {
        candle_core::cuda::cudarc::nvrtc::safe::compile_ptx_with_opts(SRC, Default::default())
            .map(|p| p.to_src())
            .map_err(|e| format!("{e:?}"))
    })
    .as_ref()
    .map(String::as_str)
    .map_err(|e| candle_core::Error::msg(format!("titan_verify_mmq NVRTC compile failed: {e}")))
}

/// Most tasks one dispatch groups.
pub(crate) const MAX_TASKS: usize = DISPATCH_THREADS as usize;

/// The dispatch tables of `tasks` tasks over `nslots` resident slots: (ids_src, ids_dst, bounds).
pub(crate) fn dispatch(
    dev: &CudaDevice,
    ids_ptr: u64,
    slot_map: &CudaSlice<u32>,
    tasks: usize,
    topk: usize,
    per_task: bool,
    nslots: usize,
) -> Result<(CudaSlice<u32>, CudaSlice<u32>, CudaSlice<u32>)> {
    let ids_src = unsafe { dev.alloc::<u32>(tasks)? };
    let ids_dst = unsafe { dev.alloc::<u32>(tasks)? };
    let bounds = unsafe { dev.alloc::<u32>(nslots + 1)? };
    let f = dev.get_or_load_custom_func("titan_moe_dispatch", "titan_verify_mmq", ptx()?)?;
    let (map_ptr, g0) = slice_ptr(slot_map, 0);
    let (src_ptr, g1) = slice_ptr(&ids_src, 0);
    let (dst_ptr, g2) = slice_ptr(&ids_dst, 0);
    let (b_ptr, g3) = slice_ptr(&bounds, 0);
    let (tasks_i, topk_i, per_i, ns_i) = (tasks as i32, topk as i32, per_task as i32, nslots as i32);
    let mut b = f.builder();
    b.arg(&ids_ptr).arg(&map_ptr).arg(&tasks_i).arg(&topk_i).arg(&per_i).arg(&ns_i).arg(&src_ptr).arg(&dst_ptr).arg(&b_ptr);
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (DISPATCH_THREADS, 1, 1), shared_mem_bytes: ((nslots + 1) * 4) as u32 };
    unsafe { b.launch(cfg) }.w()?;
    drop((g0, g1, g2, g3));
    Ok((ids_src, ids_dst, bounds))
}
