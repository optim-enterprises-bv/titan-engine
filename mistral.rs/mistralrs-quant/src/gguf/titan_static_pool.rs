//! A CUDA memory pool of its own for titan's long-lived buffers (tiered expert slots, KV caches).
//!
//! They used to come from the device's default stream-ordered pool, which also serves every step's temporaries.
//! Resizing them (dynamic KV / expert demotion) left their old blocks as holes between temporaries that the pool
//! could neither hand back to the driver nor fit larger allocations into: 2 GiB reserved and unused, and a 47k prompt
//! ran out of memory. Here they sit apart, and with the pool's release threshold at 0 a freed buffer goes back to
//! the driver at the next synchronisation, where any allocation can take it. A `CudaSlice` from this pool is freed
//! as any other (`cuMemFreeAsync` returns the block to the pool it came from).

use candle_core::cuda::cudarc::driver::{sys, CudaSlice, DeviceRepr, ValidAsZeroBits};
use candle_core::cuda::{CudaDevice, WrapErr};
use candle_core::Result;
use std::collections::HashMap;
use std::sync::Mutex;

struct Pool(sys::CUmemoryPool);
unsafe impl Send for Pool {}

static POOLS: Mutex<Option<HashMap<i32, Pool>>> = Mutex::new(None);

fn pool(dev: &CudaDevice) -> Result<sys::CUmemoryPool> {
    let stream = dev.cuda_stream();
    let ctx = stream.context();
    ctx.bind_to_thread().w()?;
    let ordinal = ctx.cu_device();
    let mut g = POOLS.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(p) = map.get(&ordinal) {
        return Ok(p.0);
    }
    let mut props: sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
    props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.__bindgen_anon_1.id = ordinal;
    let mut p: sys::CUmemoryPool = std::ptr::null_mut();
    unsafe { sys::cuMemPoolCreate(&mut p, &props) }.result().w()?;
    // release threshold 0 (the default): freed memory returns to the driver at the next sync
    map.insert(ordinal, Pool(p));
    tracing::info!("titan: long-lived buffers (expert slots, KV) get their own CUDA memory pool");
    Ok(p)
}

/// `n` zeroed elements from the long-lived pool, freed like any `CudaSlice`.
pub fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(dev: &CudaDevice, n: usize) -> Result<CudaSlice<T>> {
    let p = pool(dev)?;
    let stream = dev.cuda_stream();
    let bytes = (n * std::mem::size_of::<T>()).max(1);
    let mut ptr: sys::CUdeviceptr = 0;
    unsafe { sys::cuMemAllocFromPoolAsync(&mut ptr, bytes, p, stream.cu_stream()) }.result().w()?;
    unsafe { sys::cuMemsetD8Async(ptr, 0, bytes, stream.cu_stream()) }.result().w()?;
    Ok(unsafe { stream.upgrade_device_ptr::<T>(ptr, n) })
}

/// Return the long-lived pool's unused memory to the driver now (after a sync).
pub fn trim(dev: &CudaDevice) {
    if let Ok(p) = pool(dev) {
        let _ = dev.cuda_stream().synchronize();
        unsafe {
            let _ = sys::cuMemPoolTrimTo(p, 0);
        }
    }
}

/// Expert slots at a fixed device address: a virtual range reserved once for the planned slots and backed by
/// physical chunks only up to the bytes in use, so shrinking and growing it keeps captured kernel arguments valid.
pub struct FixedSlots {
    slice: std::mem::ManuallyDrop<CudaSlice<u8>>,
    va: sys::CUdeviceptr,
    reserved: usize,
    gran: usize,
    chunks: Vec<sys::CUmemGenericAllocationHandle>,
    ordinal: i32,
    stream: std::sync::Arc<candle_core::cuda::cudarc::driver::CudaStream>,
}

unsafe impl Send for FixedSlots {}
unsafe impl Sync for FixedSlots {}

impl FixedSlots {
    fn prop(ordinal: i32) -> sys::CUmemAllocationProp {
        let mut p: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        p.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.__bindgen_anon_1.id = ordinal;
        p
    }

    /// `bytes` reserved and mapped, zeroed.
    pub fn new(dev: &CudaDevice, bytes: usize) -> Result<Self> {
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        ctx.bind_to_thread().w()?;
        let ordinal = ctx.cu_device();
        let prop = Self::prop(ordinal);
        let mut gran = 0usize;
        unsafe {
            sys::cuMemGetAllocationGranularity(&mut gran, &prop, sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        }
        .result()
        .w()?;
        let reserved = bytes.max(1).next_multiple_of(gran);
        let mut va: sys::CUdeviceptr = 0;
        unsafe { sys::cuMemAddressReserve(&mut va, reserved, gran, 0, 0) }.result().w()?;
        let slice = unsafe { stream.upgrade_device_ptr::<u8>(va, bytes.max(1)) };
        let mut me = Self { slice: std::mem::ManuallyDrop::new(slice), va, reserved, gran, chunks: Vec::new(), ordinal, stream };
        me.resize(bytes)?;
        Ok(me)
    }

    /// Bytes backed by device memory.
    pub fn mapped(&self) -> usize {
        self.chunks.len() * self.gran
    }

    /// Back the first `bytes` (rounded up to the granularity) and release the chunks past them. Chunks mapped here
    /// are zeroed on the stream; the caller has no work in flight on released ones (they are unmapped after a sync).
    pub fn resize(&mut self, bytes: usize) -> Result<()> {
        let want = bytes.min(self.reserved).div_ceil(self.gran);
        if want < self.chunks.len() {
            self.stream.synchronize().w()?;
            while self.chunks.len() > want {
                let i = self.chunks.len() - 1;
                let at = self.va + (i * self.gran) as u64;
                unsafe { sys::cuMemUnmap(at, self.gran) }.result().w()?;
                unsafe { sys::cuMemRelease(self.chunks.pop().unwrap()) }.result().w()?;
            }
            return Ok(());
        }
        let prop = Self::prop(self.ordinal);
        let first = self.chunks.len();
        while self.chunks.len() < want {
            let i = self.chunks.len();
            let at = self.va + (i * self.gran) as u64;
            let mut h: sys::CUmemGenericAllocationHandle = 0;
            unsafe { sys::cuMemCreate(&mut h, self.gran, &prop, 0) }.result().w()?;
            if let Err(e) = unsafe { sys::cuMemMap(at, self.gran, 0, h, 0) }.result() {
                unsafe { sys::cuMemRelease(h) };
                return Err(e).w();
            }
            self.chunks.push(h);
        }
        if want > first {
            let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
            access.location = prop.location;
            access.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            let (at, len) = (self.va + (first * self.gran) as u64, (want - first) * self.gran);
            unsafe { sys::cuMemSetAccess(at, len, &access, 1) }.result().w()?;
            unsafe { sys::cuMemsetD8Async(at, 0, len, self.stream.cu_stream()) }.result().w()?;
        }
        Ok(())
    }
}

impl std::ops::Deref for FixedSlots {
    type Target = CudaSlice<u8>;
    fn deref(&self) -> &CudaSlice<u8> {
        &self.slice
    }
}

impl std::ops::DerefMut for FixedSlots {
    fn deref_mut(&mut self) -> &mut CudaSlice<u8> {
        &mut self.slice
    }
}

impl Drop for FixedSlots {
    fn drop(&mut self) {
        let _ = self.stream.context().bind_to_thread();
        let _ = self.stream.synchronize();
        // the range is not the slice's to free
        let _ = unsafe { std::mem::ManuallyDrop::take(&mut self.slice) }.leak();
        for (i, h) in self.chunks.drain(..).enumerate() {
            unsafe {
                sys::cuMemUnmap(self.va + (i * self.gran) as u64, self.gran);
                sys::cuMemRelease(h);
            }
        }
        unsafe { sys::cuMemAddressFree(self.va, self.reserved) };
    }
}
