use crate::backend::{BackendDevice, BackendStorage};
use crate::{CpuStorage, CpuStorageRef, DType, Layout, Result, Shape};
pub use candle_kernels as kernels;
pub use cudarc;
use cudarc::driver::CudaFunction;
use float8::F8E4M3;
use half::{bf16, f16};
use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use super::{CudaError, CudaStorage, CudaStorageSlice, WrapErr};

/// Device-to-device copies up to this size run as a copy kernel instead of on the copy engine.
const SMALL_DTOD_BYTES: usize = 256 << 10;

/// Unique identifier for cuda devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    fn new() -> Self {
        // https://users.rust-lang.org/t/idiomatic-rust-way-to-generate-unique-id/33805
        use std::sync::atomic;
        static COUNTER: atomic::AtomicUsize = atomic::AtomicUsize::new(1);
        Self(COUNTER.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

#[cfg(feature = "cublas")]
struct CudaRng(cudarc::curand::CudaRng);
#[cfg(feature = "cublas")]
unsafe impl Send for CudaRng {}

const CUDA_GRAPH_HTOD_CACHE_MAX_BYTES: usize = 4096;

type CudaGraphHtodCacheKey = (DeviceId, TypeId, Vec<u8>);
type CudaGraphHtodCache = HashMap<CudaGraphHtodCacheKey, Box<dyn Any>>;

/// Device bytes per chunk of the layout-descriptor arena.
const INFO_ARENA_CHUNK: usize = 256 << 10;
/// Arena chunks per device before it is recycled (attention layouts change every step).
const INFO_ARENA_MAX_CHUNKS: usize = 16;
/// Alignment of arena entries.
const INFO_ARENA_ALIGN: usize = 16;

/// Uploaded dims / strides descriptors, in plain `cuMemAlloc` chunks: outside the stream-ordered pool, so the
/// long-lived entries pin none of its segments.
#[derive(Default)]
struct InfoArena {
    map: HashMap<(TypeId, Vec<u8>), u64>,
    chunks: Vec<u64>,
    chunk: usize,
    used: usize,
}

static INFO_ARENAS: std::sync::LazyLock<Mutex<HashMap<DeviceId, InfoArena>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// A kernel's dims / strides descriptor on the device: an arena entry, or (inside a graph capture) its own slice.
pub enum InfoBuf<T> {
    Slice(cudarc::driver::CudaSlice<T>),
    Arena(u64, std::marker::PhantomData<T>),
}

unsafe impl<'a, 'b: 'a, T> cudarc::driver::PushKernelArg<&'b InfoBuf<T>> for cudarc::driver::LaunchArgs<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b InfoBuf<T>) -> &mut Self {
        match arg {
            InfoBuf::Slice(s) => self.arg(s),
            InfoBuf::Arena(p, _) => self.arg(p),
        }
    }
}

thread_local! {
    /// The stream this thread's launches, allocations and copies go to inside `CudaDevice::fork` (else the device's own).
    static SIDE_STREAM: Cell<Option<&'static Arc<cudarc::driver::CudaStream>>> = const { Cell::new(None) };
    static CUDA_GRAPH_HTOD_CACHE: RefCell<CudaGraphHtodCache> =
        RefCell::new(HashMap::new());
    static CUDA_GRAPH_HTOD_CACHE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

fn active(own: &Arc<cudarc::driver::CudaStream>) -> &Arc<cudarc::driver::CudaStream> {
    SIDE_STREAM.with(|c| c.get()).unwrap_or(own)
}

/// After a branch uploaded an entry of a cache both streams read: wait for it (first sight of a shape, never captured).
fn sync_shared_upload() -> Result<()> {
    if let Some(side) = SIDE_STREAM.with(|c| c.get()) {
        side.synchronize().w()?;
    }
    Ok(())
}

/// Side streams by device (one per device, created on first use, never freed).
static SIDE_STREAMS: std::sync::LazyLock<Mutex<HashMap<DeviceId, &'static Arc<cudarc::driver::CudaStream>>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// A branch `CudaDevice::fork` started: the device stream waits for it in `join` (or on drop).
#[must_use]
pub struct Fork {
    main: Arc<cudarc::driver::CudaStream>,
    done: cudarc::driver::sys::CUevent,
    /// tensors the branch reads or writes: kept alive (their memory unfreed) until the join
    keep: Vec<crate::Tensor>,
}

impl Fork {
    /// Order the device stream after the branch.
    pub fn join(mut self) -> Result<()> {
        self.wait()
    }

    fn wait(&mut self) -> Result<()> {
        use cudarc::driver::sys;
        if self.done.is_null() {
            return Ok(());
        }
        let r = unsafe { sys::cuStreamWaitEvent(self.main.cu_stream(), self.done, 0) };
        unsafe { sys::cuEventDestroy_v2(self.done) };
        self.done = std::ptr::null_mut();
        self.keep.clear();
        if r != sys::CUresult::CUDA_SUCCESS {
            crate::bail!("fork join: {r:?}");
        }
        Ok(())
    }
}

impl Drop for Fork {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

#[must_use]
pub struct CudaGraphHtodCacheGuard;

impl Drop for CudaGraphHtodCacheGuard {
    fn drop(&mut self) {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| {
            debug_assert!(depth.get() > 0);
            depth.set(depth.get().saturating_sub(1));
        });
    }
}

pub struct ModuleStore {
    mdls: [Option<Arc<cudarc::driver::CudaModule>>; kernels::ALL_IDS.len()],
}

#[derive(Clone)]
pub struct CudaDevice {
    id: DeviceId,
    context: Arc<cudarc::driver::CudaContext>,
    modules: Arc<std::sync::RwLock<ModuleStore>>,
    custom_modules: Arc<std::sync::RwLock<HashMap<String, Arc<cudarc::driver::CudaModule>>>>,
    stream: Arc<cudarc::driver::CudaStream>,
    #[cfg(feature = "cublas")]
    pub(crate) blas: Arc<cudarc::cublas::CudaBlas>,
    #[cfg(feature = "cublas")]
    curand: Arc<Mutex<CudaRng>>,
    /// titan noblas: (seed, next Philox counter) of rand_uniform / rand_normal
    #[cfg(not(feature = "cublas"))]
    philox: Arc<Mutex<(u64, u64)>>,
    seed_value: Arc<RwLock<u64>>,
}

impl std::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CudaDevice({:?})", self.id)
    }
}

impl CudaDevice {
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn alloc<T: cudarc::driver::DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        match active(&self.stream).alloc::<T>(len) {
            Err(e) if is_oom(&e) && self.trim_pool_after_oom() => active(&self.stream).alloc::<T>(len).w(),
            r => r.w(),
        }
    }

    pub fn alloc_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        match active(&self.stream).alloc_zeros::<T>(len) {
            Err(e) if is_oom(&e) && self.trim_pool_after_oom() => active(&self.stream).alloc_zeros::<T>(len).w(),
            r => r.w(),
        }
    }

    /// After an allocation ran out of memory: wait for the stream, then hand the stream-ordered pool's unused
    /// reservations back to the driver, so the retry reserves fresh memory where the pool's free fragments were too
    /// small for it (the device itself being full). Not while a graph is captured, where the stream cannot wait.
    fn trim_pool_after_oom(&self) -> bool {
        use cudarc::driver::sys;
        if self.cuda_graph_capture_active() || self.stream.synchronize().is_err() {
            return false;
        }
        let mut pool = std::ptr::null_mut();
        unsafe {
            sys::cuDeviceGetMemPool(&mut pool, self.stream.context().cu_device()) == sys::CUresult::CUDA_SUCCESS
                && sys::cuMemPoolTrimTo(pool, 0) == sys::CUresult::CUDA_SUCCESS
        }
    }

    pub fn enable_cuda_graph_htod_cache(&self) -> CudaGraphHtodCacheGuard {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| depth.set(depth.get() + 1));
        CudaGraphHtodCacheGuard
    }

    pub fn memcpy_htod<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            return self.memcpy_htod_capture_cached(src, dst);
        }
        active(&self.stream).memcpy_htod(src, dst).w()
    }

    pub fn clone_dtoh<T: cudarc::driver::DeviceRepr, Src: cudarc::driver::DevicePtr<T>>(
        &self,
        src: &Src,
    ) -> Result<Vec<T>> {
        active(&self.stream).clone_dtoh(src).w()
    }

    pub fn memcpy_dtod<
        T,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        let bytes = src.len() * std::mem::size_of::<T>();
        if bytes == 0 || bytes > SMALL_DTOD_BYTES || dst.len() < src.len() {
            return active(&self.stream).memcpy_dtod(src, dst).w();
        }
        let (s, _gs) = src.device_ptr(active(&self.stream));
        let (d, _gd) = dst.device_ptr_mut(active(&self.stream));
        self.copy_dtod_raw(d, s, bytes)
    }

    /// Copy `bytes` from device address `src` to `dst` on the stream: small copies as a kernel (a copy-engine
    /// node costs ~3 us in a graph, a copy kernel ~0.7 us), large ones on the copy engine.
    pub fn copy_dtod_raw(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        if bytes == 0 {
            return Ok(());
        }
        if bytes > SMALL_DTOD_BYTES {
            let r = unsafe { cudarc::driver::result::memcpy_dtod_async(dst, src, bytes, active(&self.stream).cu_stream()) };
            return r.w();
        }
        let wide = bytes % 4 == 0 && src % 4 == 0 && dst % 4 == 0;
        let (name, n) = if wide { ("copy2d_u32", (bytes / 4) as u32) } else { ("copy2d_u8", bytes as u32) };
        let func = self.get_or_load_func(name, &kernels::FILL)?;
        let one = 1u32;
        let mut b = func.builder();
        b.arg(&src).arg(&dst).arg(&one).arg(&n).arg(&n).arg(&n);
        unsafe { b.launch(LaunchConfig::for_num_elems(n)) }.w()?;
        Ok(())
    }

    pub fn memcpy_dtoh<
        T: cudarc::driver::DeviceRepr,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::HostSlice<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        active(&self.stream).memcpy_dtoh(src, dst).w()
    }

    pub fn clone_htod<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            return self.clone_htod_capture_cached(src);
        }
        active(&self.stream).clone_htod(src).w()
    }

    /// `clone_htod` for a kernel's dims / strides descriptor (read-only on the device): each distinct one is uploaded
    /// once, so an eager launch needs no host-to-device copy between dependent kernels. Graph captures keep their own.
    pub fn clone_htod_info<T: cudarc::driver::DeviceRepr + 'static>(&self, src: &[T]) -> Result<InfoBuf<T>> {
        let byte_len = std::mem::size_of_val(src);
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            // read in place: a cloned CudaSlice is a device copy, i.e. an allocation and a copy node per kernel in a graph
            if let Some(p) = self.cached_htod_ptr(src)? {
                return Ok(InfoBuf::Arena(p, std::marker::PhantomData));
            }
        }
        if cuda_graph_htod_cache_enabled() || src.is_empty() || byte_len > CUDA_GRAPH_HTOD_CACHE_MAX_BYTES {
            return Ok(InfoBuf::Slice(self.clone_htod(src)?));
        }
        use cudarc::driver::sys;
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), byte_len) };
        let mut arenas = INFO_ARENAS.lock().expect("info arena poisoned");
        let arena = arenas.entry(self.id).or_default();
        let key = (TypeId::of::<T>(), bytes.to_vec());
        if let Some(&p) = arena.map.get(&key) {
            return Ok(InfoBuf::Arena(p, std::marker::PhantomData));
        }
        let need = byte_len.next_multiple_of(INFO_ARENA_ALIGN);
        if arena.chunks.is_empty() || arena.used + need > INFO_ARENA_CHUNK {
            arena.chunk += 1;
            arena.used = 0;
            if arena.chunk >= INFO_ARENA_MAX_CHUNKS {
                // recycle: the stream drains past every kernel that read an entry first
                self.stream.synchronize().w()?;
                arena.map.clear();
                arena.chunk = 0;
            }
            if arena.chunk >= arena.chunks.len() {
                self.stream.context().bind_to_thread().w()?;
                let mut p = 0;
                let r = unsafe { sys::cuMemAlloc_v2(&mut p, INFO_ARENA_CHUNK) };
                if r != sys::CUresult::CUDA_SUCCESS {
                    crate::bail!("info arena alloc: {r:?}");
                }
                arena.chunks.push(p);
                arena.chunk = arena.chunks.len() - 1;
            }
        }
        let p = arena.chunks[arena.chunk] + arena.used as u64;
        arena.used += need;
        // pageable source: staged by the driver before the call returns, ordered before the kernel on the stream
        let r = unsafe { sys::cuMemcpyHtoDAsync_v2(p, bytes.as_ptr().cast(), byte_len, active(&self.stream).cu_stream()) };
        if r != sys::CUresult::CUDA_SUCCESS {
            crate::bail!("info arena upload: {r:?}");
        }
        sync_shared_upload()?;
        arena.map.insert(key, p);
        Ok(InfoBuf::Arena(p, std::marker::PhantomData))
    }

    fn memcpy_htod_capture_cached<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        assert!(dst.len() >= src.len());
        if let Some(cached) = self.cached_htod_slice(src)? {
            return active(&self.stream).memcpy_dtod(&cached, dst).w();
        }
        active(&self.stream).memcpy_htod(src, dst).w()
    }

    fn clone_htod_capture_cached<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        if let Some(cached) = self.cached_htod_slice(src)? {
            return Ok(cached);
        }
        active(&self.stream).clone_htod(src).w()
    }

    fn cached_htod_slice<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<Option<cudarc::driver::CudaSlice<T>>> {
        let (src_slice, _sync) = unsafe { src.stream_synced_slice(&self.stream) };
        let byte_len = std::mem::size_of_val(src_slice);
        if byte_len > CUDA_GRAPH_HTOD_CACHE_MAX_BYTES {
            if self.cuda_graph_capture_active() {
                crate::bail!("CUDA graph capture cannot upload uncached host data");
            }
            return Ok(None);
        }

        let bytes =
            unsafe { std::slice::from_raw_parts(src_slice.as_ptr().cast::<u8>(), byte_len) }
                .to_vec();
        let key = (self.id, TypeId::of::<T>(), bytes);
        if let Some(cached) = CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow().get(&key).and_then(|cached| {
                cached
                    .downcast_ref::<cudarc::driver::CudaSlice<T>>()
                    .cloned()
            })
        }) {
            return Ok(Some(cached));
        }
        if self.cuda_graph_capture_active() {
            crate::bail!("CUDA graph capture missing cached host data");
        }

        let cached = active(&self.stream).clone_htod(src).w()?;
        sync_shared_upload()?;
        CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow_mut().insert(key, Box::new(cached.clone()));
        });
        Ok(Some(cached))
    }

    /// Device address of the graph-capture cache's copy of `src`, uploaded on first sight (never inside a capture); the
    /// cache keeps every entry for the thread's life, so captured kernels may read it in place.
    fn cached_htod_ptr<T: cudarc::driver::DeviceRepr + 'static>(&self, src: &[T]) -> Result<Option<u64>> {
        use cudarc::driver::DevicePtr;
        let byte_len = std::mem::size_of_val(src);
        if byte_len > CUDA_GRAPH_HTOD_CACHE_MAX_BYTES {
            return Ok(None);
        }
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), byte_len) }.to_vec();
        let key = (self.id, TypeId::of::<T>(), bytes);
        let hit = CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow().get(&key).and_then(|c| c.downcast_ref::<cudarc::driver::CudaSlice<T>>()).map(|s| s.device_ptr(&self.stream).0)
        });
        if hit.is_some() {
            return Ok(hit);
        }
        if self.cuda_graph_capture_active() {
            crate::bail!("CUDA graph capture missing cached host data");
        }
        let cached = active(&self.stream).clone_htod(src).w()?;
        sync_shared_upload()?;
        let p = cached.device_ptr(active(&self.stream)).0;
        CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow_mut().insert(key, Box::new(cached));
        });
        Ok(Some(p))
    }

    fn cuda_graph_capture_active(&self) -> bool {
        matches!(
            self.stream.capture_status(),
            Ok(status) if status != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        )
    }
}

fn is_oom(e: &cudarc::driver::DriverError) -> bool {
    e.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
}

fn cuda_graph_htod_cache_enabled() -> bool {
    CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| depth.get() > 0)
}

pub struct CudaFunc {
    func: CudaFunction,
    stream: Arc<cudarc::driver::CudaStream>,
}

impl std::ops::Deref for CudaFunc {
    type Target = CudaFunction;

    fn deref(&self) -> &Self::Target {
        &self.func
    }
}

impl CudaFunc {
    pub fn into_cuda_function(self) -> CudaFunction {
        self.func
    }
}

#[macro_export]
macro_rules! builder_arg {
    ($b:ident, $($arg:expr),*) => {
        $(
            let __arg = $arg;
            $b.arg(&__arg);
        )*
    };
}

impl CudaFunc {
    pub fn builder(&self) -> cudarc::driver::LaunchArgs<'_> {
        active(&self.stream).launch_builder(&self.func)
    }
}

impl CudaDevice {
    pub fn cuda_stream(&self) -> Arc<cudarc::driver::CudaStream> {
        active(&self.stream).clone()
    }

    /// Launch `f`'s work on a side stream that starts after everything queued on the device stream so far (inside a
    /// graph capture: a parallel branch). `f` returns the tensors to keep alive until `Fork::join`, which orders the
    /// device stream after the branch: its outputs must live in memory allocated before the fork, and every buffer the
    /// branch allocates must be dropped inside `f` (a later free would land on the side stream unjoined).
    pub fn fork(&self, keep: Vec<crate::Tensor>, f: impl FnOnce() -> Result<()>) -> Result<Fork> {
        use cudarc::driver::sys;
        if SIDE_STREAM.with(|c| c.get()).is_some() {
            crate::bail!("fork: nested forks are not supported");
        }
        let side = {
            let mut m = SIDE_STREAMS.lock().expect("side streams poisoned");
            match m.get(&self.id) {
                Some(s) => *s,
                None => {
                    let s: &'static Arc<cudarc::driver::CudaStream> = Box::leak(Box::new(self.context.new_stream().w()?));
                    m.insert(self.id, s);
                    s
                }
            }
        };
        let event = || -> Result<sys::CUevent> {
            let mut e = std::ptr::null_mut();
            let r = unsafe { sys::cuEventCreate(&mut e, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
            if r != sys::CUresult::CUDA_SUCCESS {
                crate::bail!("fork event: {r:?}");
            }
            Ok(e)
        };
        let check = |r: sys::CUresult| -> Result<()> {
            if r != sys::CUresult::CUDA_SUCCESS {
                crate::bail!("fork: {r:?}");
            }
            Ok(())
        };
        let start = event()?;
        check(unsafe { sys::cuEventRecord(start, self.stream.cu_stream()) })?;
        check(unsafe { sys::cuStreamWaitEvent(side.cu_stream(), start, 0) })?;
        unsafe { sys::cuEventDestroy_v2(start) };
        SIDE_STREAM.with(|c| c.set(Some(side)));
        let r = f();
        SIDE_STREAM.with(|c| c.set(None));
        let done = event()?;
        check(unsafe { sys::cuEventRecord(done, side.cu_stream()) })?;
        let fork = Fork { main: self.stream.clone(), done, keep };
        r.map(|()| fork)
    }

    /// When turned on, all cuda tensors **created after calling this function** will
    /// not track uses via cuda events.
    ///
    /// # Safety
    ///
    /// It is up to the user to ensure proper synchronization between multiple streams:
    /// - Ensure that no tensor is freed before a use on another stream is finished.
    /// - Ensure that a tensor is not used on another stream before allocation on the
    ///   allocating stream finishes.
    /// - Ensure that a tensor is not written two concurrently by multiple streams.
    pub unsafe fn disable_event_tracking(&self) {
        self.context.disable_event_tracking()
    }

    pub fn is_event_tracking(&self) -> bool {
        self.context.is_event_tracking()
    }

    #[cfg(all(feature = "ug", not(target_arch = "wasm32")))]
    pub fn compile(
        &self,
        func_name: &'static str,
        kernel: candle_ug::lang::ssa::Kernel,
    ) -> Result<CudaFunc> {
        let mut buf = vec![];
        candle_ug::cuda::code_gen::gen(&mut buf, func_name, &kernel)?;
        let cuda_code = String::from_utf8(buf)?;
        let opts = cudarc::nvrtc::CompileOptions {
            use_fast_math: Some(true),
            ..Default::default()
        };
        let ptx = cudarc::nvrtc::safe::compile_ptx_with_opts(cuda_code, opts).w()?;
        let module = self.context.load_module(ptx).w()?;
        let func = module.load_function(func_name).w()?;
        Ok(CudaFunc {
            func,
            stream: self.stream.clone(),
        })
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    pub fn get_or_load_custom_func(
        &self,
        fn_name: &str,
        module_name: &str,
        ptx: &str,
    ) -> Result<CudaFunc> {
        ktrace(module_name, fn_name);
        let ms = self.custom_modules.read().unwrap();
        if let Some(mdl) = ms.get(module_name).as_ref() {
            let func = mdl.load_function(fn_name).w()?;
            l1_carveout(&func);
            return Ok(CudaFunc {
                func,
                stream: self.stream.clone(),
            });
        }
        drop(ms);
        let mut ms = self.custom_modules.write().unwrap();
        let cuda_module = pdl_load(&self.context, ptx)?;
        ms.insert(module_name.to_string(), cuda_module.clone());
        let func = cuda_module.load_function(fn_name).w()?;
        l1_carveout(&func);
        Ok(CudaFunc {
            func,
            stream: self.stream.clone(),
        })
    }

    pub fn get_or_load_func(&self, fn_name: &str, mdl: &kernels::Module) -> Result<CudaFunc> {
        ktrace(&format!("{:?}", kernels::ALL_IDS[mdl.index()]), fn_name);
        let ms = self.modules.read().unwrap();
        if let Some(mdl) = ms.mdls[mdl.index()].as_ref() {
            let func = mdl.load_function(fn_name).w()?;
            l1_carveout(&func);
            return Ok(CudaFunc {
                func,
                stream: self.stream.clone(),
            });
        }
        drop(ms);
        let mut ms = self.modules.write().unwrap();
        let cuda_module = pdl_load(&self.context, mdl.ptx())?;
        ms.mdls[mdl.index()] = Some(cuda_module.clone());
        let func = cuda_module.load_function(fn_name).w()?;
        l1_carveout(&func);
        Ok(CudaFunc {
            func,
            stream: self.stream.clone(),
        })
    }

    #[cfg(feature = "cublas")]
    pub fn cublas_handle(&self) -> Arc<cudarc::cublas::CudaBlas> {
        self.blas.clone()
    }

    /// titan noblas: the Philox (seed, counter offset) for a fill that consumes `counters` counters, advancing the
    /// device's counter past them (so successive fills continue one stream, as cuRAND's generator does).
    #[cfg(not(feature = "cublas"))]
    pub(crate) fn philox_take(&self, counters: u64) -> (u64, u64) {
        let mut g = self.philox.lock().unwrap();
        let out = *g;
        g.1 = g.1.wrapping_add(counters);
        out
    }

    /// Streaming multiprocessors of the device (the titan noblas GEMM planner sizes grids by it).
    pub fn sm_count(&self) -> i64 {
        static SMS: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        *SMS.get_or_init(|| {
            self.context
                .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .map(|v| v as i64)
                .unwrap_or(60)
        })
    }
}

impl CudaDevice {
    pub fn new_with_stream(ordinal: usize) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        let stream = context.new_stream().w()?;
        Self::from_context_and_stream(context, stream)
    }

    fn from_context_and_stream(
        context: Arc<cudarc::driver::CudaContext>,
        stream: Arc<cudarc::driver::CudaStream>,
    ) -> Result<Self> {
        #[cfg(feature = "cublas")]
        let blas = cudarc::cublas::CudaBlas::new(stream.clone()).w()?;
        #[cfg(feature = "cublas")]
        let curand = cudarc::curand::CudaRng::new(299792458, stream.clone()).w()?;
        if gemmlog_on() {
            gemmlog(format_args!("R init seed=299792458 cublas={}", cfg!(feature = "cublas")));
        }
        let module_store = ModuleStore {
            mdls: [const { None }; kernels::ALL_IDS.len()],
        };
        Ok(Self {
            id: DeviceId::new(),
            context,
            stream,
            #[cfg(feature = "cublas")]
            blas: Arc::new(blas),
            #[cfg(feature = "cublas")]
            curand: Arc::new(Mutex::new(CudaRng(curand))),
            #[cfg(not(feature = "cublas"))]
            philox: Arc::new(Mutex::new((299792458, 0))),
            modules: Arc::new(std::sync::RwLock::new(module_store)),
            custom_modules: Arc::new(std::sync::RwLock::new(HashMap::new())),
            seed_value: Arc::new(RwLock::new(299792458)),
        })
    }
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;

    fn new(ordinal: usize) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        let stream = context.per_thread_stream();
        Self::from_context_and_stream(context, stream)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        // We do not call set_seed but instead create a new curand object. This ensures that the
        // state will be identical and the same random numbers will be generated.
        #[cfg(feature = "cublas")]
        {
            let mut curand = self.curand.lock().unwrap();
            curand.0 = cudarc::curand::CudaRng::new(seed, self.stream.clone()).w()?;
        }
        // titan noblas: a new seed restarts the Philox counter (the same sequence as a fresh generator)
        #[cfg(not(feature = "cublas"))]
        {
            *self.philox.lock().unwrap() = (seed, 0);
        }
        if gemmlog_on() {
            gemmlog(format_args!("R set_seed seed={seed}"));
        }
        *self.seed_value.write().unwrap() = seed;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(*self.seed_value.read().unwrap())
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Cuda {
            gpu_id: self.context.ordinal(),
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        self.id == rhs.id
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        let elem_count = shape.elem_count();
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc_zeros::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc_zeros::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc_zeros::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc_zeros::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc_zeros::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc_zeros::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc_zeros::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc_zeros::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc_zeros::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc_zeros::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<CudaStorage> {
        let elem_count = shape.elem_count();
        if gemmlog_on() {
            gemmlog(format_args!("R uniform {dtype:?} n={elem_count} lo={lo} up={up}"));
        }
        #[cfg(feature = "cublas")]
        let curand = self.curand.lock().unwrap();
        let slice = match dtype {
            // TODO: Add support for F16 and BF16 though this is likely to require some upstream
            // cudarc changes.
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_uniform",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count)? };
                #[cfg(feature = "cublas")]
                curand.0.fill_with_uniform(&mut data).w()?;
                #[cfg(not(feature = "cublas"))]
                super::oxide_gemm::philox_fill(self, &mut data, elem_count, false, None)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count)? };
                #[cfg(feature = "cublas")]
                curand.0.fill_with_uniform(&mut data).w()?;
                #[cfg(not(feature = "cublas"))]
                super::oxide_gemm::philox_fill(self, &mut data, elem_count, true, None)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_uniform",
                })
                .w()?
            }
        };
        let slice = if lo == 0. && up == 1.0 {
            slice
        } else {
            use super::utils::Map1;
            let layout = Layout::contiguous(shape);
            super::Affine(up - lo, lo).map(&slice, self, &layout)?
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_normal(&self, shape: &Shape, dtype: DType, mean: f64, std: f64) -> Result<CudaStorage> {
        // TODO: Add support for F16 and BF16 though this is likely to require some upstream
        // cudarc changes.
        let elem_count = shape.elem_count();
        if gemmlog_on() {
            gemmlog(format_args!("R normal {dtype:?} n={elem_count} mean={mean} std={std}"));
        }
        #[cfg(feature = "cublas")]
        let curand = self.curand.lock().unwrap();
        // curand can only generate an odd number of values.
        // https://github.com/huggingface/candle/issues/734
        let elem_count_round = if elem_count % 2 == 1 {
            elem_count + 1
        } else {
            elem_count
        };
        let slice = match dtype {
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_normal",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count_round)? };
                #[cfg(feature = "cublas")]
                curand
                    .0
                    .fill_with_normal(&mut data, mean as f32, std as f32)
                    .w()?;
                #[cfg(not(feature = "cublas"))]
                super::oxide_gemm::philox_fill(self, &mut data, elem_count_round, false, Some((mean, std)))?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count_round)? };
                #[cfg(feature = "cublas")]
                curand.0.fill_with_normal(&mut data, mean, std).w()?;
                #[cfg(not(feature = "cublas"))]
                super::oxide_gemm::philox_fill(self, &mut data, elem_count_round, true, Some((mean, std)))?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_normal",
                })
                .w()?
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let elem_count = shape.elem_count();
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        let slice = match T::cpu_storage_ref(s) {
            CpuStorageRef::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorageRef::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorageRef::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorageRef::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorageRef::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorageRef::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorageRef::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorageRef::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorageRef::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorageRef::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorageRef::F4(_)
            | CpuStorageRef::F6E2M3(_)
            | CpuStorageRef::F6E3M2(_)
            | CpuStorageRef::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: T::DTYPE,
                    op: "storage_from_slice",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage_owned",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(crate::Error::wrap)?;
        Ok(())
    }
}

/// titan-engine noblas inventory: with `TITAN_GEMM_LOG=<path>`, every cuBLAS / cuBLASLt / cuRAND call appends one
/// line to `<path>` (opened once, append mode, one write per line, so a client may append marker lines in between).
pub fn gemmlog_on() -> bool {
    gemmlog_file().is_some()
}

fn gemmlog_file() -> &'static Option<Mutex<std::fs::File>> {
    use std::sync::OnceLock;
    static F: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    F.get_or_init(|| {
        let p = std::env::var("TITAN_GEMM_LOG").ok().filter(|p| !p.is_empty())?;
        std::fs::OpenOptions::new().create(true).append(true).open(p).ok().map(Mutex::new)
    })
}

pub fn gemmlog(line: std::fmt::Arguments<'_>) {
    use std::io::Write;
    if let Some(f) = gemmlog_file() {
        let s = format!("{line}\n");
        let _ = f.lock().unwrap().write_all(s.as_bytes());
    }
}

/// titan-engine kernel inventory: with `TITAN_KTRACE=1`, print each distinct kernel on first use.
pub fn ktrace(module: &str, name: &str) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static ON: OnceLock<bool> = OnceLock::new();
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("TITAN_KTRACE").is_ok_and(|v| v == "1")) {
        return;
    }
    let key = format!("{module} {name}");
    if SEEN.get_or_init(|| Mutex::new(HashSet::new())).lock().unwrap().insert(key.clone()) {
        eprintln!("KTRACE {key}");
    }
}


/// titan: the shared-memory / L1 split of a kernel with static shared memory. Left to the driver, such a kernel gets the
/// largest shared carveout (L1 shrinks to ~28 KB on sm_120), and the matvec kernels, which re-read each weight sector
/// through L1 several times, fall off a cliff on long rows: IQ3_S K=17408 N=5120 113 us at the default split vs 50 us
/// with the split just big enough for 12 resident 128-thread blocks (the SM's thread limit). That smallest split is set
/// once per function: occupancy as before for 128-thread blocks, the rest stays L1. `TITAN_L1_CARVEOUT=0` keeps the
/// driver's choice.
pub fn l1_carveout(func: &cudarc::driver::CudaFunction) {
    use cudarc::driver::sys::CUfunction_attribute_enum as A;
    use std::collections::HashSet;
    use std::sync::Mutex;
    static DONE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let key = func.cu_function() as usize;
    {
        let mut g = DONE.lock().unwrap();
        if !g.get_or_insert_with(HashSet::new).insert(key) {
            return;
        }
    }
    if PDL_MODULES.lock().unwrap().contains(&(func_module(func) as usize)) {
        cudarc::driver::result::pdl::register(func.cu_function());
    }
    if *OFF.get_or_init(|| std::env::var("TITAN_L1_CARVEOUT").is_ok_and(|v| v == "0")) {
        return;
    }
    let Ok(smem) = func.get_attribute(A::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES) else { return };
    if smem <= 0 {
        return;
    }
    // 12 blocks x (static + the 1 KiB the driver reserves per block), as a percentage of the 100 KiB maximum
    let need = 12 * (smem as i64 + 1024);
    let pct = ((need * 100 + 102_399) / 102_400).clamp(1, 100) as i32;
    let _ = func.set_attribute(A::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, pct);
}


/// titan: `TITAN_PDL` (default on): modules load with `griddepcontrol.wait;` as the first instruction of every
/// entry, and their functions are launched with programmatic dependent launch (vendor cudarc `result::pdl`): each
/// kernel is scheduled while its predecessor drains and waits for it on the device, instead of the host-visible
/// launch gap between two dependent kernels. A module the injected PTX does not load for (a pre-sm_90 target) loads
/// unchanged and launches as before.
static PDL_MODULES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

fn pdl_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TITAN_PDL").is_ok_and(|v| v == "0"))
}

/// The CUmodule a function belongs to (cuFuncGetModule).
fn func_module(func: &cudarc::driver::CudaFunction) -> cudarc::driver::sys::CUmodule {
    let mut m: cudarc::driver::sys::CUmodule = std::ptr::null_mut();
    unsafe { cudarc::driver::sys::cuFuncGetModule(&mut m, func.cu_function()) };
    m
}

/// `TITAN_PDL_EARLY=1`: kernels trigger their dependents right after their own wait (measured neutral on the 27B).
fn pdl_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TITAN_PDL_EARLY").is_ok_and(|v| v == "1"))
}

/// `ptx` with `griddepcontrol.wait;` before the first instruction of each `.entry` body.
pub fn pdl_inject(ptx: &str) -> String {
    let mut out = String::with_capacity(ptx.len() + 4096);
    // 0 = outside an entry, 1 = in an entry's header, 2 = in its body before the first instruction
    let mut state = 0u8;
    for line in ptx.lines() {
        let t = line.trim_start();
        if state == 0 && (t.starts_with(".visible .entry") || t.starts_with(".entry") || t.starts_with(".weak .entry")) {
            state = 1;
        } else if state == 1 && t.starts_with('{') {
            state = 2;
        } else if state == 2 && !(t.is_empty() || t.starts_with('.') || t.starts_with("//") || t.starts_with('{')) {
            out.push_str("\tgriddepcontrol.wait;\n");
            if pdl_early() {
                // the next kernel may be scheduled once every block of this one has started (it fills the SMs this
                // one's last wave frees, and waits for its completion before reading anything)
                out.push_str("\tgriddepcontrol.launch_dependents;\n");
            }
            state = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn pdl_load(ctx: &std::sync::Arc<cudarc::driver::CudaContext>, ptx: &str) -> Result<std::sync::Arc<cudarc::driver::CudaModule>> {
    if pdl_on() && ptx.contains(".entry") {
        if let Ok(m) = ctx.load_module(pdl_inject(ptx).into()) {
            let raw = m.cu_module() as usize;
            PDL_MODULES.lock().unwrap().push(raw);
            return Ok(m);
        }
    }
    ctx.load_module(ptx.into()).w()
}
