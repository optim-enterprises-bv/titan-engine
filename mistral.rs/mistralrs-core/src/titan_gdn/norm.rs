use candle_core::{DType, Device, Result, Tensor, D};
use mistralrs_quant::ShardedVarBuilder;

pub struct RmsNormGated {
    pub weight: Tensor,
    eps: f64,
    /// sigmoid output gate (qwen4exp) instead of silu
    sigmoid: bool,
}

impl RmsNormGated {
    pub fn new(
        size: usize,
        eps: f64,
        vb: ShardedVarBuilder,
        isq_target_device: Option<&Device>,
    ) -> Result<Self> {
        let mut weight = vb.get(size, "weight")?;
        if let Some(target_dev) = isq_target_device {
            weight = weight.to_device(target_dev)?;
        }
        Ok(Self { weight, eps, sigmoid: false })
    }

    pub fn from_weight(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps, sigmoid: false }
    }

    pub fn with_sigmoid_gate(mut self) -> Self {
        self.sigmoid = true;
        self
    }

    pub fn forward(&self, x: &Tensor, gate: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if self.sigmoid
            && x.device().is_cuda()
            && x.rank() == 2
            && gate.shape() == x.shape()
            && x.dtype() == DType::BF16
            && gate.dtype() == DType::BF16
            && self.weight.dtype() == DType::BF16
        {
            return norm_sigmoid_bf16(x, gate, &self.weight, self.eps);
        }
        #[cfg(feature = "cuda")]
        if x.device().is_cuda()
            && !self.sigmoid
            && x.rank() == 2
            && gate.shape() == x.shape()
            && self.weight.dtype() == x.dtype()
            && matches!(x.dtype(), DType::F16 | DType::BF16)
        {
            return super::cuda_gdn::rmsnorm_gated_cuda(x, gate, &self.weight, self.eps);
        }

        let dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let gate = gate.to_dtype(DType::F32)?;
        let gate = if self.sigmoid { candle_nn::ops::sigmoid(&gate)? } else { candle_nn::ops::silu(&gate)? };
        let variance = x.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = x.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        let out = normed
            .broadcast_mul(&self.weight.to_dtype(DType::F32)?)?
            .broadcast_mul(&gate)?;
        out.to_dtype(dtype)
    }
}

/// `RmsNormGated::forward` with the sigmoid gate as one `titan_gdn_norm_sigmoid_bf16` launch: the same f32 operations in
/// the same order as the eager ops, so the same bits.
#[cfg(feature = "cuda")]
fn norm_sigmoid_bf16(x: &Tensor, gate: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    use candle_core::cuda::cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
    let Device::Cuda(dev) = x.device() else {
        candle_core::bail!("titan gdn norm: not on CUDA");
    };
    let (x, gate, weight) = (x.contiguous()?, gate.contiguous()?, weight.contiguous()?);
    let (rows, e) = x.dims2()?;
    let stream = dev.cuda_stream();
    let ptr = |t: &Tensor| -> Result<u64> {
        let (st, l) = t.storage_and_layout();
        let candle_core::Storage::Cuda(cs) = &*st else { candle_core::bail!("titan gdn norm: not on CUDA") };
        let base = cs.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0;
        Ok(base + 2 * l.start_offset() as u64)
    };
    let out = unsafe { dev.alloc::<half::bf16>(rows * e)? };
    let (px, pz, pw, po) = (ptr(&x)?, ptr(&gate)?, ptr(&weight)?, out.device_ptr(&stream).0);
    let f = dev.get_or_load_custom_func("titan_gdn_norm_sigmoid_bf16", "titan_fused_oxide", crate::models::quantized_qwen35_moe::TITAN_FUSED_PTX)?;
    let (eu, inv_e, epsf) = (e as u32, 1f32 / e as f32, eps as f32);
    let block = e.min(1024).next_power_of_two() as u32;
    let mut b = f.builder();
    b.arg(&px).arg(&pz).arg(&pw).arg(&po).arg(&eu).arg(&inv_e).arg(&epsf);
    let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(cfg) }.map_err(candle_core::Error::wrap)?;
    Ok(Tensor::from((candle_core::Storage::Cuda(candle_core::cuda::CudaStorage::wrap_cuda_slice(out, dev.clone())), candle_core::Shape::from((rows, e)))))
}
