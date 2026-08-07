//! Fused CUDA Fast Walsh-Hadamard Transform (burn 0.21 / cubecl 0.10).
//!
//! One cube per input row; the log-p butterfly rounds run in shared memory
//! with a `sync_cube()` between rounds. Replaces the tensor path's ~3 full
//! passes per round (add, sub, cat) with a single launch.

use burn::tensor::backend::Backend;
use burn::tensor::Tensor;
use burn_cubecl::CubeBackend;
use cubecl::prelude::*;
use std::any::{Any, TypeId};

#[cube(launch_unchecked)]
#[allow(clippy::manual_is_multiple_of)] // cubecl can't expand .is_multiple_of()
fn fwt_kernel<F: Float>(
    x: &mut Array<F>, // [n, p], p power of two
    #[comptime] p: u32,
    #[comptime] threads: u32,
) {
    let row = CUBE_POS_X as usize;
    let t = UNIT_POS_X as usize;
    let p = p as usize;
    let threads = threads as usize;
    let sl = p / threads;
    let mut sh = SharedMemory::<F>::new(p);

    let base = row * p;
    for j in 0..sl {
        sh[t * sl + j] = x[base + t * sl + j];
    }

    let mut h = 1u32;
    while h < (p as u32) {
        sync_cube();
        let start = t * sl;
        for j in 0..sl {
            let i = (start + j) as u32;
            if (i / h) % 2 == 0 {
                let a = sh[i as usize];
                let b = sh[(i + h) as usize];
                sh[i as usize] = a + b;
                sh[(i + h) as usize] = a - b;
            }
        }
        h *= 2;
    }

    sync_cube();
    let inv = F::new(1.0_f32) / F::cast_from((p as f32).sqrt());
    for j in 0..sl {
        x[base + t * sl + j] = sh[t * sl + j] * inv;
    }
}

/// Fused in-place FWT on the bare CUDA backend. Returns `None` otherwise.
pub fn fwt_cuda<B: Backend>(x: Tensor<B, 2>, p: usize) -> Option<Tensor<B, 2>> {
    if TypeId::of::<B>() != TypeId::of::<CubeBackend<cubecl::cuda::CudaRuntime, f32, i32, u8>>() {
        return None;
    }
    if p > 8192 {
        return None; // shared-memory ceiling (32 KB)
    }
    let [n, d] = x.dims();
    use burn_cubecl::tensor::CubeTensor;
    let prim = x.clone().into_primitive().tensor();
    let t = (&prim as &dyn Any)
        .downcast_ref::<CubeTensor<cubecl::cuda::CudaRuntime>>()?
        .clone();
    let client = t.client.clone();

    let padded = if p != d {
        Tensor::<B, 2>::cat(
            vec![x.clone(), Tensor::<B, 2>::zeros([n, p - d], &x.device())],
            1,
        )
    } else {
        x.clone()
    };
    let prim = padded.clone().into_primitive().tensor();
    let tp = (&prim as &dyn Any)
        .downcast_ref::<CubeTensor<cubecl::cuda::CudaRuntime>>()?
        .clone();

    let threads = (p as u32).min(256);
    let cube_dim = CubeDim {
        x: threads,
        y: 1,
        z: 1,
    };
    let cube_count = CubeCount::Static(n as u32, 1, 1);
    unsafe {
        fwt_kernel::launch_unchecked::<f32, cubecl::cuda::CudaRuntime>(
            &client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts(tp.handle, n * p),
            p as u32,
            threads,
        );
    }
    let _ = t;
    if p != d {
        Some(padded.slice([0..n, 0..d]))
    } else {
        Some(padded)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use burn::tensor::{Distribution, Tensor, TensorData};
    use burn_cuda::Cuda;

    fn fwt_ref<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
        let [n, d] = x.dims();
        let p = d.next_power_of_two();
        let dev = x.device();
        let (mut out, was_padded) = if p != d {
            (
                Tensor::cat(vec![x, Tensor::<B, 2>::zeros([n, p - d], &dev)], 1),
                true,
            )
        } else {
            (x, false)
        };
        let mut h = 1usize;
        while h < p {
            let step = 2 * h;
            let r = out.reshape([n, p / step, 2, h]);
            let l = r
                .clone()
                .slice([0..n, 0..(p / step), 0..1, 0..h])
                .squeeze_dim::<3>(2);
            let rt = r
                .slice([0..n, 0..(p / step), 1..2, 0..h])
                .squeeze_dim::<3>(2);
            out = Tensor::cat(
                vec![
                    (l.clone() + rt.clone()).unsqueeze_dim::<4>(2),
                    (l - rt).unsqueeze_dim::<4>(2),
                ],
                2,
            )
            .reshape([n, p]);
            h = step;
        }
        let out = out.div_scalar((p as f32).sqrt());
        if was_padded {
            out.slice([0..n, 0..d])
        } else {
            out
        }
    }

    #[test]
    fn quant4_matches_ref() {
        type B = Cuda;
        let device = Default::default();
        for d in [64usize, 127, 512] {
            let n = 32;
            let x: Tensor<B, 2> =
                Tensor::<B, 2>::random([n, d], Distribution::Normal(0.0, 1.0), &device);
            let scale = x.clone().abs().mean_dim(1).clamp_min(1e-12);
            let r = x
                .clone()
                .div(scale.clone())
                .round()
                .clamp(-8.0, 7.0)
                .mul(scale);
            let k = crate::fwt_cuda::quant4_cuda::<B>(x.clone()).expect("kernel runs");
            let diff: f32 = (r - k).abs().max().into_scalar();
            assert!(diff < 1e-4, "d={d} max diff {diff}");
        }
    }

    #[test]
    #[ignore]
    fn quant8_bench() {
        type B = Cuda;
        let device = Default::default();
        let (n, d) = (256usize, 1024);
        let x: Tensor<B, 2> =
            Tensor::<B, 2>::random([n, d], Distribution::Normal(0.0, 1.0), &device);
        for _ in 0..10 {
            let _ = crate::fwt_cuda::quant8_cuda::<B>(x.clone());
        }
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            let _ = crate::fwt_cuda::quant8_cuda::<B>(x.clone());
        }
        let tk = t0.elapsed() / 50;
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = quant8_ref(x.clone());
        }
        let tr = t0.elapsed() / 10;
        println!(
            "quant8: kernel {:?} vs tensor {:?} ({:.0}x)",
            tk,
            tr,
            tr.as_secs_f64() / tk.as_secs_f64()
        );
    }

    #[test]
    #[ignore]
    fn fwt_bench() {
        type B = Cuda;
        let device = Default::default();
        for d in [256usize, 1024, 4096] {
            let n = 256;
            let x: Tensor<B, 2> =
                Tensor::<B, 2>::random([n, d], Distribution::Normal(0.0, 1.0), &device);
            for _ in 0..5 {
                let _ = crate::fast_walsh_hadamard::<B>(x.clone());
            }
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                let _ = crate::fast_walsh_hadamard::<B>(x.clone());
            }
            let tk = t0.elapsed() / 50;
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                let _ = fwt_ref(x.clone());
            }
            let tr = t0.elapsed() / 10;
            println!(
                "d={d}: kernel {:?} vs tensor-path {:?} ({:.0}x)",
                tk,
                tr,
                tr.as_secs_f64() / tk.as_secs_f64()
            );
        }
    }

    fn quant8_ref<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
        let scale = x.clone().abs().max_dim(1).clamp_min(1e-12);
        let q = x
            .clone()
            .div(scale.clone())
            .mul_scalar(127.0)
            .round()
            .clamp(-128.0, 127.0);
        q.mul(scale).div_scalar(127.0)
    }

    #[test]
    fn quant8_matches_ref() {
        type B = Cuda;
        let device = Default::default();
        for d in [64usize, 128, 127, 512, 2048] {
            let n = 64;
            let x: Tensor<B, 2> =
                Tensor::<B, 2>::random([n, d], Distribution::Normal(0.0, 1.0), &device);
            let r = quant8_ref(x.clone());
            let k = crate::fwt_cuda::quant8_cuda::<B>(x.clone()).expect("kernel runs");
            let diff: f32 = (r - k).abs().max().into_scalar();
            assert!(diff < 1e-4, "d={d} max diff {diff}");
        }
    }

    #[test]
    fn fwt_matches_ref() {
        type B = Cuda;
        let device = Default::default();
        for d in [64usize, 127, 512, 1024] {
            let n = 32;
            let x: Tensor<B, 2> =
                Tensor::<B, 2>::random([n, d], Distribution::Normal(0.0, 1.0), &device);
            let r = fwt_ref(x.clone());
            let k = crate::fast_walsh_hadamard::<B>(x.clone());
            let diff: f32 = (r.clone() - k.clone()).abs().max().into_scalar();
            assert!(diff < 1e-3, "d={d} max diff {diff}");
            // self-inverse only holds for power-of-two widths (padding discards
            // the extra coefficient on the round trip).
            if d == d.next_power_of_two() {
                let back = crate::fast_walsh_hadamard::<B>(k);
                let id: f32 = (back - x).abs().max().into_scalar();
                assert!(id < 1e-3, "d={d} identity diff {id}");
            }
        }
    }
}

/// Fused 8-bit absmax quantize: `x [n, d]` → `round(x/scale·127).clamp·scale/127`,
/// `scale = max|x|` per row. One cube per row; shared-memory row max + a
/// per-element quantize pass. Returns the iFWT input without the ~7 tensor ops.
#[cube(launch_unchecked)]
fn quant8_kernel<F: Float>(
    x: &Array<F>,       // [n, stride]
    scale: &Array<F>,   // [n] (per-row, precomputed)
    out: &mut Array<F>, // [n, stride]
    total: u32,
    d: u32,
    #[comptime] threads: u32,
    #[comptime] bits: u32,
) {
    let flat = CUBE_POS_X as usize; // global flat thread
    let t = UNIT_POS_X as usize;
    let d = d as usize;
    let threads = threads as usize;
    let idx = flat * threads + t;
    if idx < (total as usize) {
        let row = idx / d;
        let mut s = scale[row];
        if s < F::new(1.0e-12_f32) {
            s = F::new(1.0e-12_f32);
        }
        let inv = if bits == 8 {
            F::new(127.0_f32) / s
        } else {
            F::new(1.0_f32) / s
        };
        let mut q = (x[idx] * inv).round();
        if bits == 8 {
            if q < F::new(-128.0_f32) {
                q = F::new(-128.0_f32);
            }
            if q > F::new(127.0_f32) {
                q = F::new(127.0_f32);
            }
        } else {
            if q < F::new(-8.0_f32) {
                q = F::new(-8.0_f32);
            }
            if q > F::new(7.0_f32) {
                q = F::new(7.0_f32);
            }
        }
        out[idx] = if bits == 8 {
            q * s * (F::new(1.0_f32) / F::new(127.0_f32))
        } else {
            q * s
        };
    }
}
/// Fused 8-bit quantize on the bare CUDA backend. `scale [n]` is precomputed
/// with `abs().max_dim(1)` (one tensor op); the kernel does the elementwise
/// round/clamp/rescale in a single launch. Returns `None` otherwise.
pub fn quant8_cuda<B: Backend>(x: Tensor<B, 2>) -> Option<Tensor<B, 2>> {
    use burn_cubecl::tensor::CubeTensor;
    if TypeId::of::<B>() != TypeId::of::<CubeBackend<cubecl::cuda::CudaRuntime, f32, i32, u8>>() {
        return None;
    }
    let [n, d] = x.dims();
    let p = d.next_power_of_two();
    let x_pad = if p != d {
        Tensor::<B, 2>::cat(
            vec![x.clone(), Tensor::<B, 2>::zeros([n, p - d], &x.device())],
            1,
        )
    } else {
        x.clone()
    };
    let cube = |t: &Tensor<B, 2>| -> Option<CubeTensor<cubecl::cuda::CudaRuntime>> {
        let prim = t.clone().into_primitive().tensor();
        let c = (&prim as &dyn Any).downcast_ref::<CubeTensor<cubecl::cuda::CudaRuntime>>()?;
        Some(c.clone())
    };
    let scale = x.clone().abs().max_dim(1).clamp_min(1e-12).reshape([n]);
    let cube1 = |t: &Tensor<B, 1>| -> Option<CubeTensor<cubecl::cuda::CudaRuntime>> {
        let prim = t.clone().into_primitive().tensor();
        let c = (&prim as &dyn Any).downcast_ref::<CubeTensor<cubecl::cuda::CudaRuntime>>()?;
        Some(c.clone())
    };
    let x_c = cube(&x_pad)?;
    let s_c = cube1(&scale)?;
    let client = x_c.client.clone();
    let out = Tensor::<B, 2>::empty([n, p], &x.device());
    let out_c = cube(&out)?;

    let threads = 256u32;
    let total = (n * d) as u32;
    let cubes = total.div_ceil(threads);
    let cube_dim = CubeDim {
        x: threads,
        y: 1,
        z: 1,
    };
    let cube_count = CubeCount::Static(cubes, 1, 1);
    unsafe {
        quant8_kernel::launch_unchecked::<f32, cubecl::cuda::CudaRuntime>(
            &client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts(x_c.handle, n * p),
            ArrayArg::from_raw_parts(s_c.handle, n),
            ArrayArg::from_raw_parts(out_c.handle, n * p),
            (n * p) as u32,
            p as u32,
            threads,
            8,
        );
    }
    if p != d {
        Some(out.slice([0..n, 0..d]))
    } else {
        Some(out)
    }
}

/// Fused 4-bit absmean quantize (BitNet v2): scale = mean|x| per row, then
/// round(x/scale).clamp(-8, 7)·scale in one launch.
pub fn quant4_cuda<B: Backend>(x: Tensor<B, 2>) -> Option<Tensor<B, 2>> {
    use burn_cubecl::tensor::CubeTensor;
    if TypeId::of::<B>() != TypeId::of::<CubeBackend<cubecl::cuda::CudaRuntime, f32, i32, u8>>() {
        return None;
    }
    let [n, d] = x.dims();
    let p = d.next_power_of_two();
    let x_pad = if p != d {
        Tensor::<B, 2>::cat(
            vec![x.clone(), Tensor::<B, 2>::zeros([n, p - d], &x.device())],
            1,
        )
    } else {
        x.clone()
    };
    let cube = |t: &Tensor<B, 2>| -> Option<CubeTensor<cubecl::cuda::CudaRuntime>> {
        let prim = t.clone().into_primitive().tensor();
        let c = (&prim as &dyn Any).downcast_ref::<CubeTensor<cubecl::cuda::CudaRuntime>>()?;
        Some(c.clone())
    };
    let cube1 = |t: &Tensor<B, 1>| -> Option<CubeTensor<cubecl::cuda::CudaRuntime>> {
        let prim = t.clone().into_primitive().tensor();
        let c = (&prim as &dyn Any).downcast_ref::<CubeTensor<cubecl::cuda::CudaRuntime>>()?;
        Some(c.clone())
    };
    let scale = x.clone().abs().mean_dim(1).clamp_min(1e-12).reshape([n]);
    let x_c = cube(&x_pad)?;
    let s_c = cube1(&scale)?;
    let client = x_c.client.clone();
    let out = Tensor::<B, 2>::empty([n, p], &x.device());
    let out_c = cube(&out)?;

    let threads = 256u32;
    let total = (n * p) as u32;
    let cubes = total.div_ceil(threads);
    let cube_dim = CubeDim {
        x: threads,
        y: 1,
        z: 1,
    };
    let cube_count = CubeCount::Static(cubes, 1, 1);
    unsafe {
        quant8_kernel::launch_unchecked::<f32, cubecl::cuda::CudaRuntime>(
            &client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts(x_c.handle, n * p),
            ArrayArg::from_raw_parts(s_c.handle, n),
            ArrayArg::from_raw_parts(out_c.handle, n * p),
            total,
            p as u32,
            threads,
            4,
        );
    }
    if p != d {
        Some(out.slice([0..n, 0..d]))
    } else {
        Some(out)
    }
}
