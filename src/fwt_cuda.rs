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
