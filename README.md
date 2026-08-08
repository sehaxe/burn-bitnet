# burn-bitnet - BitNet Quantization for Burn

[![CI](https://github.com/sehaxe/burn-bitnet/actions/workflows/ci.yml/badge.svg)](https://github.com/sehaxe/burn-bitnet/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/burn-bitnet)](https://crates.io/crates/burn-bitnet)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Burn](https://img.shields.io/badge/Burn-0.21-orange.svg)](https://burn.dev)

**BitNet quantization family** for the [Burn](https://burn.dev) deep learning
framework. 1.58-bit ternary weight quantization + BitNet v2 Hadamard-based
activation quantization. Straight-through estimator (STE) gradients throughout.

> Papers: [BitNet b1.58](https://arxiv.org/abs/2402.17764) (Ma et al., 2024),
> [BitNet v2](https://arxiv.org/abs/2504.18415) (Wang et al., 2025).

## Install

```bash
cargo add burn-bitnet
```

## Quick start

```rust
use burn_bitnet::{weight_quant_ternary, quantize_4bit, quantize_8bit};

// Quantize weights to ternary {-scale, 0, +scale}
let w_q = weight_quant_ternary(weight);

// Quantize activations to 4-bit with Hadamard
let x_q = quantize_4bit(activation);

// 8-bit with Hadamard
let x_q = quantize_8bit(activation);
```

## API

| Function | Reference | What | Input |
|----------|-----------|------|-------|
| `weight_quant_ternary` | b1.58 (2024) | `W → sign(W−μ)·scale` | `[M, N]` |
| `activation_quant_8bit` | b1.58 (2024) | absmax per-token → int8 | `[B, T, D]` |
| `bitnet_v2_quantize` | v2 (2025) | Hadamard + absmax/absmean | `[B, T, D]` |
| `fast_walsh_hadamard` | v2 (2025) | FWHT O(n log n) | `[M, N]` |
| `quantize_4bit` | v2 (2025) | `bitnet_v2_quantize(x, 4)` | `[B, T, D]` |
| `quantize_8bit` | v2 (2025) | `bitnet_v2_quantize(x, 8)` | `[B, T, D]` |

## How it works

```
Ternary weight quantization (b1.58):
    scale = mean(|W|)
    W_q = sign(W − mean(W)) · scale

Tensor shapes: [in_features, out_features]

BitNet v2 quantization:
    x → FWHT → quantize → FWHT → output

8-bit: absmax per-token → int8 range [-128, 127]
4-bit: absmean per-token → int4 range [-8, 7]
```
    
All functions use the straight-through estimator (STE): forward pass uses
quantized values, backward gradient flows through the unquantized input.

## License

AGPL-3.0. See [LICENSE](LICENSE).

## Performance (RTX 5060 Ti, CUDA, fused cubecl kernels)

| Op | Tensor path | Fused kernel | Speedup |
|----|-------------|--------------|---------|
| Fast Walsh-Hadamard (n=256, d=256..4096) | 13-33 ms | **6 µs** | **2000-5800×** |
| 8-bit absmax quantize (n=256, d=1024) | 11.1 ms | **30 µs** | **366×** |
| 4-bit absmean quantize | — | same kernel | — |

The FWT runs the log-p butterfly rounds in shared memory (one cube per row,
`sync_cube` between rounds); the quantize is a single elementwise launch with
the per-row scale precomputed. Both are wired into `bitnet_v2_quantize` on the
bare CUDA backend (verified vs reference, d 64..2048).

## Training (burn 0.22, autodiff)

Under an autodiff backend (`Autodiff<Cuda>`) the fused kernels register as
single tracked nodes so the same CUDA kernels run during training:

- `fast_walsh_hadamard`: exact backward = the same transform (the normalized
  Hadamard matrix is symmetric and orthogonal).
- 8/4-bit quantize: straight-through backward (identity gradient; the lib
  applies the `x + (q - x.detach())` pass-through at the outer level).
- Verified fused backward == tensor-path backward (<1e-3).

## Performance (RTX 3090, CUDA, burn 0.22)

| Op | Tensor path | Fused | Speedup |
|----|-------------|-------|---------|
| FWT [256, 512] | 8.72 ms | **1.64 ms** | **5.3×** |
| quant8 [256, 512] | ~11 ms (scale+passes) | **4.1 ms** | ~2.7× |

The FWT kernel runs the log-p butterfly rounds in shared memory (one cube per
row, comptime round loop, `sync_cube()` between rounds); the quant kernel is
one elementwise launch with the per-row scale precomputed. Note: the FWT
kernel is in-place, so it always operates on an internal copy (the caller's
tensor is never aliased — this was a real corruption bug when `p == d`).
