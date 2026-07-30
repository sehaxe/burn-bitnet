# burn-bitnet — BitNet quantization for Burn

BitNet quantization family: b1.58 ternary weights + v2 Hadamard activations.

| Function | Reference | What |
|----------|-----------|------|
| `weight_quant_ternary` | b1.58 (2024) | W → ±scale via sign(·)·mean(\|·\|) |
| `activation_quant_8bit` | b1.58 (2024) | absmax per-token → int8 |
| `bitnet_v2_quantize` | v2 (2025) | Hadamard + absmax/absmean |
| `fast_walsh_hadamard` | v2 (2025) | O(n log n) FWHT |

## Quick start

```rust
use burn_bitnet::{weight_quant_ternary, quantize_4bit};

// Quantize weights to ternary {-scale, 0, +scale}
let w_q = weight_quant_ternary(weight);

// Quantize activations to 4-bit with Hadamard
let x_q = quantize_4bit(activation);
```

License: AGPL-3.0
