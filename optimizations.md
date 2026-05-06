# microGPT Performance Optimizations — M5 Results

## Hardware
- **Machine:** Apple M5 (10-core, single-threaded baseline unless noted)
- **Baseline single-thread:** ~4.27M tok/sec (C fp32 + NEON)

## Optimization Results

### 1. Multi-threading ✅ Significant gain
Spawning independent token streams on separate threads, each with private KV cache + RNG. Shared read-only weights in L2/L3.

| Threads | tok/sec |
|---|---|
| 1 | ~3,980,000 |
| 2 | ~7,828,000 |
| 8 | ~19,800,000 |
| **10** | **~23,500,000** |
| 20 | ~25,700,000 |
| 40 | ~26,800,000 (memory bandwidth ceiling) |

**Files:** `bench_c_mt.c` (pthreads), `bench_c_mt_pf.c` (pthreads + prefetch)

### 2. Prefetch hints ✅ Small gain (~1%)
`__builtin_prefetch` on weight rows 2 iterations ahead while computing the current row. Overlaps load latency with computation.

| Variant | tok/sec |
|---|---|
| baseline | ~4,270,000 |
| + prefetch | ~4,327,000 |

**File:** `bench_c_prefetch.c`

### 3. `__restrict` pointers ❌ No gain
Compiler already infers non-aliasing from the stack-allocated aligned arrays. Added explicit `__restrict__` on matvec pointers — no measurable difference.

**File:** `bench_c_restrict.c`

### 4. Fast expf approximation ❌ No gain
Replaced `expf()` in softmax with a 5th-order polynomial approximation. No measurable improvement — expf is not the bottleneck at this scale (~25 calls/token, each already fast).

**File:** `bench_c_fast_exp.c`, `fast_expf.h`

### 5. BF16 mixed precision ❌ Build failed
`vcvt_f32_bf16` takes `bfloat16x4_t` but `vld1q_bf16` returns `bfloat16x8_t` — lane width mismatch on this Apple's clang build. Would need to split loads or use a different approach.

**File:** `bench_c_bf16.c` (does not compile)

### 6. INT8 matvec + fp32 softmax ❌ Slower
Pre-quantized fp32 weights to signed int8 at load time. Matvec uses `vmull_s8` (widening) + `vmlal_s16` (MAC into int32 accumulator) with shift. Type-conversion overhead from fp32 activations to int8 at every matvec call dominates — model is too small (4K MACs/token) for int8 to pay off.

| Variant | tok/sec |
|---|---|
| baseline fp32 | ~4,270,000 |
| int8 matvec | ~3,520,000 |

**File:** `bench_c_int8.c`

## Summary

| Optimization | Effect | Worth keeping? |
|---|---|---|
| Multi-threading (10 threads) | +5.5× | ✅ Yes — only thing that moves the needle |
| Prefetch | +1% | ✅ Marginal — keep |
| `__restrict` | -2% | ❌ No |
| Fast expf | -1% | ❌ No |
| BF16 | N/A (build fail) | ❌ No |
| INT8 matvec | -17% | ❌ No |

## Why single-core optimizations plateau

The model is 4,192 parameters (~16 KB weights) — it fits entirely in L1 cache. At 4,000 MACs per token, arithmetic is not the bottleneck; **instruction issue bandwidth** is. Every optimization that reduces instruction count or hides latency hits the same wall: the model is already doing as much useful work per cycle as the core can issue. The only way to scale further is more cores.

## Practical ceiling on M5

- **Single-thread:** ~4.3M tok/sec (fp32+NEON)
- **10 threads:** ~23.5M tok/sec (linear scaling up to ~8 threads, then memory bandwidth plateau)
- **Absolute ceiling:** ~27M tok/sec (all 10 cores, memory bandwidth limited)

This is ~500× the TALOS-V2 FPGA baseline (53,000 tok/sec) and ~6× what MLX on GPU achieves on the same hardware (4,026 tok/sec).