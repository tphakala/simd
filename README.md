# simd

[![Go Reference](https://pkg.go.dev/badge/github.com/tphakala/simd.svg)](https://pkg.go.dev/github.com/tphakala/simd)
[![codecov](https://codecov.io/gh/tphakala/simd/branch/main/graph/badge.svg)](https://codecov.io/gh/tphakala/simd)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A high-performance SIMD (Single Instruction, Multiple Data) library for Go providing vectorized operations on float64, float32, float16, int32, int16, int8, complex128, and complex64 slices.

## Features

- **Pure Go assembly** - Native Go assembler, simple cross-compilation
- **Runtime CPU detection** - Automatically selects optimal implementation (AVX-512, AVX+FMA, AVX without FMA, SSE2, NEON, NEON+FP16, or pure Go); the minimum amd64 SIMD tier is per-package (see [Architecture Support](#architecture-support))
- **Zero allocations** - All operations work on pre-allocated slices
- **150+ operations** - Arithmetic, reduction, statistical, vector, signal processing, activation functions, integer DSP, and complex number operations
- **Multi-architecture** - AMD64 (AVX-512/AVX+FMA/AVX/SSE2, c64 needs SSE4.1), ARM64 (NEON/NEON+FP16) and a few integer kernels for 32-bit ARM (ARMv6), with pure Go fallback
- **Half-precision support** - Native FP16 SIMD on ARM64 with FP16 extension (Apple Silicon, Cortex-A55+); F16C-accelerated conversions on AMD64
- **Tunable dispatch** - `SIMD_DISABLE` env var masks feature tiers at startup (avoid AVX-512 downclocking, exercise lower tiers, benchmark tier-vs-tier)
- **Thread-safe**: all functions are safe for concurrent use; plan types state their own rules (`STFTPlan`, `RealFFT` and `DFTPlan` are not safe for concurrent use, `FFTPlan` is), and a hash of `md5.New` is not

## Installation

```bash
go get github.com/tphakala/simd
```

Requires Go 1.26+

## Quick Start

```go
package main

import (
    "fmt"
    "github.com/tphakala/simd/cpu"
    "github.com/tphakala/simd/f64"
)

func main() {
    fmt.Println("SIMD:", cpu.Info())

    // Vector operations
    a := []float64{1, 2, 3, 4, 5, 6, 7, 8}
    b := []float64{8, 7, 6, 5, 4, 3, 2, 1}

    // Dot product
    dot := f64.DotProduct(a, b)
    fmt.Println("Dot product:", dot) // 120

    // Element-wise operations
    dst := make([]float64, len(a))
    f64.Add(dst, a, b)
    fmt.Println("Sum:", dst) // [9, 9, 9, 9, 9, 9, 9, 9]

    // Statistical operations
    mean := f64.Mean(a)
    stddev := f64.StdDev(a)
    fmt.Printf("Mean: %.2f, StdDev: %.2f\n", mean, stddev)

    // Vector operations
    f64.Normalize(dst, a)
    fmt.Println("Normalized:", dst)

    // Distance calculation
    dist := f64.EuclideanDistance(a, b)
    fmt.Println("Distance:", dist)
}
```

## Packages

### `cpu` - CPU Feature Detection

```go
import "github.com/tphakala/simd/cpu"

fmt.Println(cpu.Info())        // "AMD64 AVX-512", "AMD64 AVX+FMA", "AMD64 AVX", "AMD64 SSE2", "AMD64 (scalar)", "ARM64 NEON+FP16", "ARM64 NEON", or "ARMv6 SIMD"
                               // SVE-capable ARM64 hosts append " (SVE detected, unused)" - the library runs the NEON path
fmt.Println(cpu.HasAVX())      // true/false
fmt.Println(cpu.HasAVX2())     // true/false
fmt.Println(cpu.HasFMA())      // true/false
fmt.Println(cpu.HasAVX512VL()) // true/false (AVX-512 F+VL)
fmt.Println(cpu.HasNEON())     // true/false
fmt.Println(cpu.HasFP16())     // true/false (ARM64 half-precision SIMD)
fmt.Println(cpu.HasPCLMULQDQ()) // true/false (x86 carry-less multiply)
fmt.Println(cpu.HasF16C())     // true/false (x86 half<->single conversion)
fmt.Println(cpu.HasPMULL())    // true/false (ARM64 polynomial multiply)
```

#### Disabling feature tiers with `SIMD_DISABLE`

Set the `SIMD_DISABLE` environment variable before the process starts to mask
detected CPU features. This is useful for forcing a lower tier on parts where
heavy AVX-512 use causes frequency downclocking, exercising the SSE2/NEON/pure-Go
paths locally, and benchmarking tiers against each other on one machine.

The value is a comma-separated, case-insensitive list of tokens, read once at
program start. Each token clears its own flag plus everything that depends on it:

| Token       | Clears                                    |
| ----------- | ----------------------------------------- |
| `avx512`    | AVX512F, AVX512VL                         |
| `avxvnni`   | AVXVNNI only                              |
| `avx2`      | AVX2, AVXVNNI (and the `avx512` set)      |
| `avx`       | AVX, FMA, F16C (and the `avx2` set)       |
| `fma`       | FMA only                                  |
| `sse42`     | SSE42 (and the `avx` set)                 |
| `sse41`     | SSE41 (and the `sse42` set)               |
| `ssse3`     | SSSE3 (and the `sse41` set)               |
| `sse3`      | SSE3 (and the `ssse3` set)                |
| `pclmulqdq` | PCLMULQDQ only                            |
| `neon`      | NEON, FP16, SVE, SVE2, PMULL, DOTPROD     |
| `fp16`      | FP16 only                                 |
| `sve`       | SVE, SVE2                                 |
| `pmull`     | PMULL only                                |
| `dotprod`   | DOTPROD only                              |
| `all`       | every flag (forces the pure-Go path)      |

F16C is VEX-encoded and only detected alongside AVX, so it clears with the `avx`
cascade (and therefore with every `sse*` token and `all`); `avx2`, `fma`, and
`avx512` sit above AVX and leave F16C set. AVX-VNNI (the VEX-encoded `VPDPWSSD`
tier `i16.XCorr` uses) is detected only alongside AVX2 and its dispatch sits
above it, so `avx2` and every token that cascades through it also clear AVXVNNI,
while the `avxvnni` token clears only that tier (handy for A/B'ing the VNNI
`XCorr` kernel against the plain AVX2 one on one machine).

The 32-bit ARM kernels are a single tier with no token of its own: `all` turns
them off.

Unknown tokens are ignored (the library never panics or writes to stderr on env
input). `cpu.Info()` reflects the cleared flags.

```sh
SIMD_DISABLE=avx512 go test -count=1 ./...   # run as if the CPU had no AVX-512
SIMD_DISABLE=all go test -count=1 ./...      # force the pure-Go path everywhere
```

The variable must be set before the process starts. It cannot be toggled at
runtime, because it is read once, when the `cpu` package is initialized.

### `crc` - Cyclic Redundancy Checks

```go
import "github.com/tphakala/simd/crc"

// CRC-16 over poly 0x8005 (init 0, MSB-first, no reflection), the unreflected
// 0x8005 parameterization FLAC uses. Long inputs are folded word by word in pure
// Go on every CPU, short ones with PCLMULQDQ (amd64), PMULL (arm64) or tables.
sum := crc.Checksum16(p) // bit-identical to the scalar reference, zero-alloc

// The same over data that comes in pieces, or with another init than 0.
sum = crc.Update16(sum, next)
```

| Function          | Description                              | Acceleration                       |
| ----------------- | ---------------------------------------- | ---------------------------------- |
| `Checksum16(p)`   | CRC-16 (poly 0x8005, MSB-first; used by FLAC) | word fold in Go; PCLMULQDQ / PMULL for short inputs |
| `Update16(crc, p)` | The same, continued from `crc` over `p`      | word fold in Go; PCLMULQDQ / PMULL for short inputs |

### `md5` - MD5 Checksum

```go
import "github.com/tphakala/simd/md5"

// A hash.Hash with the results of crypto/md5, for formats that use MD5 as a checksum, such
// as FLAC. MD5 is broken as a cryptographic hash.
h := md5.New()
h.Write(p)
sum := h.Sum(nil)
```

| Function | Description          | Acceleration                                                    |
| -------- | -------------------- | --------------------------------------------------------------- |
| `New()`  | MD5 as a `hash.Hash` | arm64 assembly without NEON (a slower Go loop with `SIMD_DISABLE=neon`); `crypto/md5` on every other target |

It is about 1.5 times as fast as `crypto/md5` on a Cortex-A53, 1.25 times on a Cortex-A72 and 1.05
times on a Cortex-A76.

### `f64` - float64 Operations

**Scope:** `f64` carries the FLAC/LPC and scientific double-precision surface,
including `Autocorrelate` (lag-vectorized LPC autocorrelation) and the split-format
FFT butterfly building blocks (`ButterflyComplex`, `ButterflyComplexStage`,
`ButterflyComplexStage4`, `RealFFTUnpack`, `RealFFTPower`) that a
double-precision FFT/STFT path needs, plus `FFTPlan`, an in-place power-of-two
complex FFT built on them, and `DFTPlan`, an in-place complex DFT of any length
built on that. `QuantizePow34Bands` is a bit-exact |x|^(3/4) power-law
quantizer (the MP3 and AAC one) with per-band scales. `Int32ToFloat64Mul`
multiplies int32 samples by a float64 window, bit-exact. The broader
audio/ML helpers (PCM conversions, the general split-format complex ops such as
`MulComplex` / `AbsSqComplex`, indexed/strided dot products) live in `f32`
instead, so the two float surfaces remain intentionally asymmetric.

Prefer `ButterflyComplexStage` over `ButterflyComplex` when driving a whole
transform. It takes the stage rather than one block, so the per-block call
overhead disappears and the short spans that cannot fill a vector along `j`
vectorize across blocks instead. Measured over one stage of a 1024-point
transform on an x86 core, that collapses the cost spread across spans from
roughly 30x to under 2x, so the small-span stages stop dominating the transform.
The f64 `ButterflyComplexStage` is also bit-identical on every path (AVX, SSE2,
NEON and pure Go, NaN bit patterns aside), while the f64 `ButterflyComplex` and
`ButterflyComplexStage4` fuse and are tolerance-stable.

| Category        | Function                            | Description                   | SIMD Width                          |
| --------------- | ----------------------------------- | ----------------------------- | ----------------------------------- |
| **Arithmetic**  | `Add(dst, a, b)`                    | Element-wise addition         | 8x (AVX-512) / 4x (AVX) / 2x (NEON) |
|                 | `Sub(dst, a, b)`                    | Element-wise subtraction      | 8x / 4x / 2x                        |
|                 | `Mul(dst, a, b)`                    | Element-wise multiplication   | 8x / 4x / 2x                        |
|                 | `Div(dst, a, b)`                    | Element-wise division         | 8x / 4x / 2x                        |
|                 | `Scale(dst, a, s)`                  | Multiply by scalar            | 8x / 4x / 2x                        |
|                 | `AddScalar(dst, a, s)`              | Add scalar                    | 8x / 4x / 2x                        |
|                 | `SubFromScalar(dst, a, s)`          | Scalar minus vector           | 8x / 4x / 2x (composed SIMD)        |
|                 | `Affine(dst, src, alpha, beta)`     | alpha\*src + beta, unfused    | 8x / 4x / 2x                        |
|                 | `FMA(dst, a, b, c)`                 | Fused multiply-add: a\*b+c    | 8x / 4x / 2x                        |
|                 | `MulAdd(dst, a, b)`                 | Fused accumulate: dst += a\*b | 8x / 4x / 2x                        |
|                 | `AddScaled(dst, alpha, s)`          | dst += alpha\*s (axpy)        | 8x / 4x / 2x                        |
| **Unary**       | `Abs(dst, a)`                       | Absolute value                | 8x / 4x / 2x                        |
|                 | `Neg(dst, a)`                       | Negation                      | 8x / 4x / 2x                        |
|                 | `Sqrt(dst, a)`                      | Square root                   | 8x / 4x / 2x                        |
|                 | `Reciprocal(dst, a)`                | Reciprocal (1/x)              | 8x / 4x / 2x                        |
|                 | `Round(dst, src)`                   | Round half away from zero     | 4x (AVX) / 2x (NEON) / Go fallback  |
| **Reduction**   | `DotProduct(a, b)`                  | Dot product                   | 8x / 4x / 2x                        |
|                 | `WeightedSum(w, src)`               | Weighted sum Σ(wᵢ·srcᵢ)       | 8x / 4x / 2x                        |
|                 | `SumOfSquares(src)`                 | Sum of squares Σ(srcᵢ²)       | 8x / 4x / 2x                        |
|                 | `Sum(a)`                            | Sum of elements               | 8x / 4x / 2x                        |
|                 | `Min(a)`                            | Minimum value                 | 8x / 4x / 2x                        |
|                 | `Max(a)`                            | Maximum value                 | 8x / 4x / 2x                        |
|                 | `MaxAbs(a)`                         | Max absolute value (∞-norm)   | 8x / 4x / 2x                        |
|                 | `MinIdx(a)`                         | Index of minimum value        | Pure Go                             |
|                 | `MaxIdx(a)`                         | Index of maximum value        | Pure Go                             |
| **Statistical** | `Mean(a)`                           | Arithmetic mean               | 8x / 4x / 2x                        |
|                 | `Variance(a)`                       | Population variance           | 8x / 4x / 2x                        |
|                 | `StdDev(a)`                         | Standard deviation            | 8x / 4x / 2x                        |
| **Vector**      | `EuclideanDistance(a, b)`           | L2 distance                   | 8x / 4x / 2x                        |
|                 | `Normalize(dst, a)`                 | Unit vector normalization     | 8x / 4x / 2x                        |
|                 | `CumulativeSum(dst, a)`             | Running sum                   | Sequential                          |
| **Range**       | `Clamp(dst, a, min, max)`           | Clamp to range                | 8x / 4x / 2x                        |
| **Activation**  | `Sigmoid(dst, src)`                 | Sigmoid: 1/(1+e^-x)           | 4x (AVX2) / 2x (NEON)               |
|                 | `ReLU(dst, src)`                    | Rectified Linear Unit, NaN gives NaN | 4x (AVX) / 2x (NEON)                |
|                 | `Tanh(dst, src)`                    | Hyperbolic tangent            | 4x (AVX2) / 2x (NEON)               |
|                 | `Exp(dst, src)`                     | Exponential e^x               | 4x (AVX2) / 2x (NEON)               |
|                 | `ClampScale(dst, src, min, max, s)` | Fused clamp and scale         | 4x (AVX) / 2x (NEON)                |
| **Transcendental** | `Log(dst, src)`                  | Natural log ln(x)             | 4x (AVX2+FMA) / 2x (NEON)           |
|                 | `Log2(dst, src)` / `Log10(dst, src)`| Base-2 / base-10 log          | 4x (AVX2+FMA) / 2x (NEON)           |
|                 | `Log10Floored(dst, src, floor)`     | log10(max(src, floor))        | 4x (AVX2+FMA) / 2x (NEON)           |
|                 | `Pow(dst, src, exp)`                | Scalar power x^exp (PCEN, dB) | 4x (AVX2+FMA) / 2x (NEON)           |
|                 | `PowElem(dst, base, exp)`           | Elementwise base^exp          | 4x (AVX2+FMA) / 2x (NEON)           |
| **Batch**       | `DotProductBatch(r, rows, v)`       | Multiple dot products         | 8x / 4x / 2x                        |
|                 | `VecMat(dst, x, m, stride)`         | Row vector x strided matrix (unfused, bit-exact) | 4x (AVX) / 2x (NEON) |
| **Signal**      | `ConvolveValid(dst, sig, k)`        | FIR filter / convolution      | 8x / 4x / 2x                        |
|                 | `ConvolveValidMulti(dsts, sig, ks)` | Multi-kernel convolution      | 8x / 4x / 2x                        |
|                 | `ConvolveValidMaxAbs(sig, k)`       | Fused FIR abs-max peak (no scratch) | 8x / 4x / 2x                  |
|                 | `ConvolveValidMaxAbsMulti(sig, ks)` | Multi-kernel abs-max peak (true-peak) | 8x / 4x / 2x                |
|                 | `ConvolveDecimate(dst,sig,k,f,p)`   | Strided FIR downsample (decimate) | 8x / 4x / 2x                    |
|                 | `AccumulateAdd(dst, src, off)`      | Overlap-add: dst[off:] += src | 8x / 4x / 2x                        |
|                 | `Autocorrelate(autoc, x, maxLag)`   | LPC autocorrelation Σ x[i]·x[i-lag] (unfused, bit-exact) | 4x (AVX) / 2x (NEON) |
| **Complex/FFT** | `ButterflyComplex(uRe,uIm,lRe,lIm,twRe,twIm)` | FFT butterfly with twiddle multiply | 4x (AVX+FMA) / 2x (NEON)   |
|                 | `ButterflyComplexStage(re,im,span,twRe,twIm)` | One whole radix-2 DIT stage (any span, bit-exact) | 4x (AVX) / 2x (SSE2) / 2x (NEON)   |
|                 | `ButterflyComplexStage4(re,im,span,tw1..tw3)` | One whole radix-4 DIT stage (two radix-2 stages in one pass) | 4x (AVX+FMA) / 2x (NEON)   |
|                 | `FFTPlan.Forward(re,im)` / `.Inverse(re,im)` (`NewFFTPlan(maxN)`, `.MaxLen()`) | In-place power-of-two complex FFT, split re/im, unscaled inverse | 4x (AVX+FMA) / 2x (NEON)   |
|                 | `DFTPlan.Forward(re,im)` / `.Inverse(re,im)` (`NewDFTPlan(capacity)`, `.Capacity()`) | In-place complex DFT of any length (Bluestein over the FFTPlan core), split re/im, unscaled inverse | 4x (AVX+FMA) / 2x (NEON)   |
|                 | `STFTPlan.STFT(dst,sig,win,hop,pad)` / `.ISTFT(...)` (`NewSTFTPlan(nfft)`) | Short-time Fourier transform of a real signal and its inverse | 4x (AVX2+FMA) / 2x (NEON)   |
|                 | `RealFFTUnpack(outRe,outIm,zRe,zIm,twRe,twIm)` | Real-FFT even/odd unpack step | 4x (AVX2+FMA) / 2x (NEON)   |
|                 | `RealFFTPower(dst,zRe,zIm,twRe,twIm)`         | Fused real-FFT power spectrum \|X_k\|^2 (single pass) | 4x (AVX2+FMA) / 2x (NEON)   |
| **Audio**       | `Interleave2(dst, a, b)`            | Pack stereo: [L,R,L,R,...]    | 4x / 2x                             |
|                 | `Deinterleave2(a, b, src)`          | Unpack stereo to channels     | 4x / 2x                             |
|                 | `InterleaveN(dst, srcs)`            | Pack N planar streams (any N; N-stream Interleave2) | N=2,4,8 AVX, N=3,6 AVX2 / N=2,3,4 NEON; else Go |
|                 | `DeinterleaveN(dsts, src)`          | Unpack N interleaved streams (any N) | N=2,4,8 AVX, N=3,6 AVX2 / N=2,3,4 NEON; else Go |
|                 | `CubicInterpDot(hist,a,b,c,d,x)`    | Fused cubic interp dot product| 4x / 2x                             |
|                 | `Int32ToFloat64Mul(dst, src, b)`    | Int32 samples times float64 factors (window), bit-exact | 4x (AVX) / 2x (SSE2) / 2x (NEON) |
|                 | `QuantizePow34Bands(dst,src,widths,scales,r,lim)` | Signed \|x*s\|^(3/4) + r to int32, per-band scale, bit-exact | 1.4-2.0x (SSE2) / 1.0-1.4x (NEON) |

`DotProductBatch` scores its `[][]float64` rows in groups of four, keeping the
query vector resident in registers across each group via a fused 4-row kernel on
AMD64 (AVX-512 and AVX+FMA) and ARM64 NEON instead of re-loading it per row.
A group with a row shorter than `vec`, and the last one to three rows, take the
per-row dot product. On AMD64 the 4-row kernel adds in another order than
`DotProduct`, so a result can differ from it in the last bits.

`Autocorrelate` computes the LPC autocorrelation `autoc[lag] = Σ x[i]·x[i-lag]`
used by FLAC-style encoders. It vectorizes across lags, one accumulator lane per lag,
and one pass over `x` advances up to 16 lags with AVX and 14 with NEON. Each sum keeps
the left-to-right order of the scalar loop and the multiply and add are never fused, so
the results are the same on every path and every architecture, NaN bit patterns aside.
Up to v1.20.0 arm64 fused them, as did the pure-Go loop on other architectures where the
compiler fuses, so results from there differ in the last bits. Short blocks and CPUs
without AVX or NEON use the pure-Go reference.

`VecMat` multiplies a row vector by a strided row-major matrix,
`dst[c] = Σ x[r]·m[r*stride+c]`. Store the matrix so each output is a column: one
accumulator lane per output column, one contiguous matrix row per step, so a
64x32 filterbank or a 62x62 spreading table is one call. Each column is summed
from +0.0 in ascending row order and every product rounds before its add (never
fused), so the result is bit-identical on every path, NaN bit patterns aside.
`stride` may exceed `len(dst)` for a narrower output window; `VecMat` panics if
`stride < len(dst)` or the matrix is too short.
The AVX kernels serve every AVX tier (AVX-512, AVX+FMA, AVX without FMA); CPUs
without AVX use the Go reference.

#### STFT (fused real-input short-time Fourier transform)

`STFTPlan` is the spectral front-end's missing middle: the library already covers
the post-FFT power spectrum (`c128.AbsSq`), mel projection (`DotProductBatch`),
and PCEN / log-mel normalization (`Exp`, `Mul`, `Log`), but not the transform.

Both `f64` and `f32` provide it (with `complex64` output for `f32`).

```go
plan, _ := f64.NewSTFTPlan(1024)               // power-of-two nfft; reuse across calls
bins := plan.NumBins()                         // nfft/2 + 1 (Hermitian half-spectrum)
nFrames := plan.NumFrames(len(signal), hop, f64.PadZero)

spec := make([][]complex128, nFrames)          // caller-owned output, one row per frame
for i := range spec { spec[i] = make([]complex128, bins) }
plan.STFT(spec, signal, hann, hop, f64.PadZero) // fills spec; returns frames written

// Flat, frame-contiguous power (stride NumBins) feeds DotProductBatch directly
// as a mel-filterbank projection, with no per-frame allocation:
power := make([]float64, nFrames*bins)
plan.STFTPowerInto(power, signal, hann, hop, f64.PadZero)
for f := range nFrames {
    f64.DotProductBatch(mel[f], filterbank, power[f*bins:(f+1)*bins])
}
```

The transform is a real-input FFT, about 2x cheaper than a full complex FFT. The
`PadMode` argument selects the framing convention: `NoPad` is the no-padding case
(frame `f` is `signal[f*hop : f*hop+nfft]`, matching librosa
`stft(..., center=False)`), while `PadZero` and `PadReflect` center each frame
with `nfft/2` of zero or reflect padding per side, matching librosa `center=True`
(`pad_mode="constant"` / `"reflect"`). `NumFrames` reports the frame count for a
given pad mode so you can size buffers. The centered output is pinned
against a librosa golden vector in the tests. The plan is allocation-free across
calls; a plan holds transform scratch, so use one plan per goroutine. `nfft` is
a power of two. A row shorter than `NumBins` holds the first bins of the full
one. The output is tolerance-stable, not bit-stable, across CPU tiers and
library versions.

The inverse direction is available too. `RFFT` and `IRFFT` are the single-frame
forward and inverse real FFT: `RFFT` transforms one windowed `nfft`-sample frame
to its Hermitian half-spectrum (bit-for-bit a `NoPad` STFT row, same pipeline),
and `IRFFT` inverts it back to `nfft` real samples scaled by `1/nfft`, following
the `numpy.fft.irfft` convention that the imaginary parts of the DC and Nyquist
bins are ignored, so `IRFFT(RFFT(x))` round-trips within tolerance. `ISTFT` is
the batched synthesis inverse of `STFT`: it overlap-adds the windowed inverse
frames and normalizes by the squared-window overlap (the librosa/scipy WOLA
convention), trimming per the same `PadMode`, so `ISTFT(STFT(x))` reconstructs
`x` for any window and hop whose squared overlap never vanishes. All three are
allocation-free and reuse the plan scratch (so one plan per goroutine), and
`ISTFT` is pinned against a librosa `istft` golden with a per-bin gain applied.
Like `STFT`, the inverse output is tolerance-stable, not bit-stable, across CPU
tiers and library versions.

#### FFT (in-place complex FFT plan)

`f64.FFTPlan` is the complex FFT the STFT runs on, exposed for power-of-two
lengths. It works in place on split real and imaginary slices and shares the
STFT's radix-4 core, so there is one FFT implementation in the package.

```go
plan, _ := f64.NewFFTPlan(65536)  // serves every power of two up to 65536
n := plan.Forward(re, im)         // X[k] = sum_j x[j]*exp(-2*pi*i*j*k/n); returns n
plan.Inverse(re, im)              // unscaled: Inverse(Forward(x)) = n*x
```

`Inverse` does not divide by `n` (`numpy.fft.ifft` and `STFTPlan.IRFFT` do), so
scale by `1/n` to normalize. A plan is read-only after construction and keeps no
scratch, so goroutines may share one plan when each owns its `re` and `im`; this
differs from `STFTPlan`. One plan built for the largest size serves every smaller
power of two, bit for bit what a dedicated plan for that size gives, so no plan
cache is needed. A length that is zero, not a power of two, above `MaxLen()`, or
different between `re` and `im` returns 0 and leaves the data untouched.
Results are tolerance-stable, not bit-stable, across CPU tiers.

A plan holds the twiddle tables and a short index table, about 21 bytes per unit of
`maxN` when log2(`maxN`) is even and 19 when it is odd (612,672 bytes at 32768,
1,400,128 bytes at 65536 on a 64-bit target). Building one is O(`maxN`):
`BenchmarkNewFFTPlan` on an i5-7260U takes about 0.74 ms at 32768 and 1.7 ms at
65536.

`f64.DFTPlan` transforms any length `n` from 1 to a capacity chosen at
construction, with the same definition and an unscaled `Inverse`. A power-of-two
`n` runs the `FFTPlan` core and matches `FFTPlan` bit for bit; any other `n` uses
Bluestein's chirp-z algorithm over power-of-two FFTs of size `nextpow2(2n-1)`.

```go
plan, _ := f64.NewDFTPlan(32769)  // serves every length from 1 to 32769
n := plan.Forward(re, im)         // any length: prime, odd, composite or power of two
```

The result for `n` depends only on `n` and the CPU tier, not on the capacity or on
earlier calls. The first call with a new non-power-of-two `n` retargets the plan
(`n` `math.Sincos` calls and one FFT into preallocated scratch, no allocation),
which costs 0.8 to 1.8 of a `Forward` call on an i5-7260U; alternating between two
non-power-of-two lengths retargets on every call, so keep one plan per length
there. Unlike `FFTPlan`, a `DFTPlan` holds scratch and is not safe for concurrent
use: use one plan per goroutine. Lengths above the capacity, and mismatched `re`
and `im`, return 0 and leave the data untouched.

A plan holds the `FFTPlan` tables for `Mc = nextpow2(2*capacity-1)` plus
`16*capacity + 32*Mc` bytes of chirp, kernel and work buffers, about
`53.3*Mc + 16*capacity` bytes when log2(`Mc`) is even and `50.7*Mc + 16*capacity`
when it is odd. On a 64-bit target:

| capacity | `Mc`   | bytes     |
|---------:|-------:|----------:|
| 4097     | 16384  | 940,368   |
| 8193     | 32768  | 1,792,336 |
| 32769    | 131072 | 7,167,312 |

`BenchmarkNewDFTPlan` on an i5-7260U takes about 0.5 ms at capacity 4097 and 3.5 ms at
32769; a `Forward` call takes about 24 us at `n` = 1000, 1.6 ms at 32767 and 3.3 ms at
32769, and 0.31 ms at 32768.

### `f32` - float32 Operations

Same API as `f64` but for `float32` with wider SIMD.

**Scope:** `f32` carries the audio/FFT/ML surface on top of the shared arithmetic
API: PCM sample-format conversions, split-format complex operations, and the
indexed/strided dot products (`DotProductIndexed`, `DotProductStrided`) used by
streaming DSP. These are f32-specific and have no f64 equivalent by design.

| Architecture    | SIMD Width  |
| --------------- | ----------- |
| AMD64 (AVX-512) | 16x float32 |
| AMD64 (AVX+FMA) | 8x float32  |
| AMD64 (SSE2)    | 4x float32  |
| ARM64 (NEON)    | 4x float32  |

**PCM conversion** (audio sample-format conversion, f32-specific; for int32 samples times a float64 window see `Int32ToFloat64Mul` in `f64`):

| Function | Description | SIMD Width |
| --- | --- | --- |
| `Int32ToFloat32Scale(dst, src, s)` | PCM int32 to normalized float | 8x (AVX) / 4x (NEON) |
| `Int32ToFloat32ScaleAdd(dst, a, src, s)` | Fused dequantize-accumulate `a[i] + float32(src[i])*s`, two roundings, never an FMA | 8x (AVX) / 4x (NEON) |
| `Int16ToFloat32Scale(dst, src, s)` | PCM int16 to normalized float | 8x (AVX2) / 4x (NEON) |
| `Float32ToInt16Scale(dst, src, s)` | Normalized float to PCM int16 | 8x (AVX2) / 4x (NEON) |
| `Float32ToInt32ScaleClamp(dst, src, s, o, lo, hi)` | Affine float to clamped int32, truncating (`int32(clamp(src*s+o, lo, hi))`) | 8x (AVX) / 4x (NEON) |
| `Float32ToInt32ScaleClampSigned(dst, mag, sign, s, o, lo, hi)` | The same for a magnitude, with the sign of `sign` | 8x (AVX) / 4x (NEON) |

Each but `Int32ToFloat32ScaleAdd` has an `Unsafe` variant that skips bounds reconciliation.

`Float32ToInt32ScaleClamp` keeps the multiply and add as two separate float32
roundings (never fused into an FMA), so it reproduces a scalar `float32(x*s)+o`
reference bit-for-bit.

**Bucket quantization** (f32-specific):

| Function | Description | SIMD Width |
| --- | --- | --- |
| `Float32ToUint8Bucket(dst, src, s, o, buckets)` | Affine float to a uint8 bucket index, truncating (`uint8(clamp(src*s+o, 0, buckets-1))`); NaN and +/-Inf inputs to 0 | 8x (AVX2) / 4x (NEON) |

`Float32ToUint8Bucket` keeps the multiply and add as two separate float32
roundings like `Float32ToInt32ScaleClamp`, has no `Unsafe` variant, and panics
unless `1 <= buckets <= 256`.

**Special functions** (f32-specific; no f64 equivalent):

| Function | Description | SIMD Width |
| --- | --- | --- |
| `ExpE1(dst, src)` | Exponential integral E1(x) (Abramowitz and Stegun 5.1.53 and 5.1.56); max relative error 4.7e-7 for 0 < x <= 82.9, +Inf for x <= 0, 0 for x >= 88 | 8x (AVX2+FMA) / 4x (NEON) |

`ExpE1InPlace` is the in-place form. The kernel is a single pass with its own
range-reduced exp core, so it does not inherit the roughly 7e-6 error of `Exp`.

**FIR filtering** (f32-specific):

| Function | Description | SIMD Width |
| --- | --- | --- |
| `PairSumScaleAdd(dst, acc, a, b, c)` | Symmetric-tap accumulate `acc[i] + c*(a[i]+b[i])` for linear-phase FIR | 8x (AVX) / 4x (NEON) |

`PairSumScaleAdd` rounds the pair sum, the product and the accumulate separately on every path (never an FMA, never `c*a + c*b`), so it is bit-identical to `Add`, `Scale`, `Add` through a temporary, NaN bit patterns aside. `dst` may equal `acc`, `a` or `b` exactly.

**IIR filtering** (f32-specific):

| Function | Description | SIMD Width |
| --- | --- | --- |
| `BiquadCascade(dst, src, coeffs, state)` | Direct Form I biquad cascade, state in and out, bit-exact with the scalar no-FMA recurrence (`coeffs` is `[b0 b1 b2 a1 a2]` and `state` is `[x1 x2 y1 y2]` per section) | 8 sections per pass (AVX2, NEON) / 4 (AVX) |
| `BiquadCascadeN(dst, src, coeffs, state)` | Multichannel `BiquadCascade`: planar `[][]float32` channels, shared `coeffs`, one `state` per channel; each channel is exactly what `BiquadCascade` gives it, NaN bit patterns aside | 2 channels x 1-2 sections per pass (AVX, NEON); other shapes per channel |

`BiquadCascade` runs one section per vector lane, skewed by two samples, so a
cascade of up to 8 sections costs a small multiple of one section's time per
sample rather than 8 times. Each product and sum rounds to float32 on its own (no FMA, no flush of subnormals), so
every non-NaN result is identical on every path and for any chunking of the
stream. It may run in place (`dst == src`), processes `min(len(dst), len(src))`
samples, and panics unless `len(coeffs)` is a positive multiple of 5 and
`len(state)` is 4 per section.

`BiquadCascadeN` filters several channels through the same cascade. For one or
two sections it puts channels 0 and 1, 2 and 3, and so on into the four lanes of
one kernel, so two channels cost about what one does. Every channel's output and
state are exactly what `BiquadCascade` gives it (NaN bit patterns aside), so a
stream can switch between the two at any chunk boundary; an odd last channel,
longer cascades and pairs too short to pay for the kernel run per channel
through `BiquadCascade`'s path.

`InterleaveN`/`DeinterleaveN` add an 8-stream AVX path (8x8 register transpose) and
a 3-stream AVX2 path (per-stream `VPERMPS` gathers merged with `VPBLENDD`, since 3
streams do not map onto a clean register transpose) on top of the shared N=2/4 (AVX)
and N=2/3/4/6/8 (NEON) kernels; all other stream counts use the allocation-free
generic path. The N=3 case is the 16k -> 48k upsample hot path: the AVX2
gather/blend kernel runs roughly 2.8x (interleave) and 3.2x (deinterleave) over the
generic loop on AVX2. The ARM64 N=6 (5.1 audio) and N=8 (7.1 audio) NEON kernels zip
adjacent channel pairs at `.4S` so each 64-bit lane holds a frame pair, then store
with `ST3`/`ST4` at `.2D` (the inverse via `LD3`/`LD4` plus `UZP1`/`UZP2`); they run
roughly 4.4x (N=6) and 3.4x-4.6x (N=8) over the generic loop on the Raspberry Pi 5.
The 6-stream AVX2 path (the 8k -> 48k upsample) zips stream pairs into three
double-wide pair streams, then reuses the f64 N=3 interleave on those pairs, so it
needs no index tables; it runs roughly 2x (interleave and deinterleave) on AVX2.
`f64` adds N=3 and N=6 (AVX2) plus N=8 (AVX), processing 4 frames per block (a YMM holds
4 doubles): N=3 uses immediate `VPERMPD` gathers merged with `VBLENDPD`, N=6 zips pairs
at 128-bit-lane granularity with `VPERM2F128` (roughly 4x interleave, 1.5x deinterleave),
and N=8 runs two stacked 4x4 transposes (streams 0-3 fill each frame's low YMM, streams
4-7 the high YMM).

**Row-major batch dot products** (for flat vector stores):

| Function | Description |
| --- | --- |
| `DotProductIndexed(dst, base, query, rowIDs, dims) bool` | Scores selected row-major rows by `uint32` row ID without building `[][]float32`; returns whether an optimized SIMD batch kernel handled at least one batch. |
| `DotProductStrided(dst, base, query, rowCount, dims, stride) bool` | Scores contiguous or fixed-stride row-major rows; returns whether an optimized SIMD batch kernel handled at least one batch. |

Both APIs are allocation-free. The batched SIMD kernel covers AMD64 (AVX-512 / AVX+FMA) and ARM64 (NEON); unsupported CPUs, fewer than four rows, very large shapes, tails, and ragged inputs use the per-row fallback.

`DotProductBatch` scores its `[][]float32` rows in groups of four, keeping the
query vector resident in registers across each group instead of re-loading it
for every row. The fused 4-row kernel runs on AVX-512, AVX+FMA, and ARM64 NEON;
a group with a row shorter than `vec`, and the last one to three rows, take the
per-row dot product. On AMD64 the 4-row kernel adds in another order than
`DotProduct`, so a result can differ from it in the last bits.

**Additional split-format complex operations** (for FFT pipelines with separate real/imag arrays):

| Category   | Function                              | Description                        | SIMD Width       |
| ---------- | ------------------------------------- | ---------------------------------- | ---------------- |
| **Complex**| `MulComplex(dstRe,dstIm,aRe,aIm,bRe,bIm)` | Split-format complex multiply  | 8x (AVX+FMA) / 4x (NEON) |
|            | `MulConjComplex(dstRe,dstIm,aRe,aIm,bRe,bIm)` | Multiply by conjugate      | 8x / 4x          |
|            | `AbsSqComplex(dst,aRe,aIm)`           | Magnitude squared                  | 8x / 4x          |
|            | `ButterflyComplex(uRe,uIm,lRe,lIm,twRe,twIm)` | FFT butterfly with twiddle | 8x / 4x          |
|            | `ButterflyComplexStage(re,im,span,twRe,twIm)` | One whole radix-2 DIT stage (any span) | 8x / 4x |
|            | `ButterflyComplexStage4(re,im,span,tw1..tw3)` | One whole radix-4 DIT stage (two radix-2 stages in one pass) | 8x / 4x |
|            | `RealFFTUnpack(outRe,outIm,zRe,zIm,twRe,twIm)` | Real FFT unpack step     | 8x / 4x          |
|            | `RealFFT.Forward(re,im,src,window)` (`NewRealFFT(n)`) | Real FFT, power-of-two size from 128 to 8192, same bits on every path | 8x (AVX2) / 4x (SSE2, NEON) |
| **Utility**| `Reverse(dst, src)`                   | Reverse slice order                | 8x / 4x          |
|            | `AddSub(sum, diff, a, b)`             | Fused sum and difference           | 8x / 4x          |
|            | `CopySign(dst, mag, sign)`            | Magnitude of one slice, sign of another | 8x (AVX) / 4x (SSE2, NEON) |
|            | `AbsPow34(dst, src)`                  | 3/4 power of the magnitude         | 8x (AVX) / 4x (SSE2, NEON) |
|            | `Log10FlooredAffine(dst, src, floor, alpha, beta)` | alpha*log10(max(src, floor)) + beta in one pass, for decibel scales | 8x (AVX2+FMA) / 4x (NEON) |

`RealFFT` returns the same result bits on every CPU and architecture (the sign and payload of a NaN aside), while the bits of `STFTPlan.RFFT` depend on the CPU. The operation order is part of the API and is written out in the documentation of the type, so other code can reproduce the results.

**Sliding-window argmin** (batched slide-window minimum search, f32-specific; no f64 equivalent):

| Function | Description | SIMD Width |
| --- | --- | --- |
| `MinIdxOfSum(a, b) (int, float32)` | Pairwise argmin of `a[i]+b[i]`, ties resolve to the lowest index | Pure Go |
| `MinIdxOfSumRows(vals, idxs, a, k, base, slide)` | Batched sliding-window argmin: row `r` scores `a[i]+k[base+r*slide+i]` for every `i`, writing the winning value and index per row | 16x/8x/4x (AVX2) / 8x/4x (NEON) |
| `MinIdxOfSumRowsAdd(dst, idxs, node, a, k, base, slide, limit, sentinel)` | Fused Viterbi step: per row the same argmin, then `node[r]+min` and the index when `min < limit`, otherwise `sentinel` and index -1 | 16x/8x/4x (AVX2) / 8x/4x (NEON) |

`MinIdxOfSum` stays scalar on every path by design: at the motivating sizes (n around 11 to 17) a pairwise kernel projects to cap near 1.5x, not enough to justify a separate assembly path, so `MinIdxOfSumRows` exists to batch many argmin rows into one call. `MinIdxOfSumRows` routes slide +1 and slide -1 (the sliding-window shapes) through SIMD in blocks of 16, 8 and 4 rows on AMD64 AVX2 and of 8 and 4 rows on ARM64 NEON. Two or more leftover rows go to a block that overlaps finished rows, which recomputes them bit for bit; a single one is cheaper in Go. Non-unit slides, calls of fewer than 4 rows and hosts without the SIMD tier take the pure-Go reference. Every path is bit-exact: each candidate is a single float32 addition (never fused), ties resolve to the lowest index, and NaN candidates never displace the incumbent.

`MinIdxOfSumRowsAdd` shares those search kernels and adds the gate and the node add in registers: the gate tests the row minimum alone (NaN, equality with `limit` and an empty `a` are all dead), `idxs[r] == -1` exactly on rows that took the sentinel, and `node[r]+min` is one rounding. `dst` may equal `node` exactly; no block overlaps then, since recomputing a row would add its minimum a second time, and the last one to three rows run in Go.

### `f16` - float16 (Half-Precision) Operations

IEEE 754 half-precision floating-point operations, optimized for ML inference, audio DSP, and memory-bandwidth-bound workloads.

`Float16` is a storage type. On ARM64 the full operation set runs on NEON; on AMD64 the `ToFloat32Slice`/`FromFloat32Slice` conversions use F16C hardware instructions (`VCVTPH2PS`/`VCVTPS2PH`, available on every AVX2-capable x86 since 2012) while the other ops use the pure-Go reference (x86 has no half-precision arithmetic outside AVX512-FP16).

```go
import "github.com/tphakala/simd/f16"

// Convert between float32 and float16
h := f16.FromFloat32(3.14)
f := f16.ToFloat32(h)

// Vector operations (same API as f32/f64)
a := make([]f16.Float16, 1024)
b := make([]f16.Float16, 1024)
dst := make([]f16.Float16, 1024)

f16.Add(dst, a, b)           // Element-wise addition
dot := f16.DotProduct(a, b)  // Dot product (returns float32)
f16.ReLU(dst, a)             // Activation functions
```

| Category        | Function                            | Description                   | SIMD Width       |
| --------------- | ----------------------------------- | ----------------------------- | ---------------- |
| **Conversion**  | `ToFloat32(h)`                      | FP16 → float32                | Scalar           |
|                 | `FromFloat32(f)`                    | float32 → FP16                | Scalar           |
|                 | `ToFloat32Slice(dst, src)`          | Batch FP16 → float32          | 8x (F16C) / 8x (NEON+FP16) |
|                 | `FromFloat32Slice(dst, src)`        | Batch float32 → FP16          | 8x (F16C) / 8x (NEON+FP16) |
| **Arithmetic**  | `Add(dst, a, b)`                    | Element-wise addition         | 8x (NEON+FP16)   |
|                 | `Sub(dst, a, b)`                    | Element-wise subtraction      | 8x (NEON+FP16)   |
|                 | `Mul(dst, a, b)`                    | Element-wise multiplication   | 8x (NEON+FP16)   |
|                 | `Div(dst, a, b)`                    | Element-wise division         | 8x (NEON+FP16)   |
|                 | `Scale(dst, a, s)`                  | Multiply by scalar            | 8x (NEON+FP16)   |
|                 | `AddScalar(dst, a, s)`              | Add scalar                    | 8x (NEON+FP16)   |
|                 | `FMA(dst, a, b, c)`                 | Fused multiply-add: a*b+c     | 8x (NEON+FP16)   |
|                 | `AddScaled(dst, alpha, s)`          | dst += alpha*s (AXPY)         | 8x (NEON+FP16)   |
| **Unary**       | `Abs(dst, a)`                       | Absolute value                | 8x (NEON+FP16)   |
|                 | `Neg(dst, a)`                       | Negation                      | 8x (NEON+FP16)   |
|                 | `Sqrt(dst, a)`                      | Square root                   | 8x (NEON+FP16)   |
|                 | `Reciprocal(dst, a)`                | Reciprocal (1/x)              | 8x (NEON+FP16)   |
| **Reduction**   | `DotProduct(a, b)` → float32        | Dot product                   | 8x (NEON+FP16)   |
|                 | `DotProductF32(a, b)` → float32     | Dot product (FP32 widen)      | 8x (NEON)        |
|                 | `Sum(a)` → float32                  | Sum of elements               | 8x (NEON+FP16)   |
|                 | `Min(a)`                            | Minimum value                 | 8x (NEON+FP16)   |
|                 | `Max(a)`                            | Maximum value                 | 8x (NEON+FP16)   |
|                 | `MinIdx(a)`                         | Index of minimum              | Pure Go          |
|                 | `MaxIdx(a)`                         | Index of maximum              | Pure Go          |
| **Statistical** | `Mean(a)` → float32                 | Arithmetic mean               | 8x (NEON+FP16)   |
|                 | `Variance(a)` → float32             | Population variance           | 8x (NEON)        |
|                 | `StdDev(a)` → float32               | Standard deviation            | 8x (NEON)        |
| **Vector**      | `EuclideanDistance(a, b)` → float32 | L2 distance                   | 8x (NEON)        |
|                 | `Normalize(dst, a)`                 | Unit vector normalization     | 8x (NEON+FP16)   |
|                 | `CumulativeSum(dst, a)`             | Running sum                   | Sequential       |
| **Range**       | `Clamp(dst, a, min, max)`           | Clamp to range                | 8x (NEON+FP16)   |
|                 | `ClampScale(dst, src, min, max, s)` | Fused clamp and scale         | 8x (NEON)        |
| **Activation**  | `ReLU(dst, src)`                    | Rectified Linear Unit, NaN gives NaN | 8x (NEON+FP16)   |
|                 | `Sigmoid(dst, src)`                 | Sigmoid: 1/(1+e^-x)           | Pure Go          |
|                 | `Tanh(dst, src)`                    | Hyperbolic tangent            | Pure Go          |
|                 | `Exp(dst, src)`                     | Exponential e^x               | Pure Go          |
| **Batch**       | `DotProductBatch(r, rows, v)`       | Multiple dot products         | 8x (NEON+FP16)   |
| **Signal**      | `ConvolveValid(dst, sig, k)`        | FIR filter / convolution      | Pure Go          |
|                 | `AccumulateAdd(dst, src, off)`      | Overlap-add: dst[off:] += src | 8x (NEON+FP16)   |
| **Audio**       | `Interleave2(dst, a, b)`            | Pack stereo: [L,R,L,R,...]    | 8x (NEON)        |
|                 | `Deinterleave2(a, b, src)`          | Unpack stereo to channels     | 8x (NEON)        |

**Key characteristics:**

- **Storage**: IEEE 754 half-precision (1 sign, 5 exponent, 10 mantissa bits)
- **Precision**: ~3.3 decimal digits, range ~6×10⁻⁸ to 65504
- **Reductions**: Accumulate in float32 for numerical stability
- **Memory efficiency**: 2x bandwidth vs float32 (8 elements per 128-bit NEON vector)
- **DotProduct saturation**: On ARM64 with FP16 SIMD, `DotProduct` computes per-element products in FP16 and saturates to ±Inf when `|a[i] * b[i]| > 65504`. Use `DotProductF32` (FP32 widening before multiply, ~1.5-2x slower) for audio DSP or raw-signal inputs that can produce out-of-range products.
- **FP32-widened ops**: `DotProductF32`, `EuclideanDistance`, `Variance`, `StdDev`, and `ClampScale` widen each FP16 lane to FP32 before arithmetic, so they match the pure-Go reference and never saturate. They use only base-NEON instructions (the `FCVTL`/`FCVTN` conversions are ARMv8.0-A, not the FEAT_FP16 extension), so they run on any ARM64 NEON core, including non-FP16 parts (Cortex-A72/A53). `Interleave2`/`Deinterleave2` are likewise bit-exact 16-bit lane permutes (`ZIP`/`UZP`) that run on any ARM64 NEON core.

**Benchmark (1024 elements, Raspberry Pi 5 / Cortex-A76, zero allocations):**

| Operation         | SIMD   | Pure Go  | Speedup   |
| ----------------- | ------ | -------- | --------- |
| EuclideanDistance | 481 ns | 5996 ns  | **12.5x** |
| Variance          | 506 ns | 8971 ns  | **17.7x** |
| Interleave2       | 177 ns | 2159 ns  | **12.2x** |
| Deinterleave2     | 177 ns | 2166 ns  | **12.2x** |
| ClampScale        | 531 ns | 12788 ns | **24.1x** |

**Hardware requirements:**

- **Native FP16 SIMD**: ARM64 with FEAT_FP16 (ARMv8.2-A+)
  - Apple Silicon (M1/M2/M3/M4) ✅
  - Cortex-A55, A75, A76, A77, A78, X1, X2, X3 ✅
  - Raspberry Pi 5 (Cortex-A76) ✅
- **Pure Go fallback**: All other platforms
  - Raspberry Pi 3/4 (Cortex-A53/A72 - ARMv8.0) - works but no SIMD acceleration
  - AMD64 - works but no SIMD acceleration

### `c128` - complex128 Operations

SIMD-accelerated complex number operations for FFT-based signal processing.

**Scope:** `c64`/`c128` are deliberately small, FFT-pipeline helper sets (multiply,
conjugate-multiply, dot/Hermitian products, scale, add/sub, abs/absSq, conj). They
are not a general complex-arithmetic surface; operations outside the FFT pipeline
are intentionally absent.

| Category       | Function             | Description                        | SIMD Width              |
| -------------- | -------------------- | ---------------------------------- | ----------------------- |
| **Arithmetic** | `Mul(dst, a, b)`     | Complex multiplication             | 4x (AVX-512) / 2x (AVX) |
|                | `MulConj(dst, a, b)` | Multiply by conjugate: a × conj(b) | 4x / 2x                 |
|                | `Scale(dst, a, s)`   | Scale by complex scalar            | 4x / 2x                 |
|                | `Add(dst, a, b)`     | Complex addition                   | 4x / 2x                 |
|                | `Sub(dst, a, b)`     | Complex subtraction                | 4x / 2x                 |
| **Reduction**  | `DotProduct(a, b)`     | Complex dot product sum(a·b)       | 2x (AVX) / 1x (SSE2, NEON) |
|                | `DotProductConj(a, b)` | Hermitian inner product sum(a·conj(b)) | 2x (AVX) / 1x (SSE2, NEON) |
| **Unary**      | `Abs(dst, a)`        | Complex magnitude \|a + bi\|       | 4x (AVX-512) / 2x (AVX) |
|                | `AbsSq(dst, a)`      | Magnitude squared \|a + bi\|²      | 4x / 2x                 |
|                | `Conj(dst, a)`       | Complex conjugate: a - bi          | 4x / 2x                 |
| **Conversion** | `FromReal(dst, src)` | Real to complex: src → src+0i      | 2x (AVX-512/AVX) / 2x (NEON) |
| **Fused**      | `MulReal(dst, a, s)` | Real per-bin scale: s[k]·a[k]      | scalar (pure Go)        |

These operations are designed for FFT-based signal processing pipelines:

```go
import "github.com/tphakala/simd/c128"

// Frequency-domain multiplication (FFT convolution)
signalFFT := make([]complex128, n)
kernelFFT := make([]complex128, n)
result := make([]complex128, n)
magnitude := make([]float64, n)

// Frequency-domain filtering
c128.Mul(result, signalFFT, kernelFFT)          // Complex multiply
c128.MulConj(result, signalFFT, kernelFFT)      // Cross-correlation

// Spectrogram and magnitude analysis
c128.Abs(magnitude, signalFFT)                  // Extract magnitude for display
```

**Use Cases:**

- **Abs/AbsSq**: Spectrograms, power spectral density, frequency analysis
- **Conj**: Cross-correlation, frequency-domain filtering
- **Mul/MulConj**: FFT-based convolution, filtering, correlation

**Benchmark (1024 elements, Intel Core i7-1260P, AVX+FMA):**

| Operation | SIMD    | Pure Go | Speedup   |
| --------- | ------- | ------- | --------- |
| Mul       | 252 ns  | 679 ns  | **2.7x**  |
| MulConj   | 260 ns  | 723 ns  | **2.8x**  |
| Scale     | 193 ns  | 643 ns  | **3.3x**  |
| Add       | 165 ns  | 461 ns  | **2.8x**  |
| Abs       | 661 ns  | 2252 ns | **3.4x**  |
| AbsSq     | 228 ns  | 430 ns  | **1.9x**  |
| Conj      | 125 ns  | 405 ns  | **3.2x**  |

### `c64` - complex64 Operations

SIMD-accelerated single-precision complex number operations. Like `c128`, this is
a deliberately small FFT-pipeline helper set (see the `c128` scope note). On amd64
the SIMD floor is SSE4.1 (the "SSE2" routines use `BLENDPS`), one tier above the
other float packages.

| Category       | Function             | Description                        | SIMD Width                        |
| -------------- | -------------------- | ---------------------------------- | --------------------------------- |
| **Arithmetic** | `Mul(dst, a, b)`     | Complex multiplication             | 8x (AVX-512) / 4x (AVX) / 2x (NEON) |
|                | `MulConj(dst, a, b)` | Multiply by conjugate: a × conj(b) | 8x / 4x / 2x                      |
|                | `Scale(dst, a, s)`   | Scale by complex scalar            | 8x / 4x / 2x                      |
|                | `Add(dst, a, b)`     | Complex addition                   | 8x / 4x / 2x                      |
|                | `Sub(dst, a, b)`     | Complex subtraction                | 8x / 4x / 2x                      |
| **Reduction**  | `DotProduct(a, b)`     | Complex dot product sum(a·b)       | 4x (AVX) / 2x (SSE, NEON) |
|                | `DotProductConj(a, b)` | Hermitian inner product sum(a·conj(b)) | 4x (AVX) / 2x (SSE, NEON) |
| **Unary**      | `Abs(dst, a)`        | Complex magnitude \|a + bi\|       | 8x / 4x / 2x                      |
|                | `AbsSq(dst, a)`      | Magnitude squared \|a + bi\|²      | 8x / 4x / 2x                      |
|                | `Conj(dst, a)`       | Complex conjugate: a - bi          | 8x / 4x / 2x                      |
| **Conversion** | `FromReal(dst, src)` | Real to complex: src → src+0i      | 8x / 4x / 2x                      |
| **Fused**      | `MulReal(dst, a, s)` | Real per-bin scale: s[k]·a[k]      | scalar (pure Go)                  |

Same API as `c128` but for `complex64` with 2x wider SIMD (8 bytes vs 16 bytes per element):

```go
import "github.com/tphakala/simd/c64"

// Single-precision FFT processing
signalFFT := make([]complex64, n)
kernelFFT := make([]complex64, n)
result := make([]complex64, n)
magnitude := make([]float32, n)

c64.Mul(result, signalFFT, kernelFFT)     // Complex multiply
c64.Abs(magnitude, signalFFT)              // Extract magnitude
```

### `cint` - fixed-point complex Operations

SIMD-accelerated fixed-point (integer) complex arithmetic (truncating Q15 multiplies, wrapping adds), the integer analog of `c64`/`c128`. Complex data is int32 real/imaginary interleaved (`[r0, i0, r1, i1, ...]`); twiddle factors are int16 Q15, laid out the same interleaved way. This is what a fixed-point codec (a bit-exact integer Opus port, kissfft-style FFTs) needs, since float complex arithmetic would not reproduce the twiddle multiply's defined Q15 rounding bit-for-bit. On amd64 the SIMD floor is AVX2 (`VPMULDQ`).

| Category       | Function              | Description                                                            | SIMD Width            |
| -------------- | --------------------- | --------------------------------------------------------------------- | --------------------- |
| **Arithmetic** | `Mul(dst, a, tw)`     | Complex multiply `C_MUL`, `dst = a * tw` (truncating Q15 per product)  | 4x (AVX2) / 4x (NEON) |
|                | `MulConj(dst, a, tw)` | Multiply by conjugated twiddle                                        | 4x (AVX2) / 4x (NEON) |
|                | `MulByScalar(a, s)`   | In-place scale every lane by an int16 Q15 scalar (`C_MULBYSCALAR`)     | 4x (AVX2) / 4x (NEON) |
|                | `Add(dst, a, b)`      | Wrapping complex add (`C_ADD`)                                        | 4x (AVX2) / 4x (NEON) |
|                | `Sub(dst, a, b)`      | Wrapping complex subtract (`C_SUB`)                                   | 4x (AVX2) / 4x (NEON) |

```go
import "github.com/tphakala/simd/cint"

data := make([]int32, n*2)     // interleaved complex: [r0, i0, r1, i1, ...]
twiddles := make([]int16, n*2) // Q15 twiddle factors, same interleaved layout
dst := make([]int32, n*2)

cint.Mul(dst, data, twiddles)  // C_MUL: dst = data * twiddle, truncating Q15 per product
cint.MulByScalar(data, 16384)  // in-place Q15 scale, 16384 = 0.5 in Q15
cint.Add(dst, dst, data)       // wrapping complex add: dst = dst + data
```

`S_MUL(x, c) = int32(int64(x)*int64(c) >> 15)` is a single truncating Q15 shift per product (no rounding constant, the same operation as libopus `MULT16_32_Q15`); adds and subtracts wrap in int32. The AVX2 `Mul` keeps the data interleaved and reuses the `ScaleQ15` `VPMULDQ` recombine (four even-lane half-products, `VPBLENDD` to re-interleave), while NEON deinterleaves with `LD2` and re-interleaves with `ST2`. Every op clamps to the minimum length and masks to whole complex pairs, `dst` may alias `a` in place, and all are zero-allocation and bit-exact across the amd64 AVX2, arm64 NEON and pure-Go backends.

### `i32` - int32 Operations

SIMD-accelerated integer-domain operations for integer-DSP hot loops, where the per-sample work is integer arithmetic and channel (de)interleaving rather than floating-point math:

| Category       | Function                   | Description                                            | SIMD Width            |
| -------------- | -------------------------- | ------------------------------------------------------ | --------------------- |
| **Interleave** | `Interleave2(dst, a, b)`   | Pack two channels into interleaved stereo              | 8x (AVX) / 4x (NEON)  |
|                | `Deinterleave2(a, b, src)` | Split interleaved stereo into two channels             | 8x (AVX) / 4x (NEON)  |
| **PCM bytes**  | `Interleave2Int16LE(dst, a, b)` | Pack the low 16 bits of two channels into little-endian PCM bytes | 16x (AVX2) / 16x (NEON) |
|                | `Interleave2Int24LE(dst, a, b)` | Pack the low 24 bits of two channels into little-endian PCM bytes, 3 per sample | 8x (AVX2) / 8x (NEON) |
|                | `Deinterleave2Int16LE(a, b, src)` | Unpack two channels from little-endian 16-bit PCM bytes, sign-extended | 16x (AVX2) / 8x (NEON) |
|                | `Deinterleave2Int24LE(a, b, src)` | Unpack two channels from little-endian 24-bit PCM bytes, sign-extended | 8x (AVX2) / 8x (NEON) |
|                | `PackInt16LE(dst, a)`      | Pack the low 16 bits of one channel into little-endian PCM bytes | 16x (AVX2) / 32x (NEON) |
|                | `PackInt24LE(dst, a)`      | Pack the low 24 bits of one channel into little-endian PCM bytes, 3 per sample | 32x (AVX2) / 16x (NEON) |
|                | `Interleave2Int16LESaturate(dst, a, b, shift)` | Shift two channels right with rounding, limit them to the int16 range and pack them into little-endian PCM bytes | 8x (AVX2) / 8x (NEON) |
|                | `PackInt16LESaturate(dst, a, shift)` | The same for one channel | 16x (AVX2) / 8x (NEON) |
|                | `UnpackInt16LE(dst, src)`  | Unpack one channel from little-endian 16-bit PCM bytes, sign-extended | 16x (AVX2) / 16x (NEON) |
|                | `UnpackInt24LE(dst, src)`  | Unpack one channel from little-endian 24-bit PCM bytes, sign-extended | 16x (AVX2) / 16x (NEON) |
| **Arithmetic** | `Add(dst, a, b)`           | Element-wise add `dst = a + b`                         | 8x (AVX2) / 4x (NEON) |
|                | `Sub(dst, a, b)`           | Element-wise subtract `dst = a - b`                    | 8x (AVX2) / 4x (NEON) |
|                | `Abs(dst, a)`              | Wrapping absolute value (`abs(MinInt32) = MinInt32`)   | 8x (AVX2) / 4x (NEON) |
|                | `Clamp(dst, a, minVal, maxVal)` | Limit each element to a range, `dst[i] = min(max(a[i], minVal), maxVal)` | 16x (AVX2) / 8x (NEON) |
| **Sign**       | `NegWhereNeg(dst, mag, sign)` | Branchless conditional negate: `dst[i] = -mag[i]` where `sign[i]`'s float32 sign bit is set, else `mag[i]` | 8x (AVX2) / 4x (NEON) |
| **Reduction**  | `MinMax(res) (min, max)`   | Signed int32 per-slice minimum and maximum in one pass | 8x (AVX2) / 4x (NEON) |
|                | `Sum(a) int32`             | Wrapping int32 total of a slice                        | 8x (AVX2) / 4x (NEON) |
|                | `SumAbsShifted(a, shift) int32` | Wrapping int32 sum of `abs(a[i] >> shift)`, an L1 norm of shifted samples | 8x (AVX2) / 4x (NEON) |
|                | `MaxAbs(a) int32`          | Peak magnitude as `max(maxVal, -minVal)` with a wrapping negate (not per-lane abs; libopus `celtMaxabs32` uses this form) | 8x (AVX2) / 4x (NEON) |
|                | `DotProduct(a, b) int64`   | Dot product of int32 slices, wrapping int64            | 8x (AVX2) / 8x (NEON) |
|                | `SumSqShiftedQ31(a, shift) int32` | Wrapping int32 sum of `MULT32_32_Q31(a[i]<<shift, a[i]<<shift)`, a band-energy reduction (as in libopus `compute_band_energies`) | 8x (AVX2) / 4x (NEON) |
| **Fixed-point** | `ScaleQ31(dst, a, k)`      | Truncating Q31 scale-by-scalar, `dst[i] = int32(int64(a[i])*int64(k) >> 31)` (`MULT32_32_Q31`) | 8x (AVX2) / 8x (NEON) |
|                 | `ScaleQ15(dst, a, k)`      | Truncating Q15 scale-by-scalar, `dst[i] = int32(int64(k)*int64(a[i]) >> 15)` (`MULT16_32_Q15`) | 8x (AVX2) / 8x (NEON) |
|                 | `GainQ31(dst, a, g, preShift, postShift)` | Fused Q31 gain: input pre-shift, `MULT32_32_Q31` core, rounding requant, `dst[i] = PSHR32(MULT32_32_Q31(SHL32(a[i], preShift), g), postShift)` | 8x (AVX2) / 8x (NEON) |
|                 | `ShiftRight(dst, a, shift)` | Arithmetic right shift, `dst[i] = a[i] >> shift` | 8x (AVX2) / 8x (NEON) |
|                 | `ShiftRightRound(dst, a, shift)` | Rounding right shift, `dst[i] = (a[i] + (1<<shift)/2) >> shift` in wrapping int32 (`PSHR32`) | 8x (AVX2) / 8x (NEON) |
|                 | `ShiftLeft(dst, a, shift)` | Wrapping left shift, `dst[i] = a[i] << shift` | 16x (AVX2) / 16x (NEON) |
|                 | `Butterfly(lo, hi)`        | In-place FWHT/Haar radix-2 step, `lo,hi = lo+hi, lo-hi` (wrapping) | 8x (AVX2) / 4x (NEON) |
|                 | `FIRValidQ15(dst, x, taps)` | Valid convolution, int32 data x int16 Q15 taps, per-product truncation, wrapping accumulate | 8x (AVX2) / 8x (NEON) |
|                 | `FIRSymValidQ15(dst, x, center, pairs)` | Symmetric valid convolution (center tap + K mirror pairs), each pair folded before a single Q15 truncation, wrapping accumulate | 8x (AVX2) / 8x (NEON) |
|                 | `WindowOverlapAddQ31(dst, a, b, w)` | Window two blocks of n samples with a Q31 window of 2n and overlap-add them, `dst[i] = r(a[i]*w[2n-1-i] - b[n-1-i]*w[i])`, `dst[2n-1-i] = r(a[i]*w[i] + b[n-1-i]*w[2n-1-i])`, rounded | 8x (AVX2) / 4x (NEON) |

```go
import "github.com/tphakala/simd/i32"

left := make([]int32, n)
right := make([]int32, n)
stereo := make([]int32, n*2)

i32.Interleave2(stereo, left, right)   // [l0, r0, l1, r1, ...]
i32.Deinterleave2(left, right, stereo) // inverse: split back to channels

pcm := make([]byte, n*6)
i32.Interleave2Int24LE(pcm, left, right)   // the same order as 24-bit little-endian PCM bytes
i32.Deinterleave2Int24LE(left, right, pcm) // inverse, sign-extended to int32
i32.PackInt24LE(pcm, left)                 // one channel, 3 bytes per sample
i32.UnpackInt24LE(left, pcm)               // inverse, clamped to len(left) samples

dst := make([]int32, n)
i32.Add(dst, left, right) // element-wise dst = left + right
i32.Sub(dst, left, right) // element-wise dst = left - right
i32.Abs(dst, left)        // element-wise |left|, wrapping at MinInt32

mn, mx := i32.MinMax(left) // smallest and largest value in one signed pass
total := i32.Sum(left)     // wrapping int32 total
peak := i32.MaxAbs(left)   // peak magnitude = max(max, -min)

i32.ScaleQ15(dst, left, 16384) // truncating Q15 scale, 16384 = 0.5 in Q15
i32.Butterfly(left, right)     // in-place Haar step: left,right = left+right, left-right
```

`Interleave2` and `Deinterleave2` are pure 32-bit-lane movement, so their kernels reuse the proven `f32` shuffle/permute encodings (AVX `VUNPCKLPS`/`VPERM2F128`, NEON `ZIP`/`UZP` on `.4S`); the bit pattern of each lane is irrelevant, so negative values and the type extremes round-trip exactly. The `Int16LE` and `Int24LE` functions drop the bits above the sample width when they write (truncation, not saturation; the `Int16LESaturate` functions round and saturate instead), sign-extend when they read, and use the same little-endian bytes on every architecture. `Add`, `Sub` and `Abs` do element-wise integer-ALU work on 256-bit (AVX2) / 128-bit (NEON) lanes with two's-complement wraparound, so they are bit-identical to the pure-Go reference across the full int32 range; `Abs` wraps the one out-of-range magnitude (`abs(MinInt32) = MinInt32`) rather than saturating. `Sum` accumulates in int32 with the same wraparound, and because wrapping addition is associative its lane split and horizontal reduction are bit-identical to the sequential loop even on overflowing inputs. `MinMax` returns the smallest and largest int32 in one signed pass (`VPMINSD`/`VPMAXSD` on AVX2, `SMIN`/`SMAX` with single-instruction `SMINV`/`SMAXV` folds on NEON); since min/max of int32 has no accumulation order, the SIMD paths are bit-identical to the pure-Go reference by construction (~10x AVX2, ~5x NEON). All zero-allocation. The fixed-point building blocks `ScaleQ31` and `ScaleQ15` are truncating scale-by-scalar multiplies (the integer `MULT32_32_Q31` and `MULT16_32_Q15`: a 64-bit product arithmetically shifted back into int32 with no rounding constant), `GainQ31` fuses that `MULT32_32_Q31` core with an input `SHL32` pre-shift and a rounding `PSHR32` output requant in a single pass (the integer-Opus denormalise-bands gain application), `Butterfly` is the Haar/FWHT radix-2 combine (`lo, hi = lo+hi, lo-hi`), `FIRValidQ15` is the int32 valid convolution against int16 Q15 taps, quantized per product (not once at the end), and `FIRSymValidQ15` is its symmetric-pair-folded companion (a center tap plus K mirror pairs) that pre-adds each mirror pair `x[c-k]+x[c+k]` with a wrapping int32 add BEFORE a single Q15 truncation, so a pair contributes one truncation rather than two, reproducing libopus `comb_filter_const_c` bit-for-bit where per-product `FIRValidQ15` cannot, and `ShiftRight` and `ShiftRightRound` are the plain and the rounding (`PSHR32`) arithmetic right shift; `WindowOverlapAddQ31` sums its products in int64, rounds half up and wraps the result to int32; all except it, `GainQ31` and `ShiftRightRound` (whose `PSHR32` step rounds half up at shifts of 1 to 30) truncate rather than round and carry no rounding constant. `MaxAbs` is the `celtMaxabs32` peak magnitude (`max(maxVal, -minVal)`) built on the same signed `MinMax` scan, `SumSqShiftedQ31` is the `compute_band_energies` band-energy reduction (the wrapping int32 sum of `MULT32_32_Q31(a[i]<<shift, a[i]<<shift)`, where the per-band `SHL32` pre-shift is applied before the widening square so it wraps in int32 like the other Q31 primitives), and `NegWhereNeg` is a branchless conditional negate driven by a parallel float32 sign stream. Every one wraps in int32 (no saturation), except `DotProduct` and `WindowOverlapAddQ31`, whose sums wrap in int64; all are bit-exact on every target with no relaxed tier, and allocation-free. These are the integer-DSP and fixed-point-codec (integer Opus, FWHT) building blocks.

> The FLAC-specific integer kernels (fixed predictors, quantized-LPC residual/restore, mid/side decorrelation, and the Rice cost search) that previously lived here now live in the codec that owns them ([go-flac](https://github.com/tphakala/go-flac)); this package keeps only the generic integer ops above.

### `i16` - int16 Operations

The 16-bit integer counterpart to `i32`, serving two kinds of hot loop. First, raw-PCM movement, where the source samples are 16-bit and the cheapest place to vectorize is the channel (de)interleaving that happens before samples are widened to int32. Second, fixed-point DSP, where int16 inputs are multiplied and accumulated into int32.

**Scope:** element-wise int16 add/sub still belongs in `i32`, because inter-channel decorrelation can exceed the source bit depth by one bit. What lives here is the *widening* direction (operations that read int16 and accumulate into int32, where the narrow input is the point) plus the element-wise operations that are well-defined at 16-bit width: the wrapping absolute value (`Abs`) and the rounding Q15 fixed-point multiply (`MulQ15`). The reductions are `MaxAbs` (abs-max headroom, widening to `int`), `MinMax` (the signed range, which fits int16), and the widening `Sum` (an int16 total accumulated into int32).

| Category       | Function                   | Description                                | SIMD Width                         |
| -------------- | -------------------------- | ------------------------------------------ | ---------------------------------- |
| **Interleave** | `Interleave2(dst, a, b)`   | Pack two channels into interleaved stereo  | 16x (AVX2) / 8x (SSE2) / 8x (NEON) |
|                | `Deinterleave2(a, b, src)` | Split interleaved stereo into two channels | 16x (AVX2) / 8x (SSE2) / 8x (NEON) |
| **Reduction**  | `DotProduct(a, b)`         | Widening dot product, wrapping int32       | 16x (AVX2) / 8x (SSE2) / 16x (NEON) |
|                | `DotProductUnsafe(a, b)`   | As above, without the empty-slice guard    | 16x (AVX2) / 8x (SSE2) / 16x (NEON) |
|                | `DotProductShifted(a, b, shift)` | Sum of `(a[i]*b[i]) >> shift`, each term shifted, wrapping int32 | 16x (AVX2) / 16x (NEON) |
|                | `MaxAbs(a) int`            | Abs-max headroom probe, range `[0, 32768]` | 16x (AVX2) / 8x (NEON) |
|                | `Sum(a) int32`             | Widening int16 total, wrapping int32       | 16x (AVX2) / 8x (NEON) |
|                | `MinMax(a) (min, max)`     | Signed per-slice minimum and maximum, one pass | 16x (AVX2) / 8x (NEON) |
| **Correlation**| `XCorr(dst, x, y)`         | Dot product of x against y at every lag    | 4 lags/pass, 16x (AVX2) / 8x (SSE2/NEON) |
| **Element-wise**| `Abs(dst, a)`             | Wrapping absolute value (`abs(-32768) = -32768`) | 16x (AVX2) / 8x (NEON) |
|                | `MulQ15(dst, a, b)`        | Rounding Q15 multiply (libopus `MULT16_16_P15`) | 16x (AVX2) / 8x (NEON) |

```go
import "github.com/tphakala/simd/i16"

left := make([]int16, n)
right := make([]int16, n)
stereo := make([]int16, n*2)

i16.Interleave2(stereo, left, right)   // [l0, r0, l1, r1, ...]
i16.Deinterleave2(left, right, stereo) // inverse: split back to channels

sum := i16.DotProduct(left, right)     // sum(left[i]*right[i]) widened into int32

peak := i16.MaxAbs(left)               // headroom probe: |-32768| reports 32768
total := i16.Sum(left)                 // wrapping int32 total of the samples
mn, mx := i16.MinMax(left)             // signed minimum and maximum in one pass
gain := make([]int16, n)               // Q15 gains, e.g. 16384 = 0.5
i16.MulQ15(left, left, gain)           // rounding Q15 multiply, in place
i16.Abs(left, left)                    // wrapping |x|, in place

// Correlate a short pattern against a longer signal at every lag.
pattern := make([]int16, 32)
signal := make([]int16, 512)
lags := make([]int32, len(signal)-len(pattern)+1)

i16.XCorr(lags, pattern, signal)       // lags[k] = DotProduct(pattern, signal[k:])
```

The interleave kernels are pure 16-bit-lane movement (AVX2/SSE2 word unpacks plus a lane permute, NEON `ZIP`/`UZP` on `.8H`), so the bit pattern of each lane is irrelevant and every value round-trips exactly: negative values and the int16 extremes are preserved.

`DotProduct` is the opposite case: the bit pattern is the whole point. It widens each product to int32 and accumulates with **two's-complement wraparound, never saturation**, and that is a guarantee callers may rely on. Wrapping addition is associative and commutative modulo 2^32, so any lane grouping and any horizontal reduction order is bit-identical to the scalar loop, including on operands engineered to overflow; a saturating accumulator is not associative and could not be vectorized without changing results. Fixed-point codecs (Opus/CELT, FLAC LPC) use integer arithmetic precisely because it is exactly reproducible, so this property is the feature. The kernels are `PMADDWD` (SSE2, hence always present on the `GOAMD64=v1` baseline) with an AVX2 tier at twice the width, and `SMLAL`/`SMLAL2` on NEON. All kernels are zero-allocation.

`XCorr` is the same arithmetic evaluated at every lag, and `dst[k]` is defined to equal `DotProduct(x, y[k:k+len(x)])` exactly. The win over calling `DotProduct` in a loop is that it loads `x` once and multiply-accumulates it against four overlapping `y` windows at a time (the libopus `xcorr_kernel` shape), rather than re-reading `x` for every lag. Only lags whose full window fits in `y` are computed, and `dst` beyond that is left untouched rather than zeroed. On CPUs with AVX-VNNI (Intel Alder Lake and later, AMD Zen 5 and later) a fourth dispatch tier fuses each `VPMADDWD`+`VPADDD` in the 16-wide loop into one `VPDPWSSD`, which is bit-identical because it accumulates with the same wrapping dword add; it is selected above the plain AVX2 tier and can be masked back to AVX2 with `SIMD_DISABLE=avxvnni`.

`Abs`, `MaxAbs` and `MulQ15` are the fixed-point envelope/gain trio. `Abs` wraps rather than saturates (`abs(-32768) = -32768`, the opposite of `i8.Abs`), `MaxAbs` returns an `int` because `|-32768| = 32768` does not fit int16 (libopus `celt_maxabs16`), and `MulQ15` is the *rounding* Q15 multiply (`MULT16_16_P15`): `dst[i] = int16((a[i]*b[i] + 1<<14) >> 15)` with the single out-of-range product `(-32768)^2` wrapping to `-32768`. All three are bit-exact against their pure-Go references for every input. On amd64 these three are AVX2-or-Go (no SSE2 tier, matching `i8` and the `i32` arithmetic); on ARM64 they run NEON (`MulQ15` via `SMULL` and the fused rounding-narrow `RSHRN`, since the single-instruction `SQRDMULH` saturates the `(-32768)^2` case and would break the wrap guarantee, whereas `RSHRN` narrows by truncation and preserves it).

`Sum` and `MinMax` are the two general reductions. `Sum` widens each int16 to int32 and accumulates with the same two's-complement wraparound as `DotProduct` (associative, so the lane split is bit-identical to the scalar loop even on overflowing inputs), wrapping once the running total passes 2^31, about 65536 full-scale samples. `MinMax` returns the signed minimum and maximum in one pass (`VPMINSW`/`VPMAXSW` on AVX2, `SMIN`/`SMAX` with single-instruction `SMINV`/`SMAXV` folds on NEON), the signed range probe distinct from the abs-max `MaxAbs`. Like `MaxAbs` both are AVX2-or-Go / NEON-or-Go with no SSE2 tier, bit-exact against their pure-Go references, and allocation-free.

### `i8` - int8 Operations

SIMD-accelerated int8 operations for quantized numeric pipelines. The narrow `-128..127` range makes element-wise arithmetic overflow almost immediately, so this package does not mirror the wrapping arithmetic of `i16`/`i32`. It ships the operations that are genuinely high-impact and well-defined at 8-bit width: saturating arithmetic, element-wise min/max/clamp and saturating abs/neg/abs-diff, int32-accumulated reductions and the batched matrix-vector dot product (`DotProductBatch`), signed min/max, the per-tensor abs-max for dynamic quantization, sign-extending widening, and the `float32 <-> int8` affine quantization boundary (`Quantize`/`Dequantize`/`Requantize`).

| Category       | Function                   | Description                                                    | SIMD Width             |
| -------------- | -------------------------- | -------------------------------------------------------------- | ---------------------- |
| **Arithmetic** | `AddSaturate(dst, a, b)`   | Element-wise add, clamped to `[-128, 127]`                     | 32x (AVX2) / 16x (NEON)|
|                | `SubSaturate(dst, a, b)`   | Element-wise subtract, clamped to `[-128, 127]`                | 32x (AVX2) / 16x (NEON)|
|                | `AddScalarSaturate(dst, a, s)`| Add a scalar, clamped to `[-128, 127]`                      | 32x (AVX2) / 16x (NEON)|
|                | `SubScalarSaturate(dst, a, s)`| Subtract a scalar, clamped to `[-128, 127]`                 | 32x (AVX2) / 16x (NEON)|
| **Element-wise** | `Min(dst, a, b)`         | Element-wise signed minimum of two slices                      | 32x (AVX2) / 16x (NEON)|
|                | `Max(dst, a, b)`           | Element-wise signed maximum of two slices                      | 32x (AVX2) / 16x (NEON)|
|                | `Clamp(dst, src, lo, hi)`  | Clamp each element to `[lo, hi]` (activation clipping)         | 32x (AVX2) / 16x (NEON)|
|                | `Abs(dst, a)`              | Saturating absolute value (`abs(-128) = 127`)                  | 32x (AVX2) / 16x (NEON)|
|                | `Neg(dst, a)`              | Saturating negation (`neg(-128) = 127`)                        | 32x (AVX2) / 16x (NEON)|
|                | `AbsDiff(dst, a, b)`       | Saturating `\|a - b\|`, clamped to `[0, 127]`                  | 32x (AVX2) / 16x (NEON)|
| **Widening**   | `ToInt16(dst, src)`        | Sign-extend `int8` to `int16`                                  | 16x (AVX2) / 16x (NEON)|
|                | `ToInt32(dst, src)`        | Sign-extend `int8` to `int32`                                  | 8x (AVX2) / 8x (NEON)  |
| **Reduction**  | `Sum(a) int32`             | int32-accumulated sum                                          | 16x (AVX2) / 16x (NEON)|
|                | `DotProduct(a, b) int32`   | int32-accumulated dot product (quantized matmul inner loop)    | 16x (AVX2) / 16x (NEON, SDOT)|
|                | `DotProductBatch(results, rows, vec)`| One int32 dot product per row against a shared vec (quantized matrix-vector); a fused 4-row kernel keeps vec resident, ~1.6-2.6x over a per-row `DotProduct` loop | 16x (AVX2) / 16x (NEON, SDOT)|
|                | `MinMax(a) (min, max)`     | Signed int8 per-slice minimum and maximum in one pass          | 32x (AVX2) / 16x (NEON)|
|                | `MaxAbs(a) int`            | Per-tensor abs-max (dynamic-quantization scale), range `[0,128]`| 32x (AVX2) / 16x (NEON)|
|                | `SumAbs(a) int32`          | Sum of absolute values (L1 norm)                               | 32x (AVX2) / 16x (NEON)|
|                | `SAD(a, b) int32`          | Sum of absolute differences (block matching / feature distance)| 32x (AVX2) / 16x (NEON)|
| **Quantization**| `Quantize(dst, src, scale, zp)` | `float32 -> int8`: `clamp(rne(src/scale) + zp, -128, 127)` | 16x (AVX2) / 16x (NEON)|
|                | `Dequantize(dst, src, scale, zp)`| `int8 -> float32`: `float32(src - zp) * scale`             | 8x (AVX2) / 8x (NEON)  |
|                | `Requantize(dst, acc, mul, shift, zp)`| `int32 -> int8`: gemmlowp fixed-point rescale (Q31 multiplier + shift)| 8x (AVX2) / 8x (NEON)  |

```go
import "github.com/tphakala/simd/i8"

a := []int8{ /* ... */ }
b := []int8{ /* ... */ }

dst := make([]int8, len(a))
i8.AddSaturate(dst, a, b)      // saturating dst = clamp(a + b, -128, 127)
i8.SubSaturate(dst, a, b)      // saturating dst = clamp(a - b, -128, 127)
i8.AddScalarSaturate(dst, a, 8) // saturating dst = clamp(a + 8, -128, 127)
i8.SubScalarSaturate(dst, a, 8) // saturating dst = clamp(a - 8, -128, 127)

i8.Min(dst, a, b)         // element-wise signed min
i8.Max(dst, a, b)         // element-wise signed max
i8.Clamp(dst, a, -64, 64) // clamp each element to [-64, 64]
i8.Abs(dst, a)            // saturating |a|, abs(-128) = 127
i8.Neg(dst, a)            // saturating -a, neg(-128) = 127
i8.AbsDiff(dst, a, b)     // saturating |a - b|, clamped to [0, 127]

dot := i8.DotProduct(a, b) // int32-accumulated sum(a[i]*b[i])
sum := i8.Sum(a)           // int32-accumulated sum

// Batched matrix-vector: one int32 dot product per weight row against a shared
// activation vector, with the vector kept resident across the rows.
rows := [][]int8{ /* int8 weight rows, each len(a) long */ }
results := make([]int32, len(rows))
i8.DotProductBatch(results, rows, a) // results[i] = DotProduct(rows[i], a)
mn, mx := i8.MinMax(a)     // smallest and largest value in one signed pass
scale := i8.MaxAbs(a)      // per-tensor abs-max for dynamic quantization
l1 := i8.SumAbs(a)         // sum of absolute values (L1 norm)
dist := i8.SAD(a, b)       // sum of absolute differences |a[i]-b[i]|

w16 := make([]int16, len(a))
i8.ToInt16(w16, a) // sign-extend to int16 (exact)

// Per-tensor affine quantization (ONNX / PyTorch / TFLite convention).
f := []float32{ /* ... */ }
acc := []int32{ /* matmul/conv accumulators */ }
q := make([]int8, len(f))
i8.Quantize(q, f, 0.05, -3)      // float32 -> int8: round(f/scale) + zeroPoint
back := make([]float32, len(q))
i8.Dequantize(back, q, 0.05, -3) // int8 -> float32: (q - zeroPoint) * scale
out := make([]int8, len(acc))
i8.Requantize(out, acc, 0x40000000, -2, 0) // int32 accumulator -> int8
```

`AddSaturate`/`SubSaturate` (and the scalar-broadcast `AddScalarSaturate`/`SubScalarSaturate`) use single saturating instructions (`VPADDSB`/`VPSUBSB` on AVX2, `SQADD`/`SQSUB` on NEON) and clamp instead of wrapping, which is what 8-bit arithmetic almost always wants. The element-wise group is single-instruction too: `Min`/`Max` map to `VPMINSB`/`VPMAXSB` (`SMIN`/`SMAX` on NEON), `Clamp` broadcasts the bounds and applies max-then-min, and `Abs`/`Neg` saturate so `-128` maps to `127` (`SQABS`/`SQNEG` on NEON; `max(a, saturating(0-a))` and `saturating(0-a)` on AVX2). `AbsDiff` saturates `|a - b|` to `[0, 127]` (`SABD` then an unsigned min with 127 on NEON; `max(saturating(a-b), saturating(b-a))` on AVX2), and `MaxAbs` returns the per-tensor abs-max as `int` (range `[0, 128]`, since `|-128| = 128` does not fit `int8`) via `PABSB`+unsigned `PMAXUB` on AVX2 and `ABS`+`UMAXV` on NEON, which is the scale a dynamic quantizer needs. `SumAbs` (L1 norm) and `SAD` (sum of absolute differences, the block-matching reduction) accumulate in int32 via `PSADBW` on AVX2 (`SAD` offsets both operands by 128 so the unsigned `PSADBW` yields the true signed `|a-b|`) and `ABS`/`SABD` + `UADDLP`/`UADALP` on NEON. `Sum` and `DotProduct` accumulate in int32 with two's-complement wraparound; since int32 wrapping addition is associative, the lane-parallel SIMD reductions are bit-identical to the scalar reference regardless of summation order, and the int8 products never overflow their lane (`|int8 * int8| <= 16384`). `DotProduct` is the inner loop of quantized matmul/convolution: on AVX2 it widens with `VPMOVSXBW` and reduces with `VPMADDWD`; on ARM64 with `FEAT_DotProd` it uses `SDOT` (16 multiply-accumulates per instruction), falling back to a `SMULL`/`SADALP` base-NEON path on cores without it. All operations are zero-allocation and bit-exact against the pure-Go reference.

`Quantize`/`Dequantize`/`Requantize` are the signed per-tensor affine boundary of a quantized pipeline (the ONNX / PyTorch / TFLite convention `q = round(r/scale) + zeroPoint`, `r = (q - zeroPoint) * scale`). `Quantize` uses a genuine IEEE-754 float32 divide (not a reciprocal multiply) and round-half-to-even, so the documented formula is literally true and the result is bit-identical across Go, AVX2 (`VDIVPS` + `VCVTPS2DQ`) and NEON (`FDIV` + `FCVTNS`); NaN maps to the zero point, `+Inf` saturates to `127` and `-Inf` to `-128`. `Dequantize` is an exact int subtract plus a single multiply (the only rounding), also bit-identical across all three. `Requantize` rescales an int32 accumulator with the gemmlowp / TFLite double-rounding epilogue: a left shift, `SaturatingRoundingDoublingHighMul` against a Q31 multiplier (`SQRDMULH` on NEON; the `i32` `VPMULDQ` high-mul recipe with a rounding nudge on AVX2), then `RoundingDivideByPOT` with ties away from zero, and a final clamp to int8. Out-of-contract inputs (`multiplier == math.MinInt32`, or a shift outside `[-31, 30]`) fall back to the full-width Go path. All three are validated bit-exact against their pure-Go references by parity sweeps, known-answer tables and differential fuzzing on both architectures.

> **Planned follow-ups:** per-channel `Quantize`/`Dequantize` (per-axis scale + zero-point) and a fused `DotProduct`-plus-`Requantize` matmul epilogue, an AVX-512 VNNI (`VPDPBUSD`) `DotProduct` fast path, and 8-bit channel `Interleave2`/`Deinterleave2`.

## Performance

### AMD64 (Intel Core i7-1260P, AVX+FMA)

#### float64 Operations - SIMD vs Pure Go (1024 elements)

| Category        | Operation         | SIMD (ns) | Go (ns) | Speedup  |
| --------------- | ----------------- | --------- | ------- | -------- |
| **Arithmetic**  | Add               | 88        | 210     | **2.4x**  |
|                 | Sub               | 87        | 211     | **2.4x**  |
|                 | Mul               | 87        | 210     | **2.4x**  |
|                 | Div               | 459       | 899     | **2.0x**  |
|                 | Scale             | 86        | 237     | **2.8x**  |
|                 | AddScalar         | 76        | 235     | **3.1x**  |
|                 | FMA               | 120       | 470     | **3.9x**  |
| **Unary**       | Abs               | 71        | 246     | **3.5x**  |
|                 | Neg               | 74        | 235     | **3.2x**  |
|                 | Sqrt              | 690       | 1388    | **2.0x**  |
|                 | Reciprocal        | 513       | 938     | **1.8x**  |
| **Reduction**   | DotProduct        | 54        | 887     | **16.5x** |
|                 | Sum               | 35        | 427     | **12.1x** |
|                 | Min               | 148       | 350     | **2.4x**  |
|                 | Max               | 151       | 370     | **2.5x**  |
| **Statistical** | Mean              | 33        | 419     | **12.7x** |
|                 | Variance\*        | 419       | 3483    | **8.3x**  |
|                 | StdDev\*          | 421       | 3481    | **8.3x**  |
| **Vector**      | EuclideanDistance | 76        | 1173    | **15.4x** |
|                 | Normalize         | 536       | 692     | **1.3x**  |
|                 | CumulativeSum     | 472       | 457     | 1.0x      |
| **Range**       | Clamp             | 83        | 880     | **10.6x** |

\*Variance/StdDev benchmarked at 4096 elements (SIMD benefits at larger sizes),
and re-measured after the variance divide-epilogue fix (#214)

#### float32 Operations - SIMD vs Pure Go (1024 elements)

| Category       | Operation  | SIMD (ns) | Go (ns) | Speedup   |
| -------------- | ---------- | --------- | ------- | --------- |
| **Arithmetic** | Add        | 61        | 287     | **4.7x**  |
|                | Sub        | 48        | 205     | **4.3x**  |
|                | Mul        | 49        | 206     | **4.2x**  |
|                | Div        | 137       | 664     | **4.8x**  |
|                | Scale      | 43        | 229     | **5.3x**  |
|                | AddScalar  | 36        | 228     | **6.3x**  |
|                | FMA        | 60        | 290     | **4.9x**  |
| **Unary**      | Abs        | 40        | 250     | **6.2x**  |
|                | Neg        | 82        | 471     | **5.8x**  |
| **Reduction**  | DotProduct | 32        | 426     | **13.3x** |
|                | Sum        | 18        | 416     | **22.6x** |
|                | Min        | 66        | 347     | **5.2x**  |
|                | Max        | 120       | 382     | **3.2x**  |
| **Statistical**| Variance\*  | 54        | 842     | **15.6x** |
|                | StdDev\*    | 54        | 842     | **15.6x** |
| **Vector**     | EuclideanDistance\* | 35 | 434     | **12.4x** |
| **Range**      | Clamp      | 45        | 753     | **16.6x** |

\*Variance/StdDev/EuclideanDistance use their own fixed 1000-element benchmark
(the other rows are at 1024 elements). The Variance and StdDev rows were
re-measured after the variance divide-epilogue fix (#214); the other rows come
from one earlier run on this host. `BenchmarkVariance_1000` and
`BenchmarkStdDev_1000` have no Go sub-benchmark, so those two Go figures come
from running the same benchmarks under `SIMD_DISABLE=all`.

#### Activation Functions - SIMD vs Pure Go

**float32 (1024 elements):**

| Function   | SIMD (ns) | Go (ns)  | Speedup    | SIMD Throughput |
| ---------- | --------- | -------- | ---------- | --------------- |
| Sigmoid    | 348       | 5826     | **17x**    | 23.5 GB/s       |
| ReLU       | 36        | 480      | **13x**    | 226 GB/s        |
| Tanh       | 385       | 28219    | **73x**    | 21.3 GB/s       |
| Exp        | 264       | 5123     | **19x**    | 31.0 GB/s       |

**float64 (1024 elements):**

| Function   | SIMD (ns) | Go (ns)  | Speedup    | SIMD Throughput |
| ---------- | --------- | -------- | ---------- | --------------- |
| Sigmoid    | 745       | 5367     | **7.2x**   | 22.0 GB/s       |
| ReLU       | 79        | 537      | **6.8x**   | 240 GB/s        |
| Tanh       | 894       | 6600     | **7.4x**   | 18.3 GB/s       |
| Exp        | 622       | 4848     | **7.8x**   | 26.4 GB/s       |

**Key Characteristics:**

- **Tanh**: 73x speedup for f32 - fast approximation with saturation vs the slow math.Tanh
- **ReLU**: Highest throughput (226-240 GB/s) - simple max(0, x) operation
- **Sigmoid**: 17x speedup for f32 - fast approximation with exponential
- **Exp**: 19x speedup for f32 (12x on ARM64 NEON) via range reduction plus a degree-5 polynomial; max relative error ~7e-6 (f32), ~3e-6 (f64)

#### Batch & Signal Processing (varied sizes)

| Operation                | Config                | SIMD    | Go      | Speedup  |
| ------------------------ | --------------------- | ------- | ------- | -------- |
| DotProductBatch (f64)    | 256 vec × 100 rows    | 1.3 µs  | 22.0 µs | **16.4x**|
| DotProductBatch (f32)    | 256 vec × 100 rows    | 0.73 µs | 9.6 µs  | **13.2x**|
| ConvolveValid (f64)      | 4096 sig × 64 ker     | 25.3 µs | 198 µs  | **7.8x** |
| ConvolveValid (f32)      | 4096 sig × 64 ker     | 17.6 µs | 79 µs   | **4.5x** |
| ConvolveValidMulti (f64) | 1000 sig × 64 ker × 2 | 10.5 µs | -       | -        |
| CubicInterpDot (f64)     | 241 taps              | 35 ns   | 300 ns  | **8.6x** |
| CubicInterpDot (f32)     | 241 taps              | 20 ns   | 201 ns  | **10.2x**|
| Int32ToFloat32Scale      | 1024 elements         | 45 ns   | 366 ns  | **8.2x** |
| Int32ToFloat32Scale      | 4096 elements         | 148 ns  | 1448 ns | **9.8x** |
| Int16ToFloat32Scale      | 1024 elements         | 51 ns   | 473 ns  | **9.2x** |
| Int16ToFloat32Scale      | 4096 elements         | 173 ns  | 1897 ns | **11.0x**|
| Float32ToInt16Scale      | 1024 elements         | 88 ns   | 1262 ns | **14.4x**|
| Float32ToInt16Scale      | 4096 elements         | 347 ns  | 5434 ns | **15.7x**|
| Interleave2 (f64)        | 1000 pairs            | 218 ns  | -       | -        |
| Deinterleave2 (f64)      | 1000 pairs            | 228 ns  | -       | -        |
| Interleave2 (f32)        | 1000 pairs            | 108 ns  | -       | -        |
| Deinterleave2 (f32)      | 1000 pairs            | 218 ns  | -       | -        |

#### ConvolveDecimate (fused strided convolution)

`ConvolveDecimate` fuses an FIR downsample loop into one call. The relevant
baseline is what a consumer writes today: a Go loop calling `DotProductUnsafe`
at each strided window (the inner dot is already SIMD). Both compute identical
results, the bits of a NaN aside; the fused kernel removes the per-output call,
dispatch and slice-header overhead and keeps the kernel pointer resident, so the
win is largest for short kernels. Signal length 4096, allocation-free. Measured
(AVX2 on x86-64, NEON on a Raspberry Pi 5):

| Config              | f32 x86 | f64 x86 | f32 NEON | f64 NEON |
| ------------------- | ------- | ------- | -------- | -------- |
| 20 taps, 2x decimate  | **2.0x** | **2.2x** | **1.7x** | **2.0x** |
| 32 taps, 2x decimate  | **2.3x** | **2.2x** | **1.9x** | **1.7x** |
| 64 taps, 2x decimate  | **2.0x** | **1.9x** | **1.7x** | **1.3x** |
| 241 taps, 2x decimate | **1.6x** | **1.2x** | **1.2x** | **1.1x** |
| 241 taps, 4x decimate | **1.3x** | **1.2x** | **1.2x** | **1.1x** |

#### ConvolveValidMaxAbs (fused valid convolution + abs-max peak)

`ConvolveValidMaxAbs` returns `max(|valid-convolution output|)` (the infinity
norm of the FIR output) without materializing the output slice. It is a single
fused kernel that folds the abs-max into the convolution, so it removes the
per-output dispatch and slice-header overhead, the store to a scratch buffer, and
the separate scalar abs-max scan a consumer writes today. The inner dot replicates
`dotProduct` exactly, so the peak is bit-identical to `ConvolveValid` into a
temporary slice followed by a `MaxAbs` over it, as long as no output is NaN. On
AMD64 the kernel is modeled on `ConvolveDecimate` with a stride of one. Versus
that materialized baseline (and the Go-level fusion that just loops over
`dotProduct`), it runs roughly
1.4x-2.2x faster for 16-64 tap kernels, the largest win at short kernels where
the per-output overhead dominates the MAC work (AVX2; FMA-less CPUs use the SSE
kernel). On ARM64 the NEON kernel computes 8 outputs at a time, like
`ConvolveValid`. On a Raspberry Pi 3, 4 and 5, with 4 to 512 taps, it is 1.02 to
2.1 times as fast as the materialized baseline for 8 outputs, and 0.96 to 1.3
times for 512. `ConvolveValidMaxAbsMulti` takes the N phase kernels of
a polyphase oversampling FIR and returns the single peak of the reconstructed
signal in one call, which is the canonical true-peak (ITU-R BS.1770 / EBU R 128)
primitive. The standalone `MaxAbs` reduction (`VANDPD`+`VMAXPD` on AVX2,
`ANDPS`+`MAXPS` on SSE, `FABS`+`FMAX` on NEON) covers peak metering, clipping
detection, and normalization headroom on its own.

#### Autocorrelate (lag-vectorized LPC autocorrelation, f64)

`Autocorrelate` is the LPC autocorrelation step in a FLAC-style encoder. Vectorizing
across lags keeps the result byte-identical to the scalar loop while beating it. Block
size 4096, allocation-free, speedup over the pure-Go reference (AVX on an i5-7260U, NEON
on a Raspberry Pi 5):

| Config (n=4096)       | amd64 (AVX)  | arm64 (NEON) |
| --------------------- | ------------ | ------------ |
| maxLag 6              | **6.8x**     | **3.2x**     |
| maxLag 8              | **8.7x**     | **3.6x**     |
| maxLag 12             | **12.6x**    | **3.7x**     |
| maxLag 32             | **10.8x**    | **3.6x**     |

#### Performance Summary

| Package  | Average Speedup | Best         | Operations   |
| -------- | --------------- | ------------ | ------------ |
| **f32**  | **6.6x**        | 22.6x (Sum)        | 97 functions |
| **f64**  | **4.1x**        | 16.5x (DotProduct) | 72 functions |
| **c128** | **2.8x**        | 3.4x (Abs)         | 12 functions |
| **c64**  | **6.0x**        | 22.0x (Scale)      | 12 functions |

### ARM64 (Raspberry Pi 5, NEON)

#### float64 Operations

| Operation  | Size | Time   | Throughput |
| ---------- | ---- | ------ | ---------- |
| DotProduct | 128  | 47 ns  | 44 GB/s    |
| DotProduct | 1024 | 327 ns | 50 GB/s    |
| Add        | 1024 | 495 ns | 50 GB/s    |
| Mul        | 1024 | 495 ns | 50 GB/s    |
| FMA        | 1024 | 604 ns | 54 GB/s    |
| Sum        | 1024 | 435 ns | 19 GB/s    |
| Mean       | 1024 | 431 ns | 19 GB/s    |

#### float32 Operations

| Operation  | Size  | Time    | Throughput |
| ---------- | ----- | ------- | ---------- |
| DotProduct | 128   | 27 ns   | 38 GB/s    |
| DotProduct | 1024  | 167 ns  | 49 GB/s    |
| DotProduct | 16384 | 2.86 µs | 46 GB/s    |
| Add        | 1024  | 248 ns  | 50 GB/s    |
| Mul        | 1024  | 248 ns  | 50 GB/s    |
| FMA        | 1024  | 303 ns  | 54 GB/s    |

#### Comparison vs Pure Go

| Operation           | Size          | SIMD    | Pure Go | Speedup   |
| ------------------- | ------------- | ------- | ------- | --------- |
| DotProduct (f32)    | 128           | 27 ns   | 112 ns  | **4.1x**  |
| DotProduct (f32)    | 1024          | 167 ns  | 861 ns  | **5.2x**  |
| DotProduct (f64)    | 128           | 47 ns   | 111 ns  | **2.4x**  |
| DotProduct (f64)    | 1024          | 327 ns  | 861 ns  | **2.6x**  |
| Add (f32)           | 1024          | 248 ns  | 863 ns  | **3.5x**  |
| Sum (f32)           | 1024          | 220 ns  | 862 ns  | **3.9x**  |
| ConvolveValid (f32) | 4096, 64 taps | 17.9 µs | 239 µs  | **13.4x** |
| ConvolveValid (f64) | 4096, 64 taps | 30.8 µs | 239 µs  | **7.8x**  |

### int32 (i32) - SIMD vs Pure Go (1000 elements)

| Operation     | AMD64 (AVX/AVX2)             | ARM64 (NEON, Pi 5)            |
| ------------- | ---------------------------- | ----------------------------- |
| Interleave2   | 110 ns vs 440 ns (**4.0x**)  | 321 ns vs 1682 ns (**5.2x**)  |
| Deinterleave2 | 217 ns vs 443 ns (**2.0x**)  | 322 ns vs 1684 ns (**5.2x**)  |
| MinMax        | 40 ns vs 431 ns (**10.7x**)  | 211 ns vs 1102 ns (**5.2x**)  |

### int16 (i16) - SIMD vs Pure Go (1000 elements)

| Operation     | AMD64 (AVX2/SSE2)           | ARM64 (NEON, Pi 5)            |
| ------------- | --------------------------- | ----------------------------- |
| Interleave2   | 53 ns vs 560 ns (**10.6x**) | 165 ns vs 2105 ns (**12.8x**) |
| Deinterleave2 | 54 ns vs 607 ns (**11.3x**) | 165 ns vs 2120 ns (**12.9x**) |

`DotProduct` is benchmarked separately, because the lengths that matter for it are the ones fixed-point codecs call at (a CELT band can be a handful of coefficients; 240 and 480 are 20 ms frames at 12 and 24 kHz), not 1000:

| Elements | AMD64 (AVX2)                | ARM64 (NEON, Pi 5)            |
| -------- | --------------------------- | ----------------------------- |
| 8        | 3.6 ns vs 5.5 ns (**1.5x**) | 11.2 ns vs 10.8 ns (**0.97x**) |
| 64       | 5.2 ns vs 30 ns (**5.8x**)  | 17 ns vs 58 ns (**3.5x**)     |
| 240      | 10 ns vs 86 ns (**8.5x**)   | 35 ns vs 205 ns (**5.8x**)    |
| 480      | 14 ns vs 159 ns (**11.8x**) | 61 ns vs 434 ns (**7.1x**)    |
| 4096     | 92 ns vs 1282 ns (**13.9x**) | 439 ns vs 3436 ns (**7.8x**)  |


`DotProduct` at n=8 is dominated by dispatch and call overhead, so the win is small on AMD64 and slightly negative on the Pi 5; the kernels pull away from 64 elements up.

`XCorr` at a 240-element frame, by lag count. The pure-Go path evaluates four lags per pass over `x` as the kernels do, so the speedup is the vector width's alone:

| Lags | AMD64 (AVX2)                    | ARM64 (NEON, Pi 5)              |
| ---- | ------------------------------- | ------------------------------- |
| 4    | 16 ns vs 212 ns (**13.5x**)     | 121 ns vs 415 ns (**3.4x**)     |
| 64   | 222 ns vs 3376 ns (**15.2x**)   | 1846 ns vs 6590 ns (**3.6x**)   |
| 288  | 962 ns vs 15135 ns (**15.7x**)  | 8246 ns vs 29606 ns (**3.6x**)  |

All i16 kernels are zero-allocation and bit-exact against the pure-Go reference. The interleave kernels move whole 16-bit lanes, so the bit pattern of each sample is irrelevant to correctness; `DotProduct` is bit-exact for the opposite reason, because wrapping accumulation is associative, so lane grouping and reduction order cannot change the result even when the accumulator overflows (its tests plant `MinInt16` operands specifically to force that wrap).

All int32 kernels are zero-allocation and bit-exact against the pure-Go reference (verified across the sign and high bits with negative values and the type extremes). The kernels of `Interleave2` and `Deinterleave2` move whole 32-bit lanes, so the bit pattern of each sample is irrelevant to correctness. `Add` and `Sub` are element-wise integer-ALU ops with two's-complement wraparound, matching the scalar reference across the full int32 range. `MinMax` is exact by construction (signed min/max has no accumulation order or wrapping); its parity tests plant `MinInt32`/`MaxInt32` in both a mid-block lane and the last element, in both orderings, to catch a dropped vector lane or a skipped rest.

### Performance Notes

- **AMD64**: Explicit SIMD ranges from roughly **2-6x** on memory-bound elementwise
  operations up to **10-16x** on reductions and fused kernels (DotProduct, Sum,
  EuclideanDistance, Clamp). The elementwise multiples are more modest than on older
  Go toolchains because Go 1.26 generates tighter code for the scalar reference loops,
  which speeds up the pure-Go baseline the SIMD path is measured against.

- **ARM64**: NEON SIMD provides substantial speedups over pure Go. In the Comparison vs
  Pure Go table `ConvolveValid` gains most, and the other operations are:
  - float32: **3.5x - 5.2x** faster (4 elements per 128-bit vector)
  - float64: **2.4x - 2.6x** faster (2 elements per 128-bit vector)

- **CumulativeSum** is inherently sequential (each element depends on the previous) and uses pure Go on all platforms.

- **Methodology**: amd64 numbers are from the Intel Core i7-1260P (AVX+FMA) and arm64
  numbers from a Raspberry Pi 5 (Cortex-A76, NEON), both pinned to the `performance`
  CPU governor, built with the Go 1.26 toolchain.
  Pure-Go baselines use the same binary via `SIMD_DISABLE=all` or each operation's
  `*Go` reference; each pair reports the best of repeated runs. Displayed nanoseconds
  are rounded to whole ns, so the speedup column (computed from the raw timings) may
  differ from a recomputation using the rounded ns shown. The float32 and float64
  Variance/StdDev rows were re-measured with #214 under a stricter protocol:
  medians of 9 rounds, one process per point with the order alternated each round,
  pinned to one P-core, and speedups computed from the rounded nanoseconds shown,
  so for those four rows the division can be checked by hand. The i16 `XCorr`
  rows were re-measured under each host's default governor, the AMD64 column with
  `SIMD_DISABLE=avxvnni` so that it shows the AVX2 tier. The ARM64 `ConvolveValid`
  rows were measured with Go 1.27 under the default governor.

## Known Limitations

### Small Slice Fallback for Min/Max (AMD64)

On AMD64, the `Min`, `Max`, and `MaxAbs` functions fall back to pure Go for small slices:

- **float64**: slices with fewer than 4 elements
- **float32**: slices with fewer than 8 elements

This is because AVX assembly loads multiple elements at once (4 float64s or 8 float32s), which would cause out-of-bounds memory access on smaller slices.

The Go fallback for small slices is intentional and likely optimal - SIMD setup overhead (register loading, masking, horizontal reduction) would exceed the cost of a simple 2-3 element comparison loop.

## Architecture Support

The library selects the best available kernel at runtime and falls back to pure
Go when no SIMD path applies. The amd64 baseline is not uniform across packages:
each package only ships the kernels its workload needs, so the **minimum amd64
instruction-set tier that activates SIMD differs per package** (verified against
each package's `*_amd64.go` dispatch):

| Package | amd64 minimum SIMD tier | Higher amd64 tiers used | Below the minimum |
| ------- | ----------------------- | ----------------------- | ----------------- |
| `f32`   | SSE2                    | AVX+FMA, AVX2, AVX-512  | pure Go (baseline guarantees SSE2 on amd64) |
| `f64`   | SSE2                    | AVX (no FMA), AVX+FMA, AVX2, AVX-512 | pure Go (baseline guarantees SSE2) |
| `c128`  | SSE2                    | AVX (no FMA), AVX+FMA, AVX-512 | pure Go (baseline guarantees SSE2) |
| `c64`   | SSE4.1 (BLENDPS)        | AVX+FMA, AVX-512        | pure Go |
| `i16`   | SSE2 (interleave, dot, xcorr); AVX2 (DotProductShifted, Abs, MulQ15, MaxAbs, Sum, MinMax) | AVX2; AVX-VNNI (xcorr) | pure Go (baseline guarantees SSE2 for the SSE2-tier ops) |
| `i32`   | AVX (`Interleave2`, `Deinterleave2`), AVX2 (the rest) | -           | pure Go |
| `i8`    | AVX2                    | -                       | pure Go |
| `f16`   | F16C (slice conversions only) | -                 | pure Go (all f16 compute is pure Go on amd64) |
| `crc`   | PCLMULQDQ + SSE4.1 (short inputs) | -             | pure Go (as for long inputs) |
| `md5`   | none                    | -                       | `crypto/md5` |

SSE2 is part of the amd64 baseline, so `f32`/`f64`/`c128` always run SIMD on amd64
(their pure-Go path is effectively a non-amd64 safety net), and so do `i16`'s
interleave/dot/xcorr kernels; `i16`'s element-wise `Abs`/`MulQ15` and its other
reductions (`DotProductShifted`, `MaxAbs`, `Sum`, `MinMax`) are AVX2-or-Go, like `i8`
and the `i32` arithmetic. AVX-512 uses the
`AVX512F && AVX512VL` gate. `cpu.Info()` reports the host-wide tier (AVX-512 /
AVX+FMA / AVX / SSE2 / scalar); a package whose minimum is above that tier (e.g.
`i32` on an SSE-only host) runs pure Go even though `Info()` shows SSE2.

AVX2 sits between AVX+FMA and AVX-512 for `f32` and `f64` and is easy to miss,
because the kernels behind it keep the `...AVX` name and only their dispatch
guard names AVX2. Both packages gate `Sigmoid`, `Tanh`, `Exp`, `Log`, `Pow`,
`InterleaveN` and `DeinterleaveN` on it; `f32` adds `MinIdxOfSumRows` and `MinIdxOfSumRowsAdd` (unit
slides), `Int16ToFloat32Scale`, `Float32ToInt16Scale` and `Float32ToUint8Bucket`
(its kernel is named `...AVX2`) and `ExpE1` and `Log10FlooredAffine` (their kernels are named `...AVX2` and also need FMA), and `f64` adds
`RealFFTUnpack` and `RealFFTPower`. `cpu.Info()` cannot show this: it collapses
AVX2 into `AMD64 AVX+FMA`, so an AVX+FMA host without AVX2 (AMD Piledriver and
Steamroller) reports the same string while taking the Go path for those
operations. `f32.BiquadCascade` is the exception: its 8-section kernel (named
`...AVX2`) needs AVX2, but its 4-section kernel needs only AVX, so an AVX-only
host runs it in 4-section passes rather than in Go. `f32.RealFFT` is another: a CPU
without AVX2 runs its SSE2 kernels, not Go. `f32.BiquadCascadeN`'s pair kernel needs only AVX. `TestAmd64KernelISALevel` and
`TestKernelDispatch` are what keep the names and the guards consistent.

ARM64 runs NEON kernels throughout (`md5` alone uses the general-purpose registers), with an FP16 (FEAT_FP16) fast path in `f16`
and FP16-widened variants elsewhere, plus an SDOT (FEAT_DotProd) fast path for
`i8.DotProduct` (base-NEON `SMULL`/`SADALP` on cores without it). `c128.Mul` and `c128.MulConj`
have a second NEON kernel for cores with FEAT_DotProd, with the same results, NaN bit patterns aside. **SVE/SVE2 is detected but unused:** there are
no SVE kernels yet, so an SVE-capable host (Graviton 3, Neoverse V1) still runs the
NEON path, and `cpu.Info()` annotates this as `ARM64 NEON+FP16 (SVE detected, unused)`.

32-bit ARM has ARMv6 kernels for some operations of `i16`, `i32` and `cint`, on Linux
and Android with `GOARM=6` or later, and runs pure Go for everything else. The
[package documentation](https://pkg.go.dev/github.com/tphakala/simd#hdr-Architecture_Support)
lists them. On a Raspberry Pi Zero W (ARM1176) they are about 2x to 10x faster than
the pure-Go path at 480 elements.

The f16 per-architecture summary:

| Architecture | Instruction Set | f64/f32/c128/c64  | f16                    |
| ------------ | --------------- | ----------------- | ---------------------- |
| AMD64        | AVX-512         | Full SIMD support | F16C conversions       |
| AMD64        | AVX + FMA       | Full SIMD support | F16C conversions       |
| AMD64        | SSE2/SSE4.1     | Full SIMD support | Pure Go fallback       |
| ARM64        | NEON + FP16     | Full SIMD support | Full SIMD support      |
| ARM64        | NEON only       | Full SIMD support | Pure Go fallback       |
| Other        | -               | Pure Go fallback  | Pure Go fallback       |

(AMD64 f16 "F16C conversions" = hardware `ToFloat32Slice`/`FromFloat32Slice`; all
other f16 ops run the pure-Go reference. F16C is VEX-encoded and needs AVX, so
amd64 parts without AVX use pure Go for conversions too.)

**ARM64 FP16 support by device:**

| Device / SoC              | Core(s)       | Architecture | FP16 SIMD |
| ------------------------- | ------------- | ------------ | --------- |
| Apple Silicon (M1-M4)     | Firestorm+    | ARMv8.4-A    | ✅ Yes    |
| Raspberry Pi 5            | Cortex-A76    | ARMv8.2-A    | ✅ Yes    |
| Raspberry Pi 4            | Cortex-A72    | ARMv8.0-A    | ❌ No     |
| Raspberry Pi 3            | Cortex-A53    | ARMv8.0-A    | ❌ No     |
| AWS Graviton 2/3          | Neoverse N1/V1| ARMv8.2-A+   | ✅ Yes    |
| Ampere Altra              | Neoverse N1   | ARMv8.2-A    | ✅ Yes    |

## Design Principles

1. **Pure Go assembly** - Native Go assembler for maximum portability and easy cross-compilation
2. **Runtime dispatch** - CPU features detected once at init time, zero runtime overhead
3. **Zero allocations** - No heap allocations in hot paths
4. **Safe defaults** - Gracefully falls back to pure Go on unsupported CPUs
5. **Boundary safe** - Handles any slice length, not just SIMD-aligned sizes

## Testing

The library includes comprehensive tests with pure Go reference implementations for validation:

```bash
# Run all tests
go test ./...

# Run tests with verbose output
task test

# Run benchmarks
task bench

# Compare SIMD vs pure Go performance
task bench:compare

# Show CPU SIMD capabilities
task cpu
```

See [Taskfile.yml](Taskfile.yml) for all available tasks.

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
