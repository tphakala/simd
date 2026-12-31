// Package simd provides high-performance SIMD-accelerated operations for Go.
//
// This module contains subpackages for CPU feature detection and vectorized
// numeric operations:
//
//   - [github.com/tphakala/simd/cpu] - CPU feature detection
//   - [github.com/tphakala/simd/f64] - float64 SIMD operations (FLAC/LPC and scientific surface)
//   - [github.com/tphakala/simd/f32] - float32 SIMD operations (audio/FFT/ML surface)
//   - [github.com/tphakala/simd/f16] - float16 storage type (ARM64 NEON+FP16 compute; amd64 F16C slice conversions)
//   - [github.com/tphakala/simd/i32] - int32 SIMD operations (integer DSP)
//   - [github.com/tphakala/simd/i16] - int16 SIMD operations (PCM movement, and widening int16 x int16 -> int32 reductions)
//   - [github.com/tphakala/simd/i8] - int8 SIMD operations (saturating arithmetic, int32-accumulated reductions, quantized DSP)
//   - [github.com/tphakala/simd/c64] - complex64 SIMD operations (FFT-pipeline helpers)
//   - [github.com/tphakala/simd/c128] - complex128 SIMD operations (FFT-pipeline helpers)
//   - [github.com/tphakala/simd/cint] - fixed-point complex SIMD operations (int32 data x int16 Q15 twiddle, truncating Q15 complex arithmetic)
//   - [github.com/tphakala/simd/crc] - CRC checksums
//   - [github.com/tphakala/simd/md5] - MD5 as a checksum, not for security (a hash.Hash, faster than crypto/md5 on arm64)
//
// # Architecture Support
//
// The library automatically selects the optimal implementation at runtime. The
// minimum amd64 instruction-set tier that activates SIMD differs per package
// (each package only ships the kernels its workload needs):
//
//   - AMD64: AVX-512 (8x float64, 16x float32) > AVX+FMA (4x float64, 8x float32) >
//     AVX (no FMA, f64/c128) > SSE2 (f32/f64/c128, i16 interleave/dot/xcorr)
//     or SSE4.1 (c64) > pure Go.
//     i32 needs AVX/AVX2, cint and i8 need AVX2, crc needs PCLMULQDQ
//     (for short inputs only), and f16 uses F16C for its slice conversions only
//     (every other f16 op is pure Go on amd64).
//     SSE2 is part of the amd64 baseline, so f32/f64/c128 always get SIMD on
//     amd64, as do i16's interleave/dot/xcorr kernels; i16's element-wise ops
//     (Abs, MulQ15) and its other reductions (DotProductShifted, MaxAbs, Sum,
//     MinMax) are AVX2-or-Go, like i8 and the i32 arithmetic.
//   - ARM64: NEON/ASIMD throughout (2x float64, 4x float32), with an FP16
//     (FEAT_FP16) fast path in the f16 package and an SDOT (FEAT_DotProd) fast
//     path for i8.DotProduct, and SMLAL/SMLAL2 widening multiply-accumulate
//     for i16.DotProduct. c128.Mul and c128.MulConj have a second kernel for
//     cores with FEAT_DotProd, with the same results, NaN bit patterns aside.
//     SVE/SVE2 is detected by cpu.Info() but no SVE kernels exist yet, so SVE
//     hosts run the NEON path.
//   - ARM (32-bit, Linux, GOARM=6 or later): ARMv6 kernels for i16.DotProduct,
//     i16.DotProductUnsafe and i16.XCorr (SMLAD), i16.DotProductShifted (SMLAWB, SMLAWT),
//     i32.ScaleQ31 and i32.GainQ31 (SMMUL), i32.DotProduct (SMLAL), cint.Mul,
//     i32.SumSqShiftedQ31 and i32.FIRSymValidQ15 (SMULL), i16.MaxAbs (SSUB16,
//     SEL), i32.SumAbsShifted, i32.ShiftRight, i32.ShiftRightRound,
//     i32.ShiftLeft and i32.MaxAbs; pure Go for the rest.
//   - Other: Pure Go fallback
//
// f16 is a storage type: SIMD acceleration is ARM64-only for compute (NEON+FP16),
// plus F16C-accelerated ToFloat32Slice/FromFloat32Slice conversions on amd64.
//
// md5 has a kernel on ARM64 only, which uses the general-purpose registers. With
// SIMD_DISABLE=neon a slower Go loop runs instead. On every other target it is crypto/md5.
//
// # Disabling SIMD tiers
//
// Set the SIMD_DISABLE environment variable before the process starts to mask
// detected CPU features (a comma-separated, case-insensitive token list such as
// "avx512", "avx", "neon", or "all"). It is useful for avoiding AVX-512
// downclocking, exercising the lower tiers locally, and benchmarking tiers
// against each other. Unknown tokens are ignored. The variable cannot be toggled
// at runtime, because it is read once, when the cpu package is initialized. See
// the cpu package for the full token table.
//
// # Quick Start
//
//	import (
//	    "github.com/tphakala/simd/cpu"
//	    "github.com/tphakala/simd/f64"
//	)
//
//	func main() {
//	    fmt.Println("SIMD:", cpu.Info())
//
//	    a := []float64{1, 2, 3, 4, 5, 6, 7, 8}
//	    b := []float64{8, 7, 6, 5, 4, 3, 2, 1}
//
//	    // Dot product
//	    dot := f64.DotProduct(a, b)
//
//	    // Element-wise operations
//	    dst := make([]float64, len(a))
//	    f64.Add(dst, a, b)
//	    f64.Mul(dst, a, b)
//	}
//
// # Available Operations
//
// Core arithmetic: Add, Sub, Mul, Div, Scale, AddScalar, SubFromScalar, Affine (dst[i] = alpha*src[i] + beta, two roundings), AddScaled, FMA, MulAdd, AddSub (f32: sum and difference in one pass)
//
// Reductions: Sum, SumOfSquares, WeightedSum, DotProduct, DotProductF32 (f16: widened to float32 before the multiply), DotProductBatch, DotProductIndexed, DotProductStrided, Min, Max, MaxAbs, MinIdx, MaxIdx
//
// Matrix (f64): VecMat (row vector times a strided row-major matrix; each output is summed from +0.0 in row order with separately rounded products, bit-identical on every path, NaN bit patterns aside)
//
// Statistics: Mean, Variance, StdDev, EuclideanDistance, Normalize
//
// Element-wise: Abs, Neg, Sqrt, Reciprocal, Round, Clamp, CopySign (f32), AbsPow34 (f32: |x|^(3/4)), Reverse (f32)
//
// Activation functions: Sigmoid, ReLU, Tanh, Exp, ClampScale
//
// Transcendental (f32/f64): Log, Log2, Log10, Log10Floored, Pow, PowElem (plus LogInPlace, PowInPlace),
// SIMD-accelerated on AVX2+FMA and NEON; ExpE1 (f32 only, plus ExpE1InPlace); Log10FlooredAffine (f32: alpha*log10(max(x, floor)) + beta, a decibel scale in one pass)
//
// Conversion (f16): ToFloat32, FromFloat32, ToFloat32Slice, FromFloat32Slice
//
// Audio DSP: Interleave2, Deinterleave2, InterleaveN, DeinterleaveN (any number of streams), ConvolveValid, ConvolveValidMulti, ConvolveValidMaxAbs, ConvolveValidMaxAbsMulti, ConvolveDecimate, AccumulateAdd, CumulativeSum, CubicInterpDot, Autocorrelate (f64: lags 0 to maxLag, bit-exact on every path), Int32ToFloat32Scale, Int32ToFloat32ScaleAdd (fused dequantize-accumulate dst[i] = a[i] + float32(src[i])*scale, two roundings), PairSumScaleAdd (fused symmetric-tap accumulate dst[i] = acc[i] + c*(a[i]+b[i]), three roundings), Int16ToFloat32Scale, Float32ToInt16Scale, Float32ToInt32ScaleClamp (f32: dst[i] = int32(clamp(src[i]*scale + offset))), Float32ToInt32ScaleClampSigned (the same with the sign of another slice), Float32ToUint8Bucket (f32: scale, offset and clamp to at most 256 uint8 buckets), Int32ToFloat64Mul (f64: dst[i] = float64(src[i])*b[i], as when a window meets integer samples; one rounding, bit-exact on every path), QuantizePow34Bands (f64: signed |x|^(3/4) power-law quantizer, as in MP3 and AAC, to int32 with per-band scales, bit-exact on every path)
//
// IIR filtering (f32): BiquadCascade (Direct Form I biquad cascade with state in and out; bit-exact with the scalar no-FMA recurrence), BiquadCascadeN (planar multichannel form with shared coefficients and per-channel state; each channel is identical to BiquadCascade, NaN bit patterns aside)
//
// Sliding-window argmin (f32): MinIdxOfSum, MinIdxOfSumRows (batched sliding-window argmin of a[i]+k[base+r*slide+i], first-index-wins ties, bit-exact across all paths), MinIdxOfSumRowsAdd (fused Viterbi step: row argmin, then node+min or a sentinel)
//
// Spectral (f64, f32): STFTPlan (NewSTFTPlan, STFT, STFTPower, STFTPowerInto, NumFrames, NumBins, NFFT, RFFT, IRFFT, ISTFT) - fused real-input short-time Fourier transform and its inverse, with optional librosa-style center=true framing (PadMode: NoPad/PadZero/PadReflect); RealFFT (f32 only; NewRealFFT, Forward) - forward real FFT of 128 to 8192 samples with the same bits on every path
//
// Complex FFT (f64 only): FFTPlan (NewFFTPlan, MaxLen, Forward, Inverse): immutable in-place power-of-two complex FFT on split real and imaginary slices, concurrency-safe; one plan serves every smaller power of two
//
// Complex DFT of any length (f64 only): DFTPlan (NewDFTPlan, Capacity, Forward, Inverse): in-place complex DFT of any length on split real and imaginary slices (Bluestein over the FFTPlan core), zero allocation across lengths, one plan per goroutine
//
// Split complex (f32): MulComplex, MulConjComplex, AbsSqComplex (real and imaginary parts in separate slices)
//
// FFT primitives (f64, f32): ButterflyComplex (radix-2 butterfly with twiddle multiply, split-complex), RealFFTUnpack (real-FFT even/odd unpack step), RealFFTPower (the fused power-writing counterpart of RealFFTUnpack that emits the |X_k|^2 power spectrum in one pass), ButterflyComplexStage (one whole radix-2 decimation-in-time stage at any span, which picks its vectorization axis from the span; the f64 stage is bit-identical on every path) and ButterflyComplexStage4 (one whole radix-4 stage, two radix-2 stages in one pass)
//
// Integer DSP (i16): Interleave2, Deinterleave2, DotProduct, DotProductUnsafe, XCorr (widening int16 x int16 -> wrapping int32; ARM64 SMLAL/SMLAL2, amd64 PMADDWD/VPMADDWD; XCorr evaluates 4 correlation lags per pass over x), DotProductShifted (the same products, each shifted right before it is added), Abs, MaxAbs, MulQ15 (wrapping 16-bit absolute value, widened abs-max, rounding Q15 multiply), Sum (wrapping int32), MinMax
//
// Integer DSP (i32): Interleave2, Deinterleave2, Interleave2Int16LE, Interleave2Int24LE, Deinterleave2Int16LE, Deinterleave2Int24LE (two channels to and from little-endian PCM bytes), PackInt16LE, PackInt24LE, UnpackInt16LE, UnpackInt24LE (the same for one channel), Interleave2Int16LESaturate, PackInt16LESaturate (16-bit PCM with a rounding shift, saturating), Add, Sub, Abs, Clamp, Sum, SumAbsShifted, SumSqShiftedQ31, DotProduct (int64), MinMax, MaxAbs, NegWhereNeg, ScaleQ31, ScaleQ15, GainQ31, ShiftRight, ShiftRightRound, ShiftLeft, Butterfly, FIRValidQ15, FIRSymValidQ15, WindowOverlapAddQ31
//
// Integer DSP (i8): AddSaturate, SubSaturate, AddScalarSaturate, SubScalarSaturate, Min, Max, Clamp, Abs, Neg, AbsDiff, MaxAbs, SumAbs, SAD, ToInt16, ToInt32, Sum, MinMax, DotProduct (int32-accumulated; ARM64 SDOT / amd64 VPMADDWD), DotProductBatch, Quantize, Dequantize, Requantize
//
// Complex (c64/c128): Add, Sub, Mul, MulConj, MulReal (complex times real), DotProduct, DotProductConj, Conj, Abs, AbsSq, Scale, FromReal
//
// Fixed-point complex (cint): Add, Sub, Mul, MulConj, MulByScalar (int32 data x int16 Q15 twiddle, truncating C_MUL; the building blocks of an integer FFT)
//
// CRC (crc): Checksum16 (CRC-16, poly 0x8005, MSB-first, no reflection; used by FLAC among others; long inputs fold word by word in pure Go, short ones with PCLMULQDQ/PMULL), Update16 (the same, continued from a running CRC)
//
// MD5 (md5): New (a hash.Hash with the results of crypto/md5, as a checksum and not for security)
//
// # Design Principles
//
//   - No CGO: Pure Go assembly for easy cross-compilation
//   - Zero allocations: All operations work on pre-allocated slices
//   - Thread-safe: All functions are safe for concurrent use; plan types state their own rules (STFTPlan, RealFFT and DFTPlan are not safe for concurrent use, FFTPlan is), and a hash of md5.New is not
//   - Safe defaults: Graceful fallback to pure Go on unsupported CPUs
package simd
