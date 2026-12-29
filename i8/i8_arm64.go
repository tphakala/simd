//go:build arm64

package i8

import "github.com/tphakala/simd/cpu"

// NEON processes 16 int8 (one .16B register) per iteration; ToInt32 widens 8.
const (
	minNEON16 = 16
	minNEON8  = 8
)

// hasDotProd selects the SDOT DotProduct kernel. FEAT_DotProd is a NEON
// extension, so it implies NEON, but require both explicitly to be safe.
var hasDotProd = cpu.ARM64.NEON && cpu.ARM64.DOTPROD

var hasNEON = cpu.ARM64.NEON

func addSatI8(dst, a, b []int8) {
	if hasNEON && len(dst) >= minNEON16 {
		addSatNEON(dst, a, b)
		return
	}
	addSatGo(dst, a, b)
}

func subSatI8(dst, a, b []int8) {
	if hasNEON && len(dst) >= minNEON16 {
		subSatNEON(dst, a, b)
		return
	}
	subSatGo(dst, a, b)
}

func toI16(dst []int16, src []int8) {
	if hasNEON && len(src) >= minNEON16 {
		toI16NEON(dst, src)
		return
	}
	toI16Go(dst, src)
}

func toI32(dst []int32, src []int8) {
	if hasNEON && len(src) >= minNEON8 {
		toI32NEON(dst, src)
		return
	}
	toI32Go(dst, src)
}

func sumI8(a []int8) int32 {
	if hasNEON && len(a) >= minNEON16 {
		return sumNEON(a)
	}
	return sumGo(a)
}

func dotI8(a, b []int8) int32 {
	switch {
	case hasDotProd && len(a) >= minNEON16:
		return dotSDOT(a, b)
	case hasNEON && len(a) >= minNEON16:
		return dotNEON(a, b)
	default:
		return dotGo(a, b)
	}
}

func dotProductBatchI8(results []int32, rows [][]int8, vec []int8) {
	vecLen := len(vec)
	if hasDotProd && len(rows) >= 4 && vecLen >= minNEON16 {
		if (len(rows)-batchDotRows)*vecLen > dotProductBatchMaxProducts {
			dotProductBatchLong(results, rows, vec)
			return
		}
		dotProductBatch4SDOT(results, rows, vec, vecLen)
		return
	}
	// Plain NEON (no FEAT_DotProd) and the scalar baseline still vectorize each
	// row through dotI8 and keep vec hot in L1; only the register-blocked group
	// win is FEAT_DotProd-only.
	dotProductBatchRows(results, rows, vec)
}

// dotProductBatch4SDOT scores rows against vec in groups of four so vec stays in
// a register across the group instead of being re-loaded per row. A group whose
// four rows are each at least vecLen long takes the fused 4-row SDOT kernel; a
// ragged group (any row shorter than vec) and the trailing rows past the last
// full group both go through the shared dotProductBatchRows fallback (per-row
// dotI8, scoring 0 for an empty clamped row). The caller guarantees FEAT_DotProd,
// len(rows) >= 4, vecLen >= minNEON16, and len(results) == len(rows).
func dotProductBatch4SDOT(results []int32, rows [][]int8, vec []int8, vecLen int) {
	i := 0
	for i+3 < len(rows) {
		r0, r1, r2, r3 := rows[i], rows[i+1], rows[i+2], rows[i+3]
		if len(r0) >= vecLen && len(r1) >= vecLen && len(r2) >= vecLen && len(r3) >= vecLen {
			dotProduct4SDOT(results[i:i+4], r0, r1, r2, r3, vec)
		} else {
			dotProductBatchRows(results[i:i+4], rows[i:i+4], vec)
		}
		i += 4
	}
	dotProductBatchRows(results[i:], rows[i:], vec)
}

// minMaxI8 dispatches the signed int8 min/max reduction. The NEON kernel folds
// 16-byte blocks through a 2-block unroll with dual min/max accumulator pairs,
// folds an overlapping final .16B block in place of a scalar tail, then reduces
// with SMINV/SMAXV, so the n >= minNEON16 (16) gate is a correctness floor (the
// overlap block reloads a[n-16]), not just a performance cut; shorter slices use
// the pure-Go reference.
func minMaxI8(a []int8) (minVal, maxVal int8) {
	if hasNEON && len(a) >= minNEON16 {
		return minMaxNEON(a)
	}
	return minMaxGo(a)
}

func minI8(dst, a, b []int8) {
	if hasNEON && len(dst) >= minNEON16 {
		minNEON(dst, a, b)
		return
	}
	minGo(dst, a, b)
}

func maxI8(dst, a, b []int8) {
	if hasNEON && len(dst) >= minNEON16 {
		maxNEON(dst, a, b)
		return
	}
	maxGo(dst, a, b)
}

func clampElemI8(dst, src []int8, lo, hi int8) {
	if hasNEON && len(dst) >= minNEON16 {
		clampNEON(dst, src, lo, hi)
		return
	}
	clampGo(dst, src, lo, hi)
}

func absI8(dst, a []int8) {
	if hasNEON && len(dst) >= minNEON16 {
		absNEON(dst, a)
		return
	}
	absGo(dst, a)
}

func negI8(dst, a []int8) {
	if hasNEON && len(dst) >= minNEON16 {
		negNEON(dst, a)
		return
	}
	negGo(dst, a)
}

// maxAbsI8 dispatches the per-tensor abs-max reduction. The NEON kernel folds
// 16-byte blocks through a 2-block unroll with dual UMAX-of-ABS accumulators,
// folds an overlapping final .16B block in place of a scalar tail, then reduces
// with UMAXV, so the n >= minNEON16 (16) gate is a correctness floor (the overlap
// block reloads a[n-16]), not just a performance cut; shorter slices use the
// pure-Go reference.
func maxAbsI8(a []int8) int {
	if hasNEON && len(a) >= minNEON16 {
		return maxAbsNEON(a)
	}
	return maxAbsGo(a)
}

func absDiffI8(dst, a, b []int8) {
	if hasNEON && len(dst) >= minNEON16 {
		absDiffNEON(dst, a, b)
		return
	}
	absDiffGo(dst, a, b)
}

func addScalarSatI8(dst, a []int8, s int8) {
	if hasNEON && len(dst) >= minNEON16 {
		addScalarSatNEON(dst, a, s)
		return
	}
	addScalarSatGo(dst, a, s)
}

func subScalarSatI8(dst, a []int8, s int8) {
	if hasNEON && len(dst) >= minNEON16 {
		subScalarSatNEON(dst, a, s)
		return
	}
	subScalarSatGo(dst, a, s)
}

func sumAbsI8(a []int8) int32 {
	if hasNEON && len(a) >= minNEON16 {
		return sumAbsNEON(a)
	}
	return sumAbsGo(a)
}

func sadI8(a, b []int8) int32 {
	if hasNEON && len(a) >= minNEON16 {
		return sadNEON(a, b)
	}
	return sadGo(a, b)
}

//go:noescape
func addSatNEON(dst, a, b []int8)

//go:noescape
func subSatNEON(dst, a, b []int8)

//go:noescape
func toI16NEON(dst []int16, src []int8)

//go:noescape
func toI32NEON(dst []int32, src []int8)

//go:noescape
func sumNEON(a []int8) int32

//go:noescape
func dotNEON(a, b []int8) int32

//go:noescape
func dotSDOT(a, b []int8) int32

// dotProduct4SDOT scores four rows (each at least len(vec) long) against vec,
// writing the four int32 dot products to res[0:4]. vec is loaded once per
// 16-byte block and shared across the four rows' SDOT accumulators. res must
// have len >= 4.
//
//go:noescape
func dotProduct4SDOT(res []int32, r0, r1, r2, r3, vec []int8)

//go:noescape
func minMaxNEON(a []int8) (minVal, maxVal int8)

//go:noescape
func minNEON(dst, a, b []int8)

//go:noescape
func maxNEON(dst, a, b []int8)

//go:noescape
func clampNEON(dst, src []int8, lo, hi int8)

//go:noescape
func absNEON(dst, a []int8)

//go:noescape
func negNEON(dst, a []int8)

//go:noescape
func maxAbsNEON(a []int8) int

//go:noescape
func absDiffNEON(dst, a, b []int8)

//go:noescape
func addScalarSatNEON(dst, a []int8, s int8)

//go:noescape
func subScalarSatNEON(dst, a []int8, s int8)

//go:noescape
func sumAbsNEON(a []int8) int32

//go:noescape
func sadNEON(a, b []int8) int32

// Quantization dispatch (Part of #132). NEON processes 16/8/8 lanes per
// iteration; shorter slices use the pure-Go reference. Requantize also routes
// out-of-contract inputs (multiplier == math.MinInt32, or shift outside
// [-31, 30]) to Go, since the kernel assumes the sane domain.
const (
	minNEONQuant   = 16 // quantizeNEON packs 16 int8 per iteration
	minNEONDequant = 8  // dequantizeNEON widens 8 int8 per iteration
	minNEONRequant = 8  // requantizeNEON processes 8 int32 per iteration
)

func quantizeI8(dst []int8, src []float32, scale float32, zeroPoint int8) {
	if hasNEON && len(dst) >= minNEONQuant {
		quantizeNEON(dst, src, scale, zeroPoint)
		return
	}
	quantizeGo(dst, src, scale, zeroPoint)
}

func dequantizeI8(dst []float32, src []int8, scale float32, zeroPoint int8) {
	if hasNEON && len(dst) >= minNEONDequant {
		dequantizeNEON(dst, src, scale, zeroPoint)
		return
	}
	dequantizeGo(dst, src, scale, zeroPoint)
}

func requantizeI8(dst []int8, acc []int32, multiplier int32, shift int, zeroPoint int8) {
	if hasNEON && !requantizeOutOfContract(multiplier, shift) && len(dst) >= minNEONRequant {
		requantizeNEON(dst, acc, multiplier, shift, zeroPoint)
		return
	}
	requantizeGo(dst, acc, multiplier, shift, zeroPoint)
}

//go:noescape
func quantizeNEON(dst []int8, src []float32, scale float32, zeroPoint int8)

//go:noescape
func dequantizeNEON(dst []float32, src []int8, scale float32, zeroPoint int8)

//go:noescape
func requantizeNEON(dst []int8, acc []int32, multiplier int32, shift int, zeroPoint int8)
