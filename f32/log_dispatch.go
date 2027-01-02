//go:build amd64 || arm64

package f32

import "math"

// Reconstruction constants for the shared SIMD log core (logAVX / logNEON32).
// The core computes, per lane, result = e*k1hi + ((z + lnmLo)*k2 + e*k1lo),
// where x = m * 2^e with m in [sqrt(2)/2, sqrt(2)), z = m-1, and
// z + lnmLo = ln(m) (Cephes logf polynomial). The hi/lo pairs keep the
// e*ln(2) (resp. e*log10(2)) term accurate: the hi part has its low mantissa
// bits zeroed (Cephes logf splitting), so the product with the integer-valued
// e is exact, and the remainder rides in the lo term.
const (
	logLn2Hi32  = 0.693359375    // 0x3f318000
	logLn2Lo32  = -2.12194440e-4 // 0xb95e8083
	logL102Hi32 = 0.301025390625 // 0x3e9a2000, log10(2) hi
	logL102Lo32 = 4.6050389811952e-6
	logLog2E32  = 1.4426950408889634 // 1/ln(2), rounds to 0x3fb8aa3b
	logLog10E32 = 0.4342944819032518 // 1/ln(10), rounds to 0x3ede5bd9
)

// posFinite32 reports whether x is positive and finite, the bases that the fused
// exp(p*ln(x)) kernels take. The others have math.Pow edge semantics that the kernels do
// not implement (negative bases with integer exponents, signed zeros, infinities, NaN
// propagation).
func posFinite32(x float32) bool {
	return x > 0 && x <= math.MaxFloat32
}

// finite32 reports whether x is finite, the exponents that the kernels take.
func finite32(x float32) bool {
	return x-x == 0
}

func pow32(dst, src []float32, exp float32) {
	if !logSIMDOK32() || exp == 0 || !finite32(exp) {
		powGo(dst, src, exp)
		return
	}
	// The look at src[0] spares a slice of zeros, such as the power spectrum of silence,
	// the scan. powRuns32 looks at the elements of a slice that is too short for it.
	if len(dst) >= powScanMin && src[0] > 0 && posFiniteSIMD32(src[:len(dst)]) {
		powSIMD32(dst, src, exp)
		return
	}
	powRuns32(dst, src, exp)
}

func powElem32(dst, base, exp []float32) {
	if !logSIMDOK32() {
		powElemGo(dst, base, exp)
		return
	}
	if len(dst) >= powScanMin && base[0] > 0 && posFiniteSIMD32(base[:len(dst)]) && allFiniteSIMD32(exp[:len(dst)]) {
		powElemSIMD32(dst, base, exp)
		return
	}
	powElemRuns32(dst, base, exp)
}

// powRunBlock is the number of elements that the vector scans look at in the search for the
// end of a run.
const powRunBlock = 16

// powRuns32 is Pow for a slice with bases that the kernel does not take, or one too short for
// the scan. math.Pow computes those bases, and the kernel the runs of other ones between them.
func powRuns32(dst, src []float32, exp float32) {
	src = src[:len(dst)]
	var atZero float32 // +0 to the power exp
	if exp < 0 {
		atZero = float32(math.Inf(1))
	}
	for i := 0; i < len(src); {
		for ; i < len(src) && !posFinite32(src[i]); i++ {
			if math.Float32bits(src[i]) == 0 {
				dst[i] = atZero
			} else {
				dst[i] = float32(math.Pow(float64(src[i]), float64(exp)))
			}
		}
		run := i
		for len(src)-i >= powRunBlock && posFiniteSIMD32(src[i:i+powRunBlock]) {
			i += powRunBlock
		}
		for i < len(src) && posFinite32(src[i]) {
			i++
		}
		if run < i {
			powSIMD32(dst[run:i], src[run:i], exp)
		}
	}
}

// powElemRuns32 is powRuns32 for PowElem, where an exponent that is not finite needs
// math.Pow too.
func powElemRuns32(dst, base, exp []float32) {
	base, exp = base[:len(dst)], exp[:len(dst)]
	for i := 0; i < len(base); {
		for ; i < len(base) && !(posFinite32(base[i]) && finite32(exp[i])); i++ {
			if math.Float32bits(base[i]) == 0 && exp[i] > 0 {
				dst[i] = 0
			} else {
				dst[i] = float32(math.Pow(float64(base[i]), float64(exp[i])))
			}
		}
		run := i
		for len(base)-i >= powRunBlock && posFiniteSIMD32(base[i:i+powRunBlock]) && allFiniteSIMD32(exp[i:i+powRunBlock]) {
			i += powRunBlock
		}
		for i < len(base) && posFinite32(base[i]) && finite32(exp[i]) {
			i++
		}
		if run < i {
			powElemSIMD32(dst[run:i], base[run:i], exp[run:i])
		}
	}
}

// log10FlooredAffineFast32 is Log10FlooredAffine where the kernels run.
func log10FlooredAffineFast32(dst, src []float32, floor, alpha, beta float32) {
	const (
		minNormal = 0x1p-126
		maxAlpha  = 0x1p120 // alpha times a logarithm, at most 45 in size, stays inside float32
	)
	switch {
	case floor >= minNormal && floor <= math.MaxFloat32:
		log10FlooredAffineBlocks32(dst, src, floor, alpha, beta)
	case floor < minNormal && math.Abs(float64(alpha)) <= maxAlpha:
		// Subnormal, zero and negative values can get past this floor.
		Log10Floored(dst, src, floor)
		affine32(dst, dst, alpha, beta)
	default:
		log10FlooredAffineGo(dst, src, floor, alpha, beta)
	}
}

// log10FlooredAffineBlocks32 runs the kernel, which takes blocks of 16 values. The values
// behind the last block go through it in a block of their own.
func log10FlooredAffineBlocks32(dst, src []float32, floor, alpha, beta float32) {
	const lanes = 16
	n := len(dst) &^ (lanes - 1)
	if n > 0 {
		log10FlooredAffineSIMD32(dst[:n], src[:n], floor, alpha, beta, logL102Hi32, logL102Lo32, logLog10E32)
	}
	if n < len(dst) {
		var rest [lanes]float32
		copy(rest[:], src[n:len(dst)])
		log10FlooredAffineSIMD32(rest[:], rest[:], floor, alpha, beta, logL102Hi32, logL102Lo32, logLog10E32)
		copy(dst[n:], rest[:])
	}
}
