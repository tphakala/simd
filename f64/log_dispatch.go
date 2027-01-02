//go:build amd64 || arm64

package f64

import "math"

// Reconstruction constants for the shared SIMD log core (logAVX / logNEON64).
// The core computes, per lane, result = e*k1hi + (lnm*k2 + e*k1lo), where
// x = m * 2^e with m in [sqrt(2)/2, sqrt(2)) and lnm = ln(m). The hi/lo pairs
// keep the e*ln(2) (resp. e*log10(2)) term exact: the hi part has its low
// mantissa bits zeroed (fdlibm splittings), so the product with the
// integer-valued e introduces no rounding, and the remainder rides in the lo
// term.
const (
	logLn2Hi64  = 6.93147180369123816490e-01 // 0x3fe62e42fee00000
	logLn2Lo64  = 1.90821492927058770002e-10 // 0x3dea39ef35793c76
	logL102Hi64 = 3.01029995663611771306e-01 // 0x3fd34413509f6000, log10(2) hi
	logL102Lo64 = 3.69423907715893078616e-13 // 0x3d59fef311f12b36, log10(2) lo
	logLog2E64  = 1 / math.Ln2               // 0x3ff71547652b82fe
	logLog10E64 = 1 / math.Ln10              // 0x3fdbcb7b1526e50e
)

// posFinite64 reports whether x is positive and finite, the bases that the fused
// exp(p*ln(x)) kernels take. The others have math.Pow edge semantics that the kernels do
// not implement (negative bases with integer exponents, signed zeros, infinities, NaN
// propagation).
func posFinite64(x float64) bool {
	return x > 0 && x <= math.MaxFloat64
}

// finite64 reports whether x is finite, the exponents that the kernels take.
func finite64(x float64) bool {
	return x-x == 0
}

func pow64(dst, src []float64, exp float64) {
	if !logSIMDOK() || exp == 0 || !finite64(exp) {
		powGo(dst, src, exp)
		return
	}
	// The look at src[0] spares a slice of zeros, such as the power spectrum of silence,
	// the scan. powRuns64 looks at the elements of a slice that is too short for it.
	if len(dst) >= powScanMin && src[0] > 0 && posFiniteSIMD64(src[:len(dst)]) {
		powSIMD64(dst, src, exp)
		return
	}
	powRuns64(dst, src, exp)
}

func powElem64(dst, base, exp []float64) {
	if !logSIMDOK() {
		powElemGo(dst, base, exp)
		return
	}
	if len(dst) >= powScanMin && base[0] > 0 && posFiniteSIMD64(base[:len(dst)]) && allFiniteSIMD64(exp[:len(dst)]) {
		powElemSIMD64(dst, base, exp)
		return
	}
	powElemRuns64(dst, base, exp)
}

// powRunBlock is the number of elements that the vector scans look at in the search for the
// end of a run.
const powRunBlock = 16

// powRuns64 is Pow for a slice with bases that the kernel does not take, or one too short for
// the scan. math.Pow computes those bases, and the kernel the runs of other ones between them.
func powRuns64(dst, src []float64, exp float64) {
	src = src[:len(dst)]
	var atZero float64 // +0 to the power exp
	if exp < 0 {
		atZero = math.Inf(1)
	}
	for i := 0; i < len(src); {
		for ; i < len(src) && !posFinite64(src[i]); i++ {
			if math.Float64bits(src[i]) == 0 {
				dst[i] = atZero
			} else {
				dst[i] = math.Pow(src[i], exp)
			}
		}
		run := i
		for len(src)-i >= powRunBlock && posFiniteSIMD64(src[i:i+powRunBlock]) {
			i += powRunBlock
		}
		for i < len(src) && posFinite64(src[i]) {
			i++
		}
		if run < i {
			powSIMD64(dst[run:i], src[run:i], exp)
		}
	}
}

// powElemRuns64 is powRuns64 for PowElem, where an exponent that is not finite needs
// math.Pow too.
func powElemRuns64(dst, base, exp []float64) {
	base, exp = base[:len(dst)], exp[:len(dst)]
	for i := 0; i < len(base); {
		for ; i < len(base) && !(posFinite64(base[i]) && finite64(exp[i])); i++ {
			if math.Float64bits(base[i]) == 0 && exp[i] > 0 {
				dst[i] = 0
			} else {
				dst[i] = math.Pow(base[i], exp[i])
			}
		}
		run := i
		for len(base)-i >= powRunBlock && posFiniteSIMD64(base[i:i+powRunBlock]) && allFiniteSIMD64(exp[i:i+powRunBlock]) {
			i += powRunBlock
		}
		for i < len(base) && posFinite64(base[i]) && finite64(exp[i]) {
			i++
		}
		if run < i {
			powElemSIMD64(dst[run:i], base[run:i], exp[run:i])
		}
	}
}
