//go:build arm64

package c128

import "github.com/tphakala/simd/cpu"

// hasDotProd selects the interleaved kernels of Mul and MulConj. They have no dot product instruction:
// the flag stands for a core of ARMv8.2 or later, such as the Cortex-A76 and those of Apple. The other
// kernels of the two use LD2 and ST2, which is faster on the Cortex-A53 and A72 and slower on the
// Cortex-A76, where LD2 takes twice the time of a plain load. The results are the same, NaN bit
// patterns aside.
var hasDotProd = cpu.ARM64.NEON && cpu.ARM64.DOTPROD

// hasNEON selects every other kernel.
var hasNEON = cpu.ARM64.NEON

func mul128(dst, a, b []complex128) {
	switch {
	case hasDotProd:
		mulInterleavedNEON(dst, a, b)
	case hasNEON:
		mulNEON(dst, a, b)
	default:
		mulGo(dst, a, b)
	}
}

func mulConj128(dst, a, b []complex128) {
	switch {
	case hasDotProd:
		mulConjInterleavedNEON(dst, a, b)
	case hasNEON:
		mulConjNEON(dst, a, b)
	default:
		mulConjGo(dst, a, b)
	}
}

func dotProduct128(a, b []complex128) complex128 {
	if hasNEON {
		return dotProductNEON(a, b)
	}
	return dotProductGo(a, b)
}

func dotProductConj128(a, b []complex128) complex128 {
	if hasNEON {
		return dotProductConjNEON(a, b)
	}
	return dotProductConjGo(a, b)
}

func scale128(dst, a []complex128, s complex128) {
	if hasNEON {
		scaleNEON(dst, a, s)
		return
	}
	scaleGo(dst, a, s)
}

func add128(dst, a, b []complex128) {
	if hasNEON {
		addNEON(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func sub128(dst, a, b []complex128) {
	if hasNEON {
		subNEON(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

func abs128(dst []float64, a []complex128) {
	if hasNEON {
		absNEON(dst, a)
		return
	}
	absGo(dst, a)
}

func absSq128(dst []float64, a []complex128) {
	if hasNEON {
		absSqNEON(dst, a)
		return
	}
	absSqGo(dst, a)
}

func conj128(dst, a []complex128) {
	if hasNEON {
		conjNEON(dst, a)
		return
	}
	conjGo(dst, a)
}

func fromReal128(dst []complex128, src []float64) {
	if hasNEON {
		fromRealNEON(dst, src)
		return
	}
	fromRealGo(dst, src)
}

// mulReal128 has no NEON kernel yet (see issue #259).
func mulReal128(dst, a []complex128, s []float64) {
	mulRealGo(dst, a, s)
}

//go:noescape
func mulNEON(dst, a, b []complex128)

//go:noescape
func mulConjNEON(dst, a, b []complex128)

//go:noescape
func mulInterleavedNEON(dst, a, b []complex128)

//go:noescape
func mulConjInterleavedNEON(dst, a, b []complex128)

//go:noescape
func dotProductNEON(a, b []complex128) complex128

//go:noescape
func dotProductConjNEON(a, b []complex128) complex128

//go:noescape
func scaleNEON(dst, a []complex128, s complex128)

//go:noescape
func addNEON(dst, a, b []complex128)

//go:noescape
func subNEON(dst, a, b []complex128)

//go:noescape
func absNEON(dst []float64, a []complex128)

//go:noescape
func absSqNEON(dst []float64, a []complex128)

//go:noescape
func conjNEON(dst, a []complex128)

//go:noescape
func fromRealNEON(dst []complex128, src []float64)
