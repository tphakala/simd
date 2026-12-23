//go:build amd64

package c128

import "github.com/tphakala/simd/cpu"

// Minimum number of complex128 elements required for SIMD operations.
// AVX processes 2 complex128 values per 256-bit register (4 float64).
// AVX-512 processes 4 complex128 values per 512-bit register (8 float64).
const (
	minAVXElements    = 2
	minAVX512Elements = 4
)

// The CPU features the dispatchers test, best first. A new flag also goes into the list in
// forTiers, which clears them in this order to run the lower tiers (TestAmd64TierFlags).
//
// The dispatchers call the kernels directly. A call through a function value defeats
// //go:noescape, and the caller's stack buffers then move to the heap (#326).
//
// A case that names hasAVX512 and hasAVXFMA runs the AVX kernel on both tiers, because the
// operation has no AVX-512 kernel (#75, #96). A kernel that needs no FMA sits behind hasAVX, so a
// CPU with AVX and without FMA runs it.
var (
	hasAVX512 = cpu.X86.AVX512F && cpu.X86.AVX512VL
	hasAVXFMA = cpu.X86.AVX && cpu.X86.FMA
	hasAVX    = cpu.X86.AVX
	hasSSE2   = cpu.X86.SSE2
)

func mul128(dst, a, b []complex128) {
	switch {
	case hasAVX512:
		mulAVX512(dst, a, b)
	case hasAVXFMA:
		mulAVX(dst, a, b)
	case hasSSE2:
		mulSSE2(dst, a, b)
	default:
		mulGo(dst, a, b)
	}
}

func mulConj128(dst, a, b []complex128) {
	switch {
	case hasAVX512:
		mulConjAVX512(dst, a, b)
	case hasAVXFMA:
		mulConjAVX(dst, a, b)
	case hasSSE2:
		mulConjSSE2(dst, a, b)
	default:
		mulConjGo(dst, a, b)
	}
}

func dotProduct128(a, b []complex128) complex128 {
	switch {
	case hasAVX512, hasAVXFMA:
		return dotProductAVX(a, b)
	case hasSSE2:
		return dotProductSSE2(a, b)
	default:
		return dotProductGo(a, b)
	}
}

func dotProductConj128(a, b []complex128) complex128 {
	switch {
	case hasAVX512, hasAVXFMA:
		return dotProductConjAVX(a, b)
	case hasSSE2:
		return dotProductConjSSE2(a, b)
	default:
		return dotProductConjGo(a, b)
	}
}

func scale128(dst, a []complex128, s complex128) {
	switch {
	case hasAVX512:
		scaleAVX512(dst, a, s)
	case hasAVXFMA:
		scaleAVX(dst, a, s)
	case hasSSE2:
		scaleSSE2(dst, a, s)
	default:
		scaleGo(dst, a, s)
	}
}

func add128(dst, a, b []complex128) {
	switch {
	case hasAVX512:
		addAVX512(dst, a, b)
	case hasAVX:
		addAVX(dst, a, b)
	case hasSSE2:
		addSSE2(dst, a, b)
	default:
		addGo(dst, a, b)
	}
}

func sub128(dst, a, b []complex128) {
	switch {
	case hasAVX512:
		subAVX512(dst, a, b)
	case hasAVX:
		subAVX(dst, a, b)
	case hasSSE2:
		subSSE2(dst, a, b)
	default:
		subGo(dst, a, b)
	}
}

func abs128(dst []float64, a []complex128) {
	switch {
	case hasAVX512:
		absAVX512(dst, a)
	case hasAVX:
		absAVX(dst, a)
	case hasSSE2:
		absSSE2(dst, a)
	default:
		absGo(dst, a)
	}
}

func absSq128(dst []float64, a []complex128) {
	switch {
	case hasAVX512:
		absSqAVX512(dst, a)
	case hasAVX:
		absSqAVX(dst, a)
	case hasSSE2:
		absSqSSE2(dst, a)
	default:
		absSqGo(dst, a)
	}
}

func conj128(dst, a []complex128) {
	switch {
	case hasAVX512:
		conjAVX512(dst, a)
	case hasAVX:
		conjAVX(dst, a)
	case hasSSE2:
		conjSSE2(dst, a)
	default:
		conjGo(dst, a)
	}
}

func fromReal128(dst []complex128, src []float64) {
	switch {
	case hasAVX512:
		fromRealAVX512(dst, src)
	case hasAVX:
		fromRealAVX(dst, src)
	case hasSSE2:
		fromRealSSE2(dst, src)
	default:
		fromRealGo(dst, src)
	}
}

// mulReal128 has no SIMD kernel yet (see issue #259).
func mulReal128(dst, a []complex128, s []float64) {
	mulRealGo(dst, a, s)
}

// AVX+FMA assembly function declarations (2x complex128 per iteration)
//
//go:noescape
func mulAVX(dst, a, b []complex128)

//go:noescape
func mulConjAVX(dst, a, b []complex128)

//go:noescape
func dotProductAVX(a, b []complex128) complex128

//go:noescape
func dotProductConjAVX(a, b []complex128) complex128

//go:noescape
func scaleAVX(dst, a []complex128, s complex128)

//go:noescape
func addAVX(dst, a, b []complex128)

//go:noescape
func subAVX(dst, a, b []complex128)

// AVX-512 assembly function declarations (4x complex128 per iteration)
//
//go:noescape
func mulAVX512(dst, a, b []complex128)

//go:noescape
func mulConjAVX512(dst, a, b []complex128)

//go:noescape
func scaleAVX512(dst, a []complex128, s complex128)

//go:noescape
func addAVX512(dst, a, b []complex128)

//go:noescape
func subAVX512(dst, a, b []complex128)

// SSE2 assembly function declarations (1x complex128 per iteration)
//
//go:noescape
func mulSSE2(dst, a, b []complex128)

//go:noescape
func mulConjSSE2(dst, a, b []complex128)

//go:noescape
func dotProductSSE2(a, b []complex128) complex128

//go:noescape
func dotProductConjSSE2(a, b []complex128) complex128

//go:noescape
func scaleSSE2(dst, a []complex128, s complex128)

//go:noescape
func addSSE2(dst, a, b []complex128)

//go:noescape
func subSSE2(dst, a, b []complex128)

// Abs assembly function declarations

//go:noescape
func absAVX512(dst []float64, a []complex128)

//go:noescape
func absAVX(dst []float64, a []complex128)

//go:noescape
func absSSE2(dst []float64, a []complex128)

// AbsSq assembly function declarations

//go:noescape
func absSqAVX512(dst []float64, a []complex128)

//go:noescape
func absSqAVX(dst []float64, a []complex128)

//go:noescape
func absSqSSE2(dst []float64, a []complex128)

// Conj assembly function declarations

//go:noescape
func conjAVX512(dst, a []complex128)

//go:noescape
func conjAVX(dst, a []complex128)

//go:noescape
func conjSSE2(dst, a []complex128)

// FromReal assembly function declarations

//go:noescape
func fromRealAVX512(dst []complex128, src []float64)

//go:noescape
func fromRealAVX(dst []complex128, src []float64)

//go:noescape
func fromRealSSE2(dst []complex128, src []float64)
