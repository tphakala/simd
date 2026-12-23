//go:build amd64

package c64

import "github.com/tphakala/simd/cpu"

// The CPU features the dispatchers test, best first. A new flag also goes into the list in
// forTiers, which clears them in this order to run the lower tiers (TestAmd64TierFlags).
//
// The dispatchers call the kernels directly. A call through a function value defeats
// //go:noescape, and the caller's stack buffers then move to the heap (#326).
//
// A case that names hasAVX512 and hasAVXFMA runs the AVX kernel on both tiers, because the
// operation has no AVX-512 kernel (#75, #96). The kernels named ...SSE2 use BLENDPS, which is
// SSE4.1.
var (
	hasAVX512 = cpu.X86.AVX512F && cpu.X86.AVX512VL
	hasAVXFMA = cpu.X86.AVX && cpu.X86.FMA
	hasSSE41  = cpu.X86.SSE41
)

func mul64(dst, a, b []complex64) {
	switch {
	case hasAVX512:
		mulAVX512(dst, a, b)
	case hasAVXFMA:
		mulAVX(dst, a, b)
	case hasSSE41:
		mulSSE2(dst, a, b)
	default:
		mulGo(dst, a, b)
	}
}

func mulConj64(dst, a, b []complex64) {
	switch {
	case hasAVX512:
		mulConjAVX512(dst, a, b)
	case hasAVXFMA:
		mulConjAVX(dst, a, b)
	case hasSSE41:
		mulConjSSE2(dst, a, b)
	default:
		mulConjGo(dst, a, b)
	}
}

func dotProduct64(a, b []complex64) complex64 {
	switch {
	case hasAVX512, hasAVXFMA:
		return dotProductAVX(a, b)
	case hasSSE41:
		return dotProductSSE2(a, b)
	default:
		return dotProductGo(a, b)
	}
}

func dotProductConj64(a, b []complex64) complex64 {
	switch {
	case hasAVX512, hasAVXFMA:
		return dotProductConjAVX(a, b)
	case hasSSE41:
		return dotProductConjSSE2(a, b)
	default:
		return dotProductConjGo(a, b)
	}
}

func scale64(dst, a []complex64, s complex64) {
	switch {
	case hasAVX512:
		scaleAVX512(dst, a, s)
	case hasAVXFMA:
		scaleAVX(dst, a, s)
	case hasSSE41:
		scaleSSE2(dst, a, s)
	default:
		scaleGo(dst, a, s)
	}
}

func add64(dst, a, b []complex64) {
	switch {
	case hasAVX512:
		addAVX512(dst, a, b)
	case hasAVXFMA:
		addAVX(dst, a, b)
	case hasSSE41:
		addSSE2(dst, a, b)
	default:
		addGo(dst, a, b)
	}
}

func sub64(dst, a, b []complex64) {
	switch {
	case hasAVX512:
		subAVX512(dst, a, b)
	case hasAVXFMA:
		subAVX(dst, a, b)
	case hasSSE41:
		subSSE2(dst, a, b)
	default:
		subGo(dst, a, b)
	}
}

func abs64(dst []float32, a []complex64) {
	switch {
	case hasAVX512:
		absAVX512(dst, a)
	case hasAVXFMA:
		absAVX(dst, a)
	case hasSSE41:
		absSSE2(dst, a)
	default:
		absGo(dst, a)
	}
}

func absSq64(dst []float32, a []complex64) {
	switch {
	case hasAVX512:
		absSqAVX512(dst, a)
	case hasAVXFMA:
		absSqAVX(dst, a)
	case hasSSE41:
		absSqSSE2(dst, a)
	default:
		absSqGo(dst, a)
	}
}

func conj64(dst, a []complex64) {
	switch {
	case hasAVX512:
		conjAVX512(dst, a)
	case hasAVXFMA:
		conjAVX(dst, a)
	case hasSSE41:
		conjSSE2(dst, a)
	default:
		conjGo(dst, a)
	}
}

func fromReal64(dst []complex64, src []float32) {
	switch {
	case hasAVX512:
		fromRealAVX512(dst, src)
	case hasAVXFMA:
		fromRealAVX(dst, src)
	case hasSSE41:
		fromRealSSE2(dst, src)
	default:
		fromRealGo(dst, src)
	}
}

// mulReal64 has no SIMD kernel yet (see issue #259).
func mulReal64(dst, a []complex64, s []float32) {
	mulRealGo(dst, a, s)
}

// AVX+FMA assembly function declarations (4x complex64 per iteration)
//
//go:noescape
func mulAVX(dst, a, b []complex64)

//go:noescape
func mulConjAVX(dst, a, b []complex64)

//go:noescape
func dotProductAVX(a, b []complex64) complex64

//go:noescape
func dotProductConjAVX(a, b []complex64) complex64

//go:noescape
func scaleAVX(dst, a []complex64, s complex64)

//go:noescape
func addAVX(dst, a, b []complex64)

//go:noescape
func subAVX(dst, a, b []complex64)

// AVX-512 assembly function declarations (8x complex64 per iteration)
//
//go:noescape
func mulAVX512(dst, a, b []complex64)

//go:noescape
func mulConjAVX512(dst, a, b []complex64)

//go:noescape
func scaleAVX512(dst, a []complex64, s complex64)

//go:noescape
func addAVX512(dst, a, b []complex64)

//go:noescape
func subAVX512(dst, a, b []complex64)

// SSE2 assembly function declarations (2x complex64 per iteration)
//
//go:noescape
func mulSSE2(dst, a, b []complex64)

//go:noescape
func mulConjSSE2(dst, a, b []complex64)

//go:noescape
func dotProductSSE2(a, b []complex64) complex64

//go:noescape
func dotProductConjSSE2(a, b []complex64) complex64

//go:noescape
func scaleSSE2(dst, a []complex64, s complex64)

//go:noescape
func addSSE2(dst, a, b []complex64)

//go:noescape
func subSSE2(dst, a, b []complex64)

// Abs assembly function declarations

//go:noescape
func absAVX512(dst []float32, a []complex64)

//go:noescape
func absAVX(dst []float32, a []complex64)

//go:noescape
func absSSE2(dst []float32, a []complex64)

// AbsSq assembly function declarations

//go:noescape
func absSqAVX512(dst []float32, a []complex64)

//go:noescape
func absSqAVX(dst []float32, a []complex64)

//go:noescape
func absSqSSE2(dst []float32, a []complex64)

// Conj assembly function declarations

//go:noescape
func conjAVX512(dst, a []complex64)

//go:noescape
func conjAVX(dst, a []complex64)

//go:noescape
func conjSSE2(dst, a []complex64)

// FromReal assembly function declarations

//go:noescape
func fromRealAVX512(dst []complex64, src []float32)

//go:noescape
func fromRealAVX(dst []complex64, src []float32)

//go:noescape
func fromRealSSE2(dst []complex64, src []float32)
