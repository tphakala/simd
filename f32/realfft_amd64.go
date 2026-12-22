//go:build amd64

package f32

import "github.com/tphakala/simd/cpu"

// Vector widths of the RealFFT kernels, in float32 lanes.
const (
	realFFTLanesAVX2 = 8
	realFFTLanesSSE2 = 4
)

// realFFTLanes returns the lane count of the tier this CPU runs. NewRealFFT lays
// the plan out for it, and the dispatchers below pick the kernel by it.
func realFFTLanes() int {
	switch {
	case cpu.X86.AVX2:
		return realFFTLanesAVX2
	case cpu.X86.SSE2:
		return realFFTLanesSSE2
	default:
		return 1
	}
}

func realFFTFirst(out, src, window, tw []float32, l, lanes int) {
	if cpu.X86.AVX2 && lanes == realFFTLanesAVX2 {
		realFFTFirstAVX2(&out[0], &src[0], &window[0], &tw[0], l)
		return
	}
	if cpu.X86.SSE2 && lanes == realFFTLanesSSE2 {
		realFFTFirstSSE2(&out[0], &src[0], &window[0], &tw[0], l)
		return
	}
	realFFTFirstGo(out, src, window, tw, l)
}

func realFFTPass(out, in, tw []float32, s, l, lanes int) {
	if cpu.X86.AVX2 && lanes == realFFTLanesAVX2 {
		realFFTPassAVX2(&out[0], &in[0], &tw[0], s, l)
		return
	}
	if cpu.X86.SSE2 && lanes == realFFTLanesSSE2 {
		realFFTPassSSE2(&out[0], &in[0], &tw[0], s, l)
		return
	}
	realFFTPassGo(out, in, tw, s, l)
}

func realFFTLast(outRe, outIm, in []float32, s, radix, lanes int) {
	if cpu.X86.AVX2 && lanes == realFFTLanesAVX2 {
		switch radix {
		case realFFTRadix8:
			realFFTLast8AVX2(&outRe[0], &outIm[0], &in[0], s)
		case realFFTRadix4:
			realFFTLast4AVX2(&outRe[0], &outIm[0], &in[0], s)
		default:
			realFFTLast2AVX2(&outRe[0], &outIm[0], &in[0], s)
		}
		return
	}
	if cpu.X86.SSE2 && lanes == realFFTLanesSSE2 {
		switch radix {
		case realFFTRadix8:
			realFFTLast8SSE2(&outRe[0], &outIm[0], &in[0], s)
		case realFFTRadix4:
			realFFTLast4SSE2(&outRe[0], &outIm[0], &in[0], s)
		default:
			realFFTLast2SSE2(&outRe[0], &outIm[0], &in[0], s)
		}
		return
	}
	realFFTLastGo(outRe, outIm, in, s, radix)
}

func realFFTSplit(re, im, zRe, zIm, tw []float32, lanes int) {
	if cpu.X86.AVX2 && lanes == realFFTLanesAVX2 {
		realFFTSplitAVX2(&re[0], &im[0], &zRe[0], &zIm[0], &tw[0], len(re)-1)
		return
	}
	if cpu.X86.SSE2 && lanes == realFFTLanesSSE2 {
		realFFTSplitSSE2(&re[0], &im[0], &zRe[0], &zIm[0], &tw[0], len(re)-1)
		return
	}
	realFFTSplitGo(re, im, zRe, zIm, tw)
}

//go:noescape
func realFFTFirstAVX2(out, src, window, tw *float32, l int)

//go:noescape
func realFFTPassAVX2(out, in, tw *float32, s, l int)

//go:noescape
func realFFTLast8AVX2(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTLast4AVX2(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTLast2AVX2(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTSplitAVX2(re, im, zRe, zIm, tw *float32, c int)

//go:noescape
func realFFTFirstSSE2(out, src, window, tw *float32, l int)

//go:noescape
func realFFTPassSSE2(out, in, tw *float32, s, l int)

//go:noescape
func realFFTLast8SSE2(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTLast4SSE2(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTLast2SSE2(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTSplitSSE2(re, im, zRe, zIm, tw *float32, c int)
