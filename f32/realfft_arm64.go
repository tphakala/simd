//go:build arm64

package f32

// realFFTLanesNEON is the vector width of the RealFFT kernels, in float32 lanes.
const realFFTLanesNEON = 4

// realFFTLanes returns the lane count of the tier this CPU runs. NewRealFFT lays
// the plan out for it, and the dispatchers below pick the kernel by it.
func realFFTLanes() int {
	if hasNEON {
		return realFFTLanesNEON
	}
	return 1
}

func realFFTFirst(out, src, window, tw []float32, l, lanes int) {
	if hasNEON && lanes == realFFTLanesNEON {
		realFFTFirstNEON(&out[0], &src[0], &window[0], &tw[0], l)
		return
	}
	realFFTFirstGo(out, src, window, tw, l)
}

func realFFTPass(out, in, tw []float32, s, l, lanes int) {
	if hasNEON && lanes == realFFTLanesNEON {
		realFFTPassNEON(&out[0], &in[0], &tw[0], s, l)
		return
	}
	realFFTPassGo(out, in, tw, s, l)
}

func realFFTLast(outRe, outIm, in []float32, s, radix, lanes int) {
	if hasNEON && lanes == realFFTLanesNEON {
		switch radix {
		case realFFTRadix8:
			realFFTLast8NEON(&outRe[0], &outIm[0], &in[0], s)
		case realFFTRadix4:
			realFFTLast4NEON(&outRe[0], &outIm[0], &in[0], s)
		default:
			realFFTLast2NEON(&outRe[0], &outIm[0], &in[0], s)
		}
		return
	}
	realFFTLastGo(outRe, outIm, in, s, radix)
}

func realFFTSplit(re, im, zRe, zIm, tw []float32, lanes int) {
	if hasNEON && lanes == realFFTLanesNEON {
		realFFTSplitNEON(&re[0], &im[0], &zRe[0], &zIm[0], &tw[0], len(re)-1)
		return
	}
	realFFTSplitGo(re, im, zRe, zIm, tw)
}

//go:noescape
func realFFTFirstNEON(out, src, window, tw *float32, l int)

//go:noescape
func realFFTPassNEON(out, in, tw *float32, s, l int)

//go:noescape
func realFFTLast8NEON(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTLast4NEON(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTLast2NEON(outRe, outIm, in *float32, s int)

//go:noescape
func realFFTSplitNEON(re, im, zRe, zIm, tw *float32, c int)
