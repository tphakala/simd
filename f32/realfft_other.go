//go:build !amd64 && !arm64

package f32

// realFFTLanes returns the lane count of the portable form: one.
func realFFTLanes() int { return 1 }

func realFFTFirst(out, src, window, tw []float32, l, _ int) {
	realFFTFirstGo(out, src, window, tw, l)
}
func realFFTPass(out, in, tw []float32, s, l, _ int) { realFFTPassGo(out, in, tw, s, l) }
func realFFTLast(outRe, outIm, in []float32, s, radix, _ int) {
	realFFTLastGo(outRe, outIm, in, s, radix)
}
func realFFTSplit(re, im, zRe, zIm, tw []float32, _ int) { realFFTSplitGo(re, im, zRe, zIm, tw) }
