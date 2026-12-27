//go:build !amd64 && !arm64

package i32

func interleave2I32(dst, a, b []int32)   { interleave2Go(dst, a, b) }
func deinterleave2I32(a, b, src []int32) { deinterleave2Go(a, b, src) }

func interleave2Int16LEI32(dst []byte, a, b []int32) { interleave2Int16LEGo(dst, a, b) }
func interleave2Int24LEI32(dst []byte, a, b []int32) { interleave2Int24LEGo(dst, a, b) }

func addI32(dst, a, b []int32) { addGo(dst, a, b) }
func subI32(dst, a, b []int32) { subGo(dst, a, b) }
func absI32(dst, a []int32)    { absGo(dst, a) }
func sumI32(a []int32) int32   { return sumGo(a) }

func minMaxI32(res []int32) (minVal, maxVal int32) { return minMaxGo(res) }

func negWhereNegI32(dst, mag []int32, sign []float32) { negWhereNegGo(dst, mag, sign) }

func scaleQ15I32(dst, a []int32, k int16) { scaleQ15Go(dst, a, k) }

func butterflyI32(lo, hi []int32) { butterflyGo(lo, hi) }

func firValidQ15I32(dst, x []int32, taps []int16) { firValidQ15Go(dst, x, taps) }

func clampI32(dst, a []int32, minVal, maxVal int32) { clampGo(dst, a, minVal, maxVal) }

func packInt16LEI32(dst []byte, a []int32)             { packInt16LEGo(dst, a) }
func packInt24LEI32(dst []byte, a []int32)             { packInt24LEGo(dst, a) }
func unpackInt16LEI32(dst []int32, src []byte)         { unpackInt16LEGo(dst, src) }
func unpackInt24LEI32(dst []int32, src []byte)         { unpackInt24LEGo(dst, src) }
func deinterleave2Int16LEI32(a, b []int32, src []byte) { deinterleave2Int16LEGo(a, b, src) }
func deinterleave2Int24LEI32(a, b []int32, src []byte) { deinterleave2Int24LEGo(a, b, src) }

func packInt16LESaturateI32(dst []byte, a []int32, shift int) { packInt16LESaturateGo(dst, a, shift) }

func interleave2Int16LESaturateI32(dst []byte, a, b []int32, shift int) {
	interleave2Int16LESaturateGo(dst, a, b, shift)
}

func windowOverlapAddQ31I32(dst, a, b, w []int32) { windowOverlapAddQ31Go(dst, a, b, w) }
