package i32

// Clamp writes dst[i] = min(max(a[i], minVal), maxVal) for i in [0, n),
// n = min(len(dst), len(a)). If minVal > maxVal, every element becomes maxVal.
//
// dst may alias a exactly (element for element) but must not otherwise overlap it, as for
// [ScaleQ31].
func Clamp(dst, a []int32, minVal, maxVal int32) {
	// The early return and a[:n] of Abs would put this function over the inlining budget.
	clampI32(dst[:min(len(dst), len(a))], a, minVal, maxVal)
}
