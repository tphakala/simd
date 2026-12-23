package i32

// ShiftRight writes dst[i] = a[i] >> shift for i in [0, n), n = min(len(dst), len(a)).
// The shift is arithmetic: it rounds toward minus infinity. A shift of 0 copies a to
// dst.
//
// shift must be in [0, 31]; ShiftRight panics otherwise. dst may alias a exactly
// (element for element) but must not otherwise overlap it, as for [ScaleQ31].
func ShiftRight(dst, a []int32, shift int) {
	if shift < 0 || shift > gainShiftMax {
		panic("i32.ShiftRight: shift must be in [0, 31]")
	}
	n := min(len(dst), len(a))
	if n == 0 {
		return
	}
	shiftRightI32(dst[:n], a[:n], 0, shift)
}

// ShiftRightRound writes dst[i] = (a[i] + bias) >> shift for i in [0, n),
// n = min(len(dst), len(a)), with bias = (int32(1)<<shift)>>1. This is the integer
// PSHR32, the output stage of [GainQ31]. A shift of 0 copies a to dst, and shifts of 1 to
// 30 round half up.
//
// The int32 addition wraps, so at those shifts a sum past MaxInt32 gives a negative
// result. At a shift of 31, int32(1)<<shift is MinInt32 and bias is -2^30: the result is
// -1 for a[i] in [-2^30, 2^30) and 0 for any other value.
//
// shift must be in [0, 31]; ShiftRightRound panics otherwise. The aliasing rule is that
// of [ShiftRight].
func ShiftRightRound(dst, a []int32, shift int) {
	if shift < 0 || shift > gainShiftMax {
		panic("i32.ShiftRightRound: shift must be in [0, 31]")
	}
	n := min(len(dst), len(a))
	if n == 0 {
		return
	}
	bias := (int32(1) << shift) >> 1
	shiftRightI32(dst[:n], a[:n], bias, shift)
}

// ShiftLeft writes dst[i] = a[i] << shift for i in [0, n), n = min(len(dst), len(a)). Bits
// shifted out are lost: the result wraps, it does not saturate. A shift of 0 copies a to dst.
//
// shift must be in [0, 31]; ShiftLeft panics otherwise. The aliasing rule is that of
// [ShiftRight].
func ShiftLeft(dst, a []int32, shift int) {
	if uint(shift) > gainShiftMax {
		panic("i32.ShiftLeft: shift must be in [0, 31]")
	}
	shiftLeftI32(dst[:min(len(dst), len(a))], a, shift)
}
