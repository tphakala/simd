package i32

// SumAbsShifted returns the sum of |a[i] >> shift| over a. The shift is arithmetic and comes
// first: it rounds toward minus infinity, so -1 adds 1 at every shift. An L1 norm of samples
// that carry more fractional bits than the result needs is one use.
//
// The int32 sum wraps rather than saturates, and at a shift of 0 so does |MinInt32|, as in
// [Abs]. Both are exact modulo 2^32, so the result is bit-identical on every target.
//
// shift must be in [0, 31]; SumAbsShifted panics otherwise. An empty a returns 0. a is
// read-only; the call allocates nothing.
func SumAbsShifted(a []int32, shift int) int32 {
	if shift < 0 || shift > gainShiftMax {
		panic("i32.SumAbsShifted: shift must be in [0, 31]")
	}
	if len(a) == 0 {
		return 0
	}
	return sumAbsShiftedI32(a, shift)
}
