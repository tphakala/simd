package i32

// DotProduct returns sum_i int64(a[i]) * int64(b[i]) over i in [0, n),
// n = min(len(a), len(b)). An empty operand returns 0.
//
// The int64 sum wraps rather than saturates. One product is at most 2^62, so two pairs
// of MinInt32 are enough to overflow it. Wrapping addition is associative, so the result
// is bit-identical on every target, for every input.
func DotProduct(a, b []int32) int64 {
	n := min(len(a), len(b))
	if n == 0 {
		return 0
	}
	return dotI32(a[:n], b) // b[:n] would put this function over the inlining budget
}
