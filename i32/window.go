package i32

// windowBlocks is the number of blocks that overlap under a window.
const windowBlocks = 2

// WindowOverlapAddQ31 windows two blocks of n samples with a Q31 window of 2*n and adds them where
// they overlap, n = len(w)/2. For i in [0, n) and j = 2*n-1-i it computes
//
//	dst[i] = r(a[i]*w[j] - b[n-1-i]*w[i])
//	dst[j] = r(a[i]*w[i] + b[n-1-i]*w[j])
//
// in int64, with r(p) = int32((p + 1<<30) >> 31), which rounds to the nearest integer, a tie toward
// plus infinity. The sums and the result wrap, they do not saturate; a result that fits int32 is
// exact. Every path gives the same bits.
//
// The indexes run from both ends of the window, so its length has to be the right one, and
// WindowOverlapAddQ31 does not shorten it to fit the other slices. It panics before it writes
// anything if len(w) is odd, if dst is shorter than w, or if a or b is shorter than len(w)/2.
// Elements beyond those lengths are not read or written.
//
// dst must not overlap a, b or w. a and b are only read, so they can be parts of one array.
func WindowOverlapAddQ31(dst, a, b, w []int32) {
	n := len(w) / windowBlocks
	if len(w)%windowBlocks != 0 {
		panic("i32.WindowOverlapAddQ31: len(w) must be even")
	}
	if len(dst) < len(w) || len(a) < n || len(b) < n {
		panic("i32.WindowOverlapAddQ31: dst must hold len(w) values, a and b len(w)/2")
	}
	windowOverlapAddQ31I32(dst, a[:n], b, w)
}
