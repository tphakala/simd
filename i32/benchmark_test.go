package i32

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// Benchmarks pair the dispatched (SIMD) path with the pure-Go baseline so the
// speedup is visible directly. SetBytes counts the three buffers touched
// (a + b read, dst written), 4 bytes per int32.

const benchN = 1000

func BenchmarkInterleave2_1000(b *testing.B) {
	a := make([]int32, benchN)
	c := make([]int32, benchN)
	dst := make([]int32, benchN*2)
	for i := range a {
		a[i] = int32(i)
		c[i] = int32(i + benchN)
	}
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		Interleave2(dst, a, c)
	}
}

func BenchmarkInterleave2Go_1000(b *testing.B) {
	a := make([]int32, benchN)
	c := make([]int32, benchN)
	dst := make([]int32, benchN*2)
	for i := range a {
		a[i] = int32(i)
		c[i] = int32(i + benchN)
	}
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		interleave2Go(dst, a, c)
	}
}

func BenchmarkDeinterleave2_1000(b *testing.B) {
	src := make([]int32, benchN*2)
	a := make([]int32, benchN)
	c := make([]int32, benchN)
	for i := range src {
		src[i] = int32(i)
	}
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		Deinterleave2(a, c, src)
	}
}

func BenchmarkDeinterleave2Go_1000(b *testing.B) {
	src := make([]int32, benchN*2)
	a := make([]int32, benchN)
	c := make([]int32, benchN)
	for i := range src {
		src[i] = int32(i)
	}
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		deinterleave2Go(a, c, src)
	}
}

func benchAB() (a, b, dst []int32) {
	a = make([]int32, benchN)
	b = make([]int32, benchN)
	dst = make([]int32, benchN)
	for i := range a {
		a[i] = int32(i)
		b[i] = int32(i - benchN/2)
	}
	return a, b, dst
}

func BenchmarkAdd_1000(b *testing.B) {
	x, y, dst := benchAB()
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		Add(dst, x, y)
	}
}

func BenchmarkAddGo_1000(b *testing.B) {
	x, y, dst := benchAB()
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		addGo(dst, x, y)
	}
}

func BenchmarkSub_1000(b *testing.B) {
	x, y, dst := benchAB()
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		Sub(dst, x, y)
	}
}

func BenchmarkSubGo_1000(b *testing.B) {
	x, y, dst := benchAB()
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		subGo(dst, x, y)
	}
}

func BenchmarkMinMax_1000(b *testing.B) {
	res, _, _ := benchAB()
	b.SetBytes(benchN * 4)
	for b.Loop() {
		MinMax(res)
	}
}

func BenchmarkMinMaxGo_1000(b *testing.B) {
	res, _, _ := benchAB()
	b.SetBytes(benchN * 4)
	for b.Loop() {
		minMaxGo(res)
	}
}

// Tier-3 benchmarks. 1000 is a multiple of both vector widths; 25 and 1003
// are deliberate non-multiples of 4 and 8, so the rest behind the last full
// block is always on the clock rather than structurally idle. Sum SetBytes counts a; Abs counts
// a read and dst written.

func benchmarkSum(b *testing.B, n int, fn func(a []int32) int32) {
	b.Helper()
	a := make([]int32, n)
	for i := range a {
		a[i] = int32(i*7 - 3000)
	}
	b.SetBytes(int64(n) * 4)
	for b.Loop() {
		_ = fn(a)
	}
}

func BenchmarkSum_25(b *testing.B)   { benchmarkSum(b, 25, Sum) }
func BenchmarkSum_1000(b *testing.B) { benchmarkSum(b, 1000, Sum) }
func BenchmarkSum_1003(b *testing.B) { benchmarkSum(b, 1003, Sum) }

func BenchmarkSumGo_25(b *testing.B)   { benchmarkSum(b, 25, sumGo) }
func BenchmarkSumGo_1000(b *testing.B) { benchmarkSum(b, 1000, sumGo) }
func BenchmarkSumGo_1003(b *testing.B) { benchmarkSum(b, 1003, sumGo) }

func benchmarkAbs(b *testing.B, n int, fn func(dst, a []int32)) {
	b.Helper()
	a := make([]int32, n)
	dst := make([]int32, n)
	for i := range a {
		a[i] = int32(i*7 - 3000)
	}
	b.SetBytes(int64(n) * 4 * 2)
	for b.Loop() {
		fn(dst, a)
	}
}

func BenchmarkAbs_25(b *testing.B)   { benchmarkAbs(b, 25, Abs) }
func BenchmarkAbs_1000(b *testing.B) { benchmarkAbs(b, 1000, Abs) }
func BenchmarkAbs_1003(b *testing.B) { benchmarkAbs(b, 1003, Abs) }

func BenchmarkAbsGo_25(b *testing.B)   { benchmarkAbs(b, 25, absGo) }
func BenchmarkAbsGo_1000(b *testing.B) { benchmarkAbs(b, 1000, absGo) }
func BenchmarkAbsGo_1003(b *testing.B) { benchmarkAbs(b, 1003, absGo) }

func benchmarkNegWhereNeg(b *testing.B, n int, fn func(dst, mag []int32, sign []float32)) {
	b.Helper()
	mag := make([]int32, n)
	sign := make([]float32, n)
	dst := make([]int32, n)
	for i := range mag {
		mag[i] = int32(i*7 - 3000)
		sign[i] = float32(i%3 - 1) // mix of -1, 0, 1 so both the negate and keep branches run
	}
	b.SetBytes(int64(n) * 4 * 3)
	for b.Loop() {
		fn(dst, mag, sign)
	}
}

func BenchmarkNegWhereNeg_25(b *testing.B)   { benchmarkNegWhereNeg(b, 25, NegWhereNeg) }
func BenchmarkNegWhereNeg_1000(b *testing.B) { benchmarkNegWhereNeg(b, 1000, NegWhereNeg) }
func BenchmarkNegWhereNeg_1003(b *testing.B) { benchmarkNegWhereNeg(b, 1003, NegWhereNeg) }

func BenchmarkNegWhereNegGo_25(b *testing.B)   { benchmarkNegWhereNeg(b, 25, negWhereNegGo) }
func BenchmarkNegWhereNegGo_1000(b *testing.B) { benchmarkNegWhereNeg(b, 1000, negWhereNegGo) }
func BenchmarkNegWhereNegGo_1003(b *testing.B) { benchmarkNegWhereNeg(b, 1003, negWhereNegGo) }

func benchmarkScaleQ31(b *testing.B, n int, fn func(dst, a []int32, k int32)) {
	b.Helper()
	a := make([]int32, n)
	dst := make([]int32, n)
	for i := range a {
		a[i] = int32(i*7 - 3000)
	}
	const k = int32(0x40000000) // 0.5 in Q31
	b.SetBytes(int64(n) * 4 * 2)
	for b.Loop() {
		fn(dst, a, k)
	}
}

func BenchmarkScaleQ31_8(b *testing.B)    { benchmarkScaleQ31(b, 8, ScaleQ31) }
func BenchmarkScaleQ31_16(b *testing.B)   { benchmarkScaleQ31(b, 16, ScaleQ31) }
func BenchmarkScaleQ31_25(b *testing.B)   { benchmarkScaleQ31(b, 25, ScaleQ31) }
func BenchmarkScaleQ31_1000(b *testing.B) { benchmarkScaleQ31(b, 1000, ScaleQ31) }
func BenchmarkScaleQ31_1003(b *testing.B) { benchmarkScaleQ31(b, 1003, ScaleQ31) }

func BenchmarkScaleQ31Go_8(b *testing.B)    { benchmarkScaleQ31(b, 8, scaleQ31Go) }
func BenchmarkScaleQ31Go_25(b *testing.B)   { benchmarkScaleQ31(b, 25, scaleQ31Go) }
func BenchmarkScaleQ31Go_1000(b *testing.B) { benchmarkScaleQ31(b, 1000, scaleQ31Go) }
func BenchmarkScaleQ31Go_1003(b *testing.B) { benchmarkScaleQ31(b, 1003, scaleQ31Go) }

// BenchmarkScaleQ31InPlace_1000 scales a onto itself. A separate dst is never read, so on
// a core that does not allocate a cache line on a store miss (ARM1176) its stores go to
// memory, a cost an in-place call does not have.
func BenchmarkScaleQ31InPlace_1000(b *testing.B) {
	benchmarkScaleQ31(b, 1000, func(_, a []int32, k int32) { ScaleQ31(a, a, k) })
}

func benchmarkScaleQ15(b *testing.B, n int, fn func(dst, a []int32, k int16)) {
	b.Helper()
	a := make([]int32, n)
	dst := make([]int32, n)
	for i := range a {
		a[i] = int32(i*7 - 3000)
	}
	const k = int16(0x4000) // 0.5 in Q15
	b.SetBytes(int64(n) * 4 * 2)
	for b.Loop() {
		fn(dst, a, k)
	}
}

func BenchmarkScaleQ15_25(b *testing.B)   { benchmarkScaleQ15(b, 25, ScaleQ15) }
func BenchmarkScaleQ15_1000(b *testing.B) { benchmarkScaleQ15(b, 1000, ScaleQ15) }
func BenchmarkScaleQ15_1003(b *testing.B) { benchmarkScaleQ15(b, 1003, ScaleQ15) }

func BenchmarkScaleQ15Go_25(b *testing.B)   { benchmarkScaleQ15(b, 25, scaleQ15Go) }
func BenchmarkScaleQ15Go_1000(b *testing.B) { benchmarkScaleQ15(b, 1000, scaleQ15Go) }
func BenchmarkScaleQ15Go_1003(b *testing.B) { benchmarkScaleQ15(b, 1003, scaleQ15Go) }

func benchmarkGainQ31(b *testing.B, n int, fn func(dst, a []int32, g int32, preShift, postShift int)) {
	b.Helper()
	a := make([]int32, n)
	dst := make([]int32, n)
	for i := range a {
		a[i] = int32(i*7 - 3000)
	}
	const g = int32(0x40000000) // 0.5 in Q31
	const preShift, postShift = 9, 12
	b.SetBytes(int64(n) * 4 * 2)
	for b.Loop() {
		fn(dst, a, g, preShift, postShift)
	}
}

func BenchmarkGainQ31_4(b *testing.B)    { benchmarkGainQ31(b, 4, GainQ31) }
func BenchmarkGainQ31_8(b *testing.B)    { benchmarkGainQ31(b, 8, GainQ31) }
func BenchmarkGainQ31_16(b *testing.B)   { benchmarkGainQ31(b, 16, GainQ31) }
func BenchmarkGainQ31_24(b *testing.B)   { benchmarkGainQ31(b, 24, GainQ31) }
func BenchmarkGainQ31_25(b *testing.B)   { benchmarkGainQ31(b, 25, GainQ31) }
func BenchmarkGainQ31_1000(b *testing.B) { benchmarkGainQ31(b, 1000, GainQ31) }
func BenchmarkGainQ31_1003(b *testing.B) { benchmarkGainQ31(b, 1003, GainQ31) }

func BenchmarkGainQ31Go_8(b *testing.B)    { benchmarkGainQ31(b, 8, gainQ31Go) }
func BenchmarkGainQ31Go_25(b *testing.B)   { benchmarkGainQ31(b, 25, gainQ31Go) }
func BenchmarkGainQ31Go_1000(b *testing.B) { benchmarkGainQ31(b, 1000, gainQ31Go) }
func BenchmarkGainQ31Go_1003(b *testing.B) { benchmarkGainQ31(b, 1003, gainQ31Go) }

// Butterfly is in-place, so each call rewrites both slices. Resetting them to a
// fixed pattern between iterations is unnecessary for timing because the operation
// is length-bound, not value-bound (no data-dependent branches). SetBytes counts
// both slices read and both written, 4 bytes per int32.
func benchmarkButterfly(b *testing.B, n int, fn func(lo, hi []int32)) {
	b.Helper()
	lo := make([]int32, n)
	hi := make([]int32, n)
	for i := range lo {
		lo[i] = int32(i*7 - 3000)
		hi[i] = int32(i*3 + 1000)
	}
	b.SetBytes(int64(n) * 4 * 2)
	for b.Loop() {
		fn(lo, hi)
	}
}

func BenchmarkButterfly_25(b *testing.B)   { benchmarkButterfly(b, 25, Butterfly) }
func BenchmarkButterfly_1000(b *testing.B) { benchmarkButterfly(b, 1000, Butterfly) }
func BenchmarkButterfly_1003(b *testing.B) { benchmarkButterfly(b, 1003, Butterfly) }

func BenchmarkButterflyGo_25(b *testing.B)   { benchmarkButterfly(b, 25, butterflyGo) }
func BenchmarkButterflyGo_1000(b *testing.B) { benchmarkButterfly(b, 1000, butterflyGo) }
func BenchmarkButterflyGo_1003(b *testing.B) { benchmarkButterfly(b, 1003, butterflyGo) }

// MaxAbs is a reduction reading a single slice, like Sum: SetBytes counts a. The
// window slides over two tones plus noise: the pure-Go loops branch on the data, so a
// ramp would time only the path where each element is a new maximum, and one fixed
// window would let the branch predictor learn it.
func benchmarkMaxAbs(b *testing.B, n int, fn func(a []int32) int32) {
	b.Helper()
	const starts = 1024
	rng := rand.New(rand.NewSource(1))
	sig := make([]int32, n+starts)
	for i := range sig {
		t := float64(i)
		sig[i] = int32(1e8*math.Sin(t*0.058) + 5e7*math.Sin(t*0.31) + 5e7*(rng.Float64()-0.5))
	}
	b.SetBytes(int64(n) * 4)
	for off := 0; b.Loop(); off = (off + 13) % starts {
		_ = fn(sig[off : off+n])
	}
}

func BenchmarkMaxAbs_8(b *testing.B)    { benchmarkMaxAbs(b, 8, MaxAbs) }
func BenchmarkMaxAbs_25(b *testing.B)   { benchmarkMaxAbs(b, 25, MaxAbs) }
func BenchmarkMaxAbs_64(b *testing.B)   { benchmarkMaxAbs(b, 64, MaxAbs) }
func BenchmarkMaxAbs_1000(b *testing.B) { benchmarkMaxAbs(b, 1000, MaxAbs) }
func BenchmarkMaxAbs_1003(b *testing.B) { benchmarkMaxAbs(b, 1003, MaxAbs) }

func BenchmarkMaxAbsGo_8(b *testing.B)    { benchmarkMaxAbs(b, 8, maxAbsGo) }
func BenchmarkMaxAbsGo_25(b *testing.B)   { benchmarkMaxAbs(b, 25, maxAbsGo) }
func BenchmarkMaxAbsGo_64(b *testing.B)   { benchmarkMaxAbs(b, 64, maxAbsGo) }
func BenchmarkMaxAbsGo_1000(b *testing.B) { benchmarkMaxAbs(b, 1000, maxAbsGo) }
func BenchmarkMaxAbsGo_1003(b *testing.B) { benchmarkMaxAbs(b, 1003, maxAbsGo) }

func benchmarkShiftedSum(b *testing.B, n int, fn func(a []int32, shift int) int32) {
	b.Helper()
	a := make([]int32, n)
	for i := range a {
		a[i] = int32(i*7 - 3000)
	}
	const shift = 3 // a representative band-energy pre-shift
	b.SetBytes(int64(n) * 4)
	for b.Loop() {
		_ = fn(a, shift)
	}
}

func BenchmarkSumSqShiftedQ31_25(b *testing.B)   { benchmarkShiftedSum(b, 25, SumSqShiftedQ31) }
func BenchmarkSumSqShiftedQ31_1000(b *testing.B) { benchmarkShiftedSum(b, 1000, SumSqShiftedQ31) }
func BenchmarkSumSqShiftedQ31_1003(b *testing.B) { benchmarkShiftedSum(b, 1003, SumSqShiftedQ31) }

func BenchmarkSumSqShiftedQ31Go_25(b *testing.B) {
	benchmarkShiftedSum(b, 25, sumSqShiftedQ31Go)
}

func BenchmarkSumSqShiftedQ31Go_1000(b *testing.B) {
	benchmarkShiftedSum(b, 1000, sumSqShiftedQ31Go)
}

func BenchmarkSumSqShiftedQ31Go_1003(b *testing.B) {
	benchmarkShiftedSum(b, 1003, sumSqShiftedQ31Go)
}

// FIRValidQ15 is a sliding valid convolution: each of the outLen = n - kl + 1
// outputs runs the full kl-tap inner loop, so cost scales with outLen*kl. The
// 5-tap case is combFilterConst; the 16-tap case stresses a longer kernel.
// SetBytes counts the outputs written, 4 bytes per int32.
func benchmarkFIRValidQ15(b *testing.B, kl, outLen int, fn func(dst, x []int32, taps []int16)) {
	b.Helper()
	x := make([]int32, outLen+kl-1)
	taps := make([]int16, kl)
	for i := range x {
		x[i] = int32(i*7 - 3000)
	}
	for i := range taps {
		taps[i] = int16(i*11 - 3)
	}
	dst := make([]int32, outLen)
	b.SetBytes(int64(outLen) * 4)
	for b.Loop() {
		fn(dst, x, taps)
	}
}

func BenchmarkFIRValidQ15_5(b *testing.B)    { benchmarkFIRValidQ15(b, 5, benchN-4, FIRValidQ15) }
func BenchmarkFIRValidQ15_5x8(b *testing.B)  { benchmarkFIRValidQ15(b, 5, 8, FIRValidQ15) }
func BenchmarkFIRValidQ15_5x15(b *testing.B) { benchmarkFIRValidQ15(b, 5, 15, FIRValidQ15) }
func BenchmarkFIRValidQ15_16(b *testing.B)   { benchmarkFIRValidQ15(b, 16, benchN-15, FIRValidQ15) }

func BenchmarkFIRValidQ15Go_5(b *testing.B)  { benchmarkFIRValidQ15(b, 5, benchN-4, firValidQ15Go) }
func BenchmarkFIRValidQ15Go_16(b *testing.B) { benchmarkFIRValidQ15(b, 16, benchN-15, firValidQ15Go) }

// FIRSymValidQ15 is a symmetric-pair-folded valid convolution: each of the
// outLen = n - 2K outputs runs a center tap plus K mirror pairs (window 2K+1),
// each pair folded before a single Q15 truncation, so cost scales with
// outLen*(K+1). K=2 is the 5-tap combFilterConst driver; K=8 stresses a longer
// symmetric kernel. SetBytes counts the outputs written, 4 bytes per int32.
func benchmarkFIRSymValidQ15(b *testing.B, k, outLen int, fn func(dst, x []int32, center int16, pairs []int16)) {
	b.Helper()
	x := make([]int32, outLen+2*k)
	pairs := make([]int16, k)
	center := int16(0x4000)
	for i := range x {
		x[i] = int32(i*7 - 3000)
	}
	for i := range pairs {
		pairs[i] = int16(i*11 - 3)
	}
	dst := make([]int32, outLen)
	b.SetBytes(int64(outLen) * 4)
	for b.Loop() {
		fn(dst, x, center, pairs)
	}
}

func BenchmarkFIRSymValidQ15_2(b *testing.B)     { benchmarkFIRSymValidQ15(b, 2, benchN-4, FIRSymValidQ15) }
func BenchmarkFIRSymValidQ15_2x8(b *testing.B)   { benchmarkFIRSymValidQ15(b, 2, 8, FIRSymValidQ15) }
func BenchmarkFIRSymValidQ15_2x15(b *testing.B)  { benchmarkFIRSymValidQ15(b, 2, 15, FIRSymValidQ15) }
func BenchmarkFIRSymValidQ15_2x120(b *testing.B) { benchmarkFIRSymValidQ15(b, 2, 120, FIRSymValidQ15) }
func BenchmarkFIRSymValidQ15_8(b *testing.B) {
	benchmarkFIRSymValidQ15(b, 8, benchN-16, FIRSymValidQ15)
}

func BenchmarkFIRSymValidQ15Go_2(b *testing.B) {
	benchmarkFIRSymValidQ15(b, 2, benchN-4, firSymValidQ15Go)
}
func BenchmarkFIRSymValidQ15Go_8(b *testing.B) {
	benchmarkFIRSymValidQ15(b, 8, benchN-16, firSymValidQ15Go)
}

// DotProduct and ShiftRightRound run at lengths a fixed-point codec calls them with. 11
// leaves three elements to the scalar tail of every kernel.

func benchmarkDot(b *testing.B, n int, fn func(a, c []int32) int64) {
	b.Helper()
	a, c := genI32(n, 1), genI32(n, 2)
	b.SetBytes(int64(n) * 4 * 2)
	for b.Loop() {
		_ = fn(a, c)
	}
}

func BenchmarkDotProduct_8(b *testing.B)   { benchmarkDot(b, 8, DotProduct) }
func BenchmarkDotProduct_11(b *testing.B)  { benchmarkDot(b, 11, DotProduct) }
func BenchmarkDotProduct_120(b *testing.B) { benchmarkDot(b, 120, DotProduct) }

func BenchmarkDotProductGo_8(b *testing.B)   { benchmarkDot(b, 8, dotGo) }
func BenchmarkDotProductGo_11(b *testing.B)  { benchmarkDot(b, 11, dotGo) }
func BenchmarkDotProductGo_120(b *testing.B) { benchmarkDot(b, 120, dotGo) }

// Clamp and the right shifts read a and write dst as Abs does, so benchmarkAbs drives them.

func clamp1000(dst, a []int32)   { Clamp(dst, a, -1000, 1000) }
func clamp1000Go(dst, a []int32) { clampGo(dst, a, -1000, 1000) }

func BenchmarkClamp_4(b *testing.B)     { benchmarkAbs(b, 4, clamp1000) }
func BenchmarkClamp_15(b *testing.B)    { benchmarkAbs(b, 15, clamp1000) }
func BenchmarkClamp_960(b *testing.B)   { benchmarkAbs(b, 960, clamp1000) }
func BenchmarkClampGo_4(b *testing.B)   { benchmarkAbs(b, 4, clamp1000Go) }
func BenchmarkClampGo_15(b *testing.B)  { benchmarkAbs(b, 15, clamp1000Go) }
func BenchmarkClampGo_960(b *testing.B) { benchmarkAbs(b, 960, clamp1000Go) }

func shiftRightRound12(dst, a []int32)   { ShiftRightRound(dst, a, 12) }
func shiftRightRound12Go(dst, a []int32) { shiftRightGo(dst, a, 1<<11, 12) }

func BenchmarkShiftRightRound_8(b *testing.B)   { benchmarkAbs(b, 8, shiftRightRound12) }
func BenchmarkShiftRightRound_960(b *testing.B) { benchmarkAbs(b, 960, shiftRightRound12) }

func BenchmarkShiftRightRoundGo_8(b *testing.B)   { benchmarkAbs(b, 8, shiftRightRound12Go) }
func BenchmarkShiftRightRoundGo_960(b *testing.B) { benchmarkAbs(b, 960, shiftRightRound12Go) }

// BenchmarkShiftLeft covers short calls, which the dispatch cut decides, and audio block sizes.
func BenchmarkShiftLeft(b *testing.B) {
	for _, n := range []int{2, 4, 7, 8, 12, 16, 24, 40, 88, 480, 1000, 4096} {
		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			benchmarkAbs(b, n, func(dst, a []int32) { ShiftLeft(dst, a, 4) })
		})
		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			benchmarkAbs(b, n, func(dst, a []int32) { shiftLeftGo(dst, a, 4) })
		})
	}
}

// BenchmarkPCM runs one block of the kernels (8 frames), 11 frames, whose last block overlaps
// the first, and audio block sizes. SetBytes counts the packed bytes.
func BenchmarkPCM(b *testing.B) {
	for _, op := range []struct {
		name  string
		frame int
		fn    func(x, y []int32, buf []byte)
	}{
		{"PackInt16", 2, func(x, _ []int32, buf []byte) { PackInt16LE(buf, x) }},
		{"PackInt16Go", 2, func(x, _ []int32, buf []byte) { packInt16LEGo(buf, x) }},
		{"PackInt24", 3, func(x, _ []int32, buf []byte) { PackInt24LE(buf, x) }},
		{"PackInt24Go", 3, func(x, _ []int32, buf []byte) { packInt24LEGo(buf, x) }},
		{"Interleave2Int16", 4, func(x, y []int32, buf []byte) { Interleave2Int16LE(buf, x, y) }},
		{"Interleave2Int16Go", 4, func(x, y []int32, buf []byte) { interleave2Int16LEGo(buf, x, y) }},
		{"PackInt16Saturate", 2, func(x, _ []int32, buf []byte) { PackInt16LESaturate(buf, x, 16) }},
		{"PackInt16SaturateGo", 2, func(x, _ []int32, buf []byte) { packInt16LESaturateGo(buf, x, 16) }},
		{"Interleave2Int16Saturate", 4, func(x, y []int32, buf []byte) { Interleave2Int16LESaturate(buf, x, y, 16) }},
		{"Interleave2Int16SaturateGo", 4, func(x, y []int32, buf []byte) { interleave2Int16LESaturateGo(buf, x, y, 16) }},
		{"Interleave2Int24", 6, func(x, y []int32, buf []byte) { Interleave2Int24LE(buf, x, y) }},
		{"Interleave2Int24Go", 6, func(x, y []int32, buf []byte) { interleave2Int24LEGo(buf, x, y) }},
		{"UnpackInt16", 2, unpackMono(UnpackInt16LE)},
		{"UnpackInt16Go", 2, unpackMono(unpackInt16LEGo)},
		{"UnpackInt24", 3, unpackMono(UnpackInt24LE)},
		{"UnpackInt24Go", 3, unpackMono(unpackInt24LEGo)},
		{"Deinterleave2Int16", 4, Deinterleave2Int16LE},
		{"Deinterleave2Int16Go", 4, deinterleave2Int16LEGo},
		{"Deinterleave2Int24", 6, Deinterleave2Int24LE},
		{"Deinterleave2Int24Go", 6, deinterleave2Int24LEGo},
	} {
		for _, n := range []int{8, 11, 64, 576, 1152, 4096} {
			b.Run(fmt.Sprintf("%s_%d", op.name, n), func(b *testing.B) {
				x, y, buf := genI32(n, 1), genI32(n, 2), make([]byte, op.frame*n)
				b.SetBytes(int64(len(buf)))
				for b.Loop() {
					op.fn(x, y, buf)
				}
			})
		}
	}
}

// BenchmarkWindowOverlapAddQ31 runs one block of each kernel, 11 samples, whose last block overlaps the
// first, and the lengths of audio transforms.
func BenchmarkWindowOverlapAddQ31(b *testing.B) {
	for _, op := range []struct {
		name string
		fn   func(dst, a, b, w []int32)
	}{{"SIMD", WindowOverlapAddQ31}, {"Go", windowOverlapAddQ31Go}} {
		for _, n := range []int{4, 8, 11, 64, 512} {
			b.Run(fmt.Sprintf("%s_%d", op.name, n), func(b *testing.B) {
				x, y, w, dst := genI32(n, 1), genI32(n, 2), genI32(2*n, 3), make([]int32, 2*n)
				b.SetBytes(int64(len(dst) * 4))
				for b.Loop() {
					op.fn(dst, x, y, w)
				}
			})
		}
	}
}

func BenchmarkSumAbsShifted_8(b *testing.B)   { benchmarkShiftedSum(b, 8, SumAbsShifted) }
func BenchmarkSumAbsShifted_40(b *testing.B)  { benchmarkShiftedSum(b, 40, SumAbsShifted) }
func BenchmarkSumAbsShifted_960(b *testing.B) { benchmarkShiftedSum(b, 960, SumAbsShifted) }

func BenchmarkSumAbsShiftedGo_8(b *testing.B)   { benchmarkShiftedSum(b, 8, sumAbsShiftedGo) }
func BenchmarkSumAbsShiftedGo_40(b *testing.B)  { benchmarkShiftedSum(b, 40, sumAbsShiftedGo) }
func BenchmarkSumAbsShiftedGo_960(b *testing.B) { benchmarkShiftedSum(b, 960, sumAbsShiftedGo) }
