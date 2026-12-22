package f32

import "math"

// realFFTInput is one named test signal.
type realFFTInput struct {
	name string
	src  []float32
}

// realFFTInputs returns the signals that separate a transform with the documented
// operation order from one that is merely accurate. Random noise shows a fused or
// reordered product, but not a wrong sign of zero, an inexact zero twiddle or a scale
// factor applied in the wrong place; the sparse, constant, signed-zero, subnormal and
// near-overflow signals do. It needs nothing but the math package and draws from an
// integer generator, so the signals are the same on every architecture.
func realFFTInputs(n int) []realFFTInput {
	seed := uint64(n)
	next := func() uint64 { // splitmix64
		seed += 0x9E3779B97F4A7C15
		z := seed
		z = (z ^ z>>30) * 0xBF58476D1CE4E5B9
		z = (z ^ z>>27) * 0x94D049BB133111EB
		return z ^ z>>31
	}
	// pcm is a 16-bit sample as a multiple of 2^-15.
	pcm := func() float32 { return float32(int16(next())) / 32768 }
	fill := func(f func(i int) float32) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = f(i)
		}
		return x
	}
	sign := func(v float32) float32 { return math.Float32frombits(math.Float32bits(v) ^ uint32(next()>>63)<<31) }
	// sparse is silence with count samples given by f.
	sparse := func(count int, f func() float32) []float32 {
		x := make([]float32, n)
		for range count {
			x[next()%uint64(n)] = f()
		}
		return x
	}
	scaled := func(exp int) []float32 {
		return fill(func(int) float32 { return pcm() * float32(math.Ldexp(1, exp)) })
	}
	inf := float32(math.Inf(1))

	const signedZeroDraws = 160
	in := make([]realFFTInput, 0, signedZeroDraws+32)
	in = append(in, []realFFTInput{
		{"noise", fill(func(int) float32 { return pcm() })},
		{"sparse", sparse(3, pcm)},
		{"near silence", sparse(5, func() float32 { return sign(1.0 / 32768) })},
		{"constant", fill(func(int) float32 { return 0.7 })},
		{"alternating", fill(func(i int) float32 { return 0.7 - 1.4*float32(i&1) })},
		{"zeros", make([]float32, n)},
		{"negative zeros", fill(func(int) float32 { return -1 / inf })},
		{"mixed zeros", fill(func(int) float32 { return sign(0) })},
		{"subnormal", fill(func(int) float32 { return math.Float32frombits(uint32(next()) & 0x807FFFFF) })},
		{"tiny", scaled(-118)},
		{"huge 2^122", scaled(122)},
		{"huge 2^124", scaled(124)},
		{"one infinity", sparse(1, func() float32 { return -inf })},
		{"one NaN", sparse(1, func() float32 { return inf - inf })},
	}...)
	// Impulses at the first samples, inside the first half, at the middle and at the last sample.
	for _, at := range []int{0, 1, 2, 3, n / 16, n/16 + 1, n / 2, n - 1} {
		x := make([]float32, n)
		x[at] = sign(1)
		in = append(in, realFFTInput{"impulse", x})
	}
	// Zeros that are mostly negative. One draw in ten to fifty shows a term negated the
	// wrong way or a skipped product by the unit twiddle, so there are many.
	for range signedZeroDraws {
		in = append(in, realFFTInput{"mostly negative zeros", fill(func(int) float32 {
			if next()&7 == 0 {
				return 0
			}
			return -1 / inf
		})})
	}
	return in
}

// realFFTWindow is a parabola with exactly representable values, so that it does not
// depend on a library cosine.
func realFFTWindow(n int) []float32 {
	w := make([]float32, n)
	for i := range w {
		w[i] = float32(4*i*(n-i)) / float32(n*n)
	}
	return w
}
