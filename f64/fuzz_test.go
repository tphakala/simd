package f64

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// Differential fuzz targets for f64, mirroring the f32 set. The dispatched public
// op must agree with the package's pure-Go reference for every length; the
// dominant SIMD bug class is tail/remainder handling at arbitrary lengths around
// the 4/8-lane unrolls. Comparison policy matches f32 (see f32/fuzz_test.go):
// movement/sign and exactly-rounded element ops are bit-exact (NaN==NaN, ±0
// equal), Min/Max/Clamp run on finite inputs, and accumulating ops are compared
// within an n-scaled epsilon * sum-of-magnitudes bound on bounded [-1,1] inputs.

// eps64 is the float64 machine epsilon (2^-52 = 2u).
const eps64 = 2.220446049250313e-16

func f64sBits(raw []byte) []float64 {
	out := make([]float64, len(raw)/8)
	for i := range out {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return out
}

func f64sUnit(raw []byte) []float64 {
	out := make([]float64, len(raw)/8)
	for i := range out {
		u := int64(binary.LittleEndian.Uint64(raw[i*8:]))
		out[i] = float64(u) / 9223372036854775808.0 // / 2^63
	}
	return out
}

func f64sFinite(raw []byte) []float64 {
	out := make([]float64, len(raw)/8)
	for i := range out {
		u := binary.LittleEndian.Uint64(raw[i*8:])
		f := math.Float64frombits(u)
		if f != f || math.IsInf(f, 0) {
			f = float64(int64(u)) / 4294967296.0 // / 2^32
		}
		out[i] = f
	}
	return out
}

func addByteLenSeeds(f *testing.F) {
	f.Helper()
	for _, n := range []int{0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 70, 128, 257} {
		raw := make([]byte, n*8)
		for i := range raw {
			raw[i] = byte(i*37 + 11)
		}
		f.Add(raw)
	}
}

// eqF64: any NaN equals any NaN, +0.0 equals -0.0, else bit-identical.
func eqF64(g, w float64) bool {
	switch {
	case math.IsNaN(g) && math.IsNaN(w):
		return true
	case g == 0 && w == 0:
		return true
	default:
		return math.Float64bits(g) == math.Float64bits(w)
	}
}

func exactEqualF64(t *testing.T, op string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length got %d want %d", op, len(got), len(want))
	}
	for i := range got {
		if !eqF64(got[i], want[i]) {
			t.Fatalf("%s: lane %d got %x want %x (len=%d)", op, i, math.Float64bits(got[i]), math.Float64bits(want[i]), len(got))
		}
	}
}

// sumTol bounds the divergence between two summation orders of nTerms terms whose
// magnitudes total scaleAbs (see f32/fuzz_test.go sumTol).
func sumTol(nTerms int, scaleAbs float64) float64 {
	return (float64(nTerms)+8)*eps64*scaleAbs + 1e-12
}

func sumAbsF64(xs ...[]float64) float64 {
	var s float64
	for _, x := range xs {
		for _, v := range x {
			s += math.Abs(v)
		}
	}
	return s
}

func FuzzF64ElementwiseExact(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sBits(raw)
		h := len(v) / 2
		a, b := v[:h], v[h:2*h]
		got := make([]float64, h)
		want := make([]float64, h)

		Add(got, a, b)
		addGo(want, a, b)
		exactEqualF64(t, "Add", got, want)
		Mul(got, a, b)
		mulGo(want, a, b)
		exactEqualF64(t, "Mul", got, want)
		Sub(got, a, b)
		subGo(want, a, b)
		exactEqualF64(t, "Sub", got, want)
		Abs(got, a)
		absGo(want, a)
		exactEqualF64(t, "Abs", got, want)
		Neg(got, a)
		negGo(want, a)
		exactEqualF64(t, "Neg", got, want)
	})
}

func FuzzF64MinMaxClamp(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		a := f64sFinite(raw)
		if len(a) == 0 {
			return
		}
		if got, want := Min(a), minGo(a); !eqF64(got, want) {
			t.Fatalf("Min got %v want %v (len=%d)", got, want, len(a))
		}
		if got, want := Max(a), maxGo(a); !eqF64(got, want) {
			t.Fatalf("Max got %v want %v (len=%d)", got, want, len(a))
		}
		lo, hi := a[0], a[len(a)-1] // in either order: reversed bounds have a defined result too
		got := make([]float64, len(a))
		want := make([]float64, len(a))
		Clamp(got, a, lo, hi)
		clampGo(want, a, lo, hi)
		exactEqualF64(t, "Clamp", got, want)
	})
}

func FuzzF64Reductions(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sUnit(raw)
		if d := math.Abs(Sum(v) - sumGo(v)); d > sumTol(len(v), sumAbsF64(v)) {
			t.Fatalf("Sum got %v want %v |diff|=%g", Sum(v), sumGo(v), d)
		}
		h := len(v) / 2
		a, b := v[:h], v[h:2*h]
		var dotScale float64
		for i := range a {
			dotScale += math.Abs(a[i] * b[i])
		}
		if d := math.Abs(DotProduct(a, b) - dotProductGo(a, b)); d > sumTol(h, dotScale) {
			t.Fatalf("DotProduct got %v want %v |diff|=%g", DotProduct(a, b), dotProductGo(a, b), d)
		}
	})
}

func FuzzF64FMA(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sUnit(raw)
		third := len(v) / 3
		if third == 0 {
			return
		}
		a, b, c := v[:third], v[third:2*third], v[2*third:3*third]
		got := make([]float64, third)
		want := make([]float64, third)
		FMA(got, a, b, c)
		fmaGo(want, a, b, c)
		for i := range got {
			scale := math.Abs(a[i]*b[i]) + math.Abs(c[i])
			tol := 4*eps64*scale + 1e-12
			if d := math.Abs(got[i] - want[i]); d > tol {
				t.Fatalf("FMA lane %d got %v want %v |diff|=%g tol=%g", i, got[i], want[i], d, tol)
			}
		}
	})
}

func FuzzF64CumulativeSum(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		a := f64sUnit(raw)
		got := make([]float64, len(a))
		want := make([]float64, len(a))
		CumulativeSum(got, a)
		cumulativeSum64Go(want, a)
		var prefixAbs float64
		for i := range a {
			prefixAbs += math.Abs(a[i])
			tol := sumTol(i+1, prefixAbs)
			if d := math.Abs(got[i] - want[i]); d > tol {
				t.Fatalf("CumulativeSum lane %d got %v want %v |diff|=%g tol=%g", i, got[i], want[i], d, tol)
			}
		}
	})
}

func FuzzF64Convolve(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sUnit(raw)
		if len(v) < 4 {
			return
		}
		kLen := 1 + int(raw[0])%min(len(v)-1, 16)
		kernel := v[:kLen]
		signal := v[kLen:]
		if len(signal) < kLen {
			return
		}
		validLen := len(signal) - kLen + 1
		dst := make([]float64, validLen)
		ref := make([]float64, validLen)
		ConvolveValid(dst, signal, kernel)
		convolveValid64Go(ref, signal, kernel)
		convTol := sumTol(kLen, float64(kLen))
		for i := range dst {
			if d := math.Abs(dst[i] - ref[i]); d > convTol {
				t.Fatalf("ConvolveValid lane %d got %v want %v |diff|=%g tol=%g", i, dst[i], ref[i], d, convTol)
			}
		}

		// For any bit pattern, each output has the bits of the dot product of its window.
		bits := f64sBits(raw)
		checkConvolveValid(t, bits[kLen:], bits[:kLen], validLen)

		factor := 1 + int(raw[1])%4
		phase := int(raw[2]) % factor
		span := len(signal) - kLen - phase
		if span < 0 {
			return
		}
		n := span/factor + 1
		ddst := make([]float64, n)
		dref := make([]float64, n)
		ConvolveDecimate(ddst, signal, kernel, factor, phase)
		convolveDecimate64Go(dref, signal, kernel, factor, phase)
		for i := range ddst {
			if d := math.Abs(ddst[i] - dref[i]); d > convTol {
				t.Fatalf("ConvolveDecimate lane %d (factor=%d phase=%d) got %v want %v |diff|=%g tol=%g", i, factor, phase, ddst[i], dref[i], d, convTol)
			}
		}
	})
}

func FuzzF64MaxAbs(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sUnit(raw)
		// abs and max are exact and order-independent, so the SIMD path matches
		// the Go reference bit-for-bit.
		if got, want := MaxAbs(v), maxAbsGo(v); got != want {
			t.Fatalf("MaxAbs got %v want %v", got, want)
		}
	})
}

func FuzzF64ConvolveMaxAbs(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sUnit(raw)
		if len(v) < 4 {
			return
		}
		kLen := 1 + int(raw[0])%min(len(v)-1, 16)
		kernel := v[:kLen]
		signal := v[kLen:]
		if len(signal) < kLen {
			return
		}
		// ConvolveValid and ConvolveValidMaxAbs both give the bits of dotProduct,
		// so the fused peak equals max|ConvolveValid output| exactly.
		out := make([]float64, len(signal)-kLen+1)
		ConvolveValid(out, signal, kernel)
		want := maxAbsGo(out)
		if got := ConvolveValidMaxAbs(signal, kernel); got != want {
			t.Fatalf("ConvolveValidMaxAbs got %v want %v", got, want)
		}

		if kLen >= 2 {
			half := kLen / 2
			kernels := [][]float64{kernel[:half], kernel[half : half*2]}
			var wantMulti float64
			for _, k := range kernels {
				o := make([]float64, len(signal)-len(k)+1)
				ConvolveValid(o, signal, k)
				if m := maxAbsGo(o); m > wantMulti {
					wantMulti = m
				}
			}
			if got := ConvolveValidMaxAbsMulti(signal, kernels); got != wantMulti {
				t.Fatalf("ConvolveValidMaxAbsMulti got %v want %v", got, wantMulti)
			}
		}
	})
}

func FuzzF64InterleaveN(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sBits(raw)
		if len(v) < 2 {
			return
		}
		nc := 1 + int(raw[0])%10
		streamLen := len(v) / nc
		if streamLen == 0 {
			return
		}
		srcs := make([][]float64, nc)
		for c := range srcs {
			srcs[c] = v[c*streamLen : (c+1)*streamLen]
		}
		dst := make([]float64, nc*streamLen)
		ref := make([]float64, nc*streamLen)
		InterleaveN(dst, srcs)
		interleaveNGo(ref, srcs, streamLen)
		exactEqualF64(t, "InterleaveN", dst, ref)

		dsts := make([][]float64, nc)
		drefs := make([][]float64, nc)
		for c := range dsts {
			dsts[c] = make([]float64, streamLen)
			drefs[c] = make([]float64, streamLen)
		}
		DeinterleaveN(dsts, dst)
		deinterleaveNGo(drefs, ref, streamLen)
		for c := range dsts {
			exactEqualF64(t, "DeinterleaveN", dsts[c], drefs[c])
		}
	})
}

// FuzzF64Log differentially fuzzes the dispatched Log/Log2/Log10 against the
// pure-Go references over arbitrary bit patterns, including NaN, infinities,
// negatives, zeros, and subnormals. Specials compare by class, finite values
// within the documented kernel tolerance.
func FuzzF64Log(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sBits(raw)
		if len(v) == 0 {
			return
		}
		got := make([]float64, len(v))
		want := make([]float64, len(v))

		check := func(op string) {
			for i := range got {
				g, w := got[i], want[i]
				switch {
				case math.IsNaN(w):
					if !math.IsNaN(g) {
						t.Fatalf("%s[%d](%v): got %v want NaN", op, i, v[i], g)
					}
				case math.IsInf(w, 0) || w == 0:
					if g != w {
						t.Fatalf("%s[%d](%v): got %v want %v", op, i, v[i], g, w)
					}
				default:
					diff := math.Abs(g - w)
					if math.Abs(w) > 1e-12 {
						diff /= math.Abs(w)
					}
					if !(diff <= logRelTol64) { // true for a NaN too
						t.Fatalf("%s[%d](%g): got %v want %v (err %g)", op, i, v[i], g, w, diff)
					}
				}
			}
		}
		Log(got, v)
		logGo(want, v)
		check("Log")
		Log2(got, v)
		log2Go(want, v)
		check("Log2")
		Log10(got, v)
		log10Go(want, v)
		check("Log10")
	})
}

// FuzzF64Pow differentially fuzzes Pow and PowElem against math.Pow. Of 32 bases, 31 lose
// their sign, so that slices mix long runs for the kernel with values for math.Pow, and the
// latter are compared bit for bit. Lanes of the kernel whose
// |p*ln(x)| lands near the overflow/underflow thresholds (>700) or whose
// true result is subnormal are skipped: the kernel's relative error can flip
// the result class there, and subnormal results lose precision gradually
// (see powAVX).
func FuzzF64Pow(f *testing.F) {
	addByteLenSeeds(f)
	for _, v := range [][]float64{ // an exponent, subnormal bases, and as many exponents
		{0.3, 5e-324, -0.7},
		{0.3, 1e-310, 5e-324, 0.1, -0.7},
		{0.3, 1e-310, 5e-324, 1, 0x1p-1023, 2, 0.3, 0.1, -0.7, 0.3, 0.4},
	} {
		raw := make([]byte, 0, 8*len(v))
		for _, x := range v {
			raw = binary.LittleEndian.AppendUint64(raw, math.Float64bits(x))
		}
		f.Add(raw)
	}
	kernel := cpu.X86.AVX2 && cpu.X86.FMA || cpu.ARM64.NEON
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sBits(raw)
		if len(v) < 3 {
			return
		}
		p := v[0]
		rest := v[1:]
		h := len(rest) / 2
		base, exps := rest[:h], rest[h:2*h]
		for i := range base {
			if i%32 != 5 {
				base[i] = math.Abs(base[i])
			}
		}

		checkLane := func(op string, i int, x, pw, g float64) {
			want := math.Pow(x, pw)
			if !(x > 0 && x <= math.MaxFloat64) || !(math.Abs(pw) <= math.MaxFloat64) {
				if !bitsEqF64(g, want) {
					t.Fatalf("%s[%d](%g, %g): got %v want %v (exact)", op, i, x, pw, g, want)
				}
				return
			}
			huge := math.Abs(pw) > 1<<20 // math.Pow is off by almost 1e-5 for some x next to 1
			if huge && g == want && !kernel {
				return // math.Pow computes the slice
			}
			if huge || x < dblMinNormal64 { // math.Pow is wrong for a subnormal x on amd64, see refLn64
				want = math.Exp(pw * refLn64(x))
			}
			if y := pw * refLn64(x); math.Abs(y) > 700 || math.IsNaN(y) {
				// Near the exact overflow/underflow thresholds the kernel's
				// ~3e-6 error in p*ln(x) can flip the +Inf/0 class.
				return
			}
			if want != 0 && math.Abs(want) < 4e-308 {
				return // subnormal results may flush to 0 in the exp core
			}
			if re := math.Abs(g/want - 1); !(re <= powRelTol64) {
				t.Fatalf("%s[%d](%g, %g): got %v want %v (relErr %g)", op, i, x, pw, g, want, re)
			}
		}

		got := make([]float64, h)
		Pow(got, base, p)
		for i := range got {
			checkLane("Pow", i, base[i], p, got[i])
		}
		PowElem(got, base, exps)
		for i := range got {
			checkLane("PowElem", i, base[i], exps[i], got[i])
		}
	})
}

// FuzzF64RealFFTPower differentially tests the fused power kernel at every length,
// on bounded [-1,1) inputs so the power stays O(1) and the tolerance is robust
// against cancellation. Two checks run per input: (1) the pure-Go reference
// realFFTPower64Go matches an independent unpack-then-square (realFFTUnpack64Go
// squared) to within rounding, pinning the reference's bin math; (2) the dispatched
// kernel (AVX/NEON, fused magnitude-squared) matches the Go reference to within
// rounding, stressing the SIMD tail/remainder at random n. The comparisons are
// tolerance-based, not bit-for-bit, because the Go compiler may contract the
// reference's multiply-adds into hardware FMAs on targets that fuse (arm64, amd64
// at GOAMD64=v3 or higher, and others such as ppc64, s390x, riscv64 and loong64),
// so the last bit of the pure-Go path is not portable.
func FuzzF64RealFFTPower(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		u := f64sUnit(raw) // bounded to [-1, 1)
		n := len(u) / 2
		if n < realFFTUnpackMinN {
			return
		}
		zRe := u[:n]
		zIm := u[n : 2*n]
		twRe := make([]float64, n-1)
		twIm := make([]float64, n-1)
		makePowerTwiddles(twRe, twIm, n)

		dst := make([]float64, n)
		refGo := make([]float64, n)
		outRe := make([]float64, n)
		outIm := make([]float64, n)
		RealFFTPower(dst, zRe, zIm, twRe, twIm)
		realFFTPower64Go(refGo, zRe, zIm, twRe, twIm, n)
		realFFTUnpack64Go(outRe, outIm, zRe, zIm, twRe, twIm, n)

		for k := 1; k < n; k++ {
			unpackSq := outRe[k]*outRe[k] + outIm[k]*outIm[k]
			if !realFFTPowerClose(refGo[k], unpackSq) {
				t.Fatalf("realFFTPower64Go bin %d (n=%d) = %v, unpack-square = %v, diff=%g",
					k, n, refGo[k], unpackSq, refGo[k]-unpackSq)
			}
			if !realFFTPowerClose(dst[k], refGo[k]) {
				t.Fatalf("RealFFTPower bin %d (n=%d) = %v, Go ref = %v, diff=%g",
					k, n, dst[k], refGo[k], dst[k]-refGo[k])
			}
		}
	})
}

// FuzzF64Int32ToFloat64Mul checks every path of Int32ToFloat64Mul against the formula bit
// for bit (any NaN equals any NaN). Each 12 bytes hold one sample and one factor.
func FuzzF64Int32ToFloat64Mul(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		n := len(raw) / 12
		src, b := make([]int32, n), f64sBits(raw[4*n:])[:n]
		for i := range src {
			src[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		checkInt32ToFloat64Mul(t, src, b)
	})
}

// FuzzF64VecMat checks VecMat and its direct paths against the column-outer scalar oracle bit for bit
// (any NaN equals any NaN). Bytes 0..2 pick R, C and the stride padding; the rest
// is raw float64 bits cycled to fill x and m.
func FuzzF64VecMat(f *testing.F) {
	for _, s := range [][3]byte{
		{64, 32, 0}, {36, 32, 0}, {36, 18, 0}, {62, 62, 0}, {59, 59, 3}, {44, 44, 0},
		{39, 39, 5}, {1, 1, 0}, {0, 5, 0}, {3, 4, 1}, {3, 15, 0}, {3, 16, 0},
		{3, 17, 2}, {3, 31, 0}, {3, 33, 1}, {3, 63, 0}, {3, 65, 3}, {7, 2, 0}, {7, 3, 3},
		{3, 7, 0}, {3, 10, 2}, {3, 13, 0},
	} {
		raw := make([]byte, 3+8*17)
		copy(raw, s[:])
		for i := 3; i < len(raw); i++ {
			raw[i] = byte(i*37 + 11)
		}
		f.Add(raw)
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		if len(raw) < 11 {
			return
		}
		r := int(raw[0]) % 71
		c := int(raw[1])%70 + 1
		stride := c + int(raw[2])%4
		vals := f64sBits(raw[3:])
		if len(vals) == 0 {
			return
		}
		fill := func(n int) []float64 {
			v := make([]float64, n)
			for i := range v {
				v[i] = vals[i%len(vals)]
			}
			return v
		}
		x := fill(r)
		var m []float64
		if r > 0 {
			m = fill((r-1)*stride + c)
		}
		vecMatRun(t, c, x, m, stride, func(name string, dst []float64) {
			for j := range dst {
				if want := vecMatNaive(x, m, stride, j); !bitsEqF64(dst[j], want) {
					t.Fatalf("%s R=%d C=%d stride=%d: dst[%d] = %x, want %x", name, r, c, stride, j, math.Float64bits(dst[j]), math.Float64bits(want))
				}
			}
		})
	})
}

// FuzzF64Autocorrelate checks every path of Autocorrelate against the scalar oracle bit
// for bit (any NaN equals any NaN). The first byte picks maxLag, the rest is x as raw bits.
func FuzzF64Autocorrelate(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		if len(raw) < 9 {
			return
		}
		checkAutocorrelate(t, f64sBits(raw[1:]), int(raw[0])%40)
	})
}

// FuzzF64QuantizePow34Bands drives every kernel and the public API with
// arbitrary parameters, band splits (including zero and odd widths) and scales
// (negative, NaN, Inf) and compares them with the literal formula.
func FuzzF64QuantizePow34Bands(f *testing.F) {
	addByteLenSeeds(f)
	f.Add(quantPow34GranuleSeed())
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f64sBits(raw)
		if len(v) < 3 {
			return
		}
		rounding := v[0]
		if math.IsNaN(rounding) {
			rounding = 0.4054
		}
		if rounding <= -1 {
			rounding = -rounding
		}
		limit := v[1]
		if math.IsNaN(limit) {
			limit = 8206
		}
		limit = math.Min(math.Abs(limit), math.MaxInt32)
		src := v[2:]
		var widths []int
		var scales []float64
		rem := len(src)
		for i := 0; i < len(src) && rem > 0; i++ {
			w := min(int(math.Float64bits(src[i])&0xff)%9, rem)
			widths = append(widths, w)
			scales = append(scales, src[i])
			rem -= w
		}
		if rem > 0 {
			widths = append(widths, rem)
			scales = append(scales, 1)
		}
		total := quantPow34Total(widths)
		want := quantPow34Want(src, widths, scales, rounding, limit)
		for _, k := range append([]quantPow34Kernel{quantPow34API}, quantPow34Kernels()...) {
			got := make([]int32, len(src))
			runQuantPow34Kernel(k, got, src, widths, scales, rounding, limit)
			for i := range total {
				if got[i] != want[i] {
					t.Fatalf("%s line %d: x=%v got %d, want %d", k.name, i, src[i], got[i], want[i])
				}
			}
		}
	})
}

// quantPow34GranuleSeed encodes a granule-like input in the fuzz byte format:
// rounding 0.4054, limit 8206, then 576 values. The fuzz target reads each
// band's scale from the leading values and the band width from the low byte,
// so the first values are positive scales near the zero-skip boundary (the skip
// stays enabled), widths cycle through 4, 4, 3, 5, 0, 1, 2 so every tail length
// occurs, and the later lines spread over several magnitudes.
func quantPow34GranuleSeed() []byte {
	widthByte := []uint64{4, 4, 3, 5, 0, 1, 2}
	vals := make([]float64, 0, 578)
	vals = append(vals, 0.4054, 8206)
	for i := range 576 {
		var x float64
		if i < 230 {
			x = 0.3 + 1.2*float64(i%11)/10
		} else {
			x = math.Pow(10, float64(i%9-3)) * (1 + float64(i%7)/10)
		}
		vals = append(vals, math.Float64frombits(math.Float64bits(x)&^0xff|widthByte[i%7]))
	}
	raw := make([]byte, 8*len(vals))
	for i, x := range vals {
		binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(x))
	}
	return raw
}
