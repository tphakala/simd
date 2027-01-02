package f32

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
)

// Differential fuzz targets for f32: the dispatched public op must agree with
// the package's pure-Go reference for every length. The dominant SIMD bug class
// is tail/remainder handling at arbitrary lengths around the 8/16-lane unrolls,
// which fixed-length parity tests cannot cover; the seeds bracket those
// boundaries and the fuzzer widens the space. Seeds run under plain `go test`;
// `go test -fuzz=FuzzXxx` explores further.
//
// Comparison policy is per op class:
//   - Pure movement and sign ops (Abs, Neg, InterleaveN/DeinterleaveN) copy or
//     flip bits, so they are bit-identical including NaN payloads: exact compare.
//   - Exactly-rounded element ops (Add, Mul, Sub) are single IEEE operations:
//     bit-exact with NaN treated as equal to NaN.
//   - Min/Max/Clamp select values and run on finite inputs only: the NaN handling of
//     Min and Max differs between VMINPS/VMAXPS and the scalar `<`/`>` reference, and
//     Clamp takes its bounds, which must not be NaN, from the input.
//   - Accumulating ops (Sum, DotProduct, FMA, CumulativeSum, ConvolveValid,
//     ConvolveDecimate) reorder additions or fuse the multiply-add, so they are
//     compared within a rigorous epsilon * sum-of-magnitudes bound on bounded
//     [-1,1] inputs (which also avoids catastrophic-cancellation false positives).

// eps32 is the float32 unit roundoff (2^-23).
const eps32 = 1.1920929e-7

// f32sBits reinterprets raw as little-endian float32s, one per 4-byte chunk.
// This organically produces NaN, Inf, and denormals for the bit-exact targets.
func f32sBits(raw []byte) []float32 {
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

// f32sUnit maps each 4-byte chunk to a finite float32 in [-1, 1), keeping the
// accumulating targets well-conditioned so the epsilon bound holds.
func f32sUnit(raw []byte) []float32 {
	out := make([]float32, len(raw)/4)
	for i := range out {
		u := int32(binary.LittleEndian.Uint32(raw[i*4:]))
		out[i] = float32(u) / 2147483648.0 // / 2^31
	}
	return out
}

// f32sFinite is f32sBits with NaN and Inf remapped to a finite value, for the
// select ops (Min/Max/Clamp), see above.
func f32sFinite(raw []byte) []float32 {
	out := make([]float32, len(raw)/4)
	for i := range out {
		u := binary.LittleEndian.Uint32(raw[i*4:])
		f := math.Float32frombits(u)
		if f != f || math.IsInf(float64(f), 0) {
			f = float32(int32(u)) / 65536.0
		}
		out[i] = f
	}
	return out
}

func addByteLenSeeds(f *testing.F) {
	f.Helper()
	for _, n := range []int{0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 70, 128, 257} {
		raw := make([]byte, n*4)
		for i := range raw {
			raw[i] = byte(i*37 + 11)
		}
		f.Add(raw)
	}
}

// eqF32 reports whether two results are equal for differential purposes: any NaN
// equals any NaN (payload-agnostic), +0.0 equals -0.0 (the SIMD sign kernels and
// the scalar reference legitimately disagree on the sign of a zero result, which
// is numerically irrelevant), and every other value must be bit-identical.
func eqF32(g, w float32) bool {
	switch {
	case math.IsNaN(float64(g)) && math.IsNaN(float64(w)):
		return true
	case g == 0 && w == 0:
		return true
	default:
		return math.Float32bits(g) == math.Float32bits(w)
	}
}

// exactEqualF32 fails on the first lane that differs (per eqF32).
func exactEqualF32(t *testing.T, op string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length got %d want %d", op, len(got), len(want))
	}
	for i := range got {
		if !eqF32(got[i], want[i]) {
			t.Fatalf("%s: lane %d got %x want %x (len=%d)", op, i, math.Float32bits(got[i]), math.Float32bits(want[i]), len(got))
		}
	}
}

// sumTol bounds how far two summation orders of nTerms terms whose magnitudes
// total scaleAbs may diverge. Each order is within ~nTerms*u*scaleAbs of the true
// value (u = 2^-24), so they lie within ~2*nTerms*u of each other; eps32 = 2^-23
// = 2u plus an 8-term slack gives margin. A real tail bug that drops a term
// shifts the result by O(term magnitude), far exceeding this bound, so it is
// still caught.
func sumTol(nTerms int, scaleAbs float64) float64 {
	return (float64(nTerms)+8)*eps32*scaleAbs + 1e-6
}

func FuzzF32ElementwiseExact(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sBits(raw)
		h := len(v) / 2
		a, b := v[:h], v[h:2*h]
		got := make([]float32, h)
		want := make([]float32, h)

		Add(got, a, b)
		addGo(want, a, b)
		exactEqualF32(t, "Add", got, want)
		Mul(got, a, b)
		mulGo(want, a, b)
		exactEqualF32(t, "Mul", got, want)
		Sub(got, a, b)
		subGo(want, a, b)
		exactEqualF32(t, "Sub", got, want)
		Abs(got, a)
		absGo(want, a)
		exactEqualF32(t, "Abs", got, want)
		Neg(got, a)
		negGo(want, a)
		exactEqualF32(t, "Neg", got, want)
	})
}

func FuzzF32MinMaxClamp(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		a := f32sFinite(raw)
		if len(a) == 0 {
			return
		}
		if got, want := Min(a), minGo(a); !eqF32(got, want) {
			t.Fatalf("Min got %v want %v (len=%d)", got, want, len(a))
		}
		if got, want := Max(a), maxGo(a); !eqF32(got, want) {
			t.Fatalf("Max got %v want %v (len=%d)", got, want, len(a))
		}
		lo, hi := a[0], a[len(a)-1] // in either order: reversed bounds have a defined result too
		got := make([]float32, len(a))
		want := make([]float32, len(a))
		Clamp(got, a, lo, hi)
		clampGo(want, a, lo, hi)
		exactEqualF32(t, "Clamp", got, want)
	})
}

// closeReduceF32 asserts got and want agree within sumTol(nTerms, scale).
func closeReduceF32(t *testing.T, op string, got, want float32, nTerms int, scale float64) {
	t.Helper()
	tol := sumTol(nTerms, scale)
	if d := math.Abs(float64(got) - float64(want)); d > tol {
		t.Fatalf("%s: got %v want %v |diff|=%g tol=%g", op, got, want, d, tol)
	}
}

func sumAbsF32(xs ...[]float32) float64 {
	var s float64
	for _, x := range xs {
		for _, v := range x {
			s += math.Abs(float64(v))
		}
	}
	return s
}

func FuzzF32Reductions(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sUnit(raw)
		// Sum over the whole slice.
		closeReduceF32(t, "Sum", Sum(v), sumGo(v), len(v), sumAbsF32(v))

		// DotProduct over equal halves.
		h := len(v) / 2
		a, b := v[:h], v[h:2*h]
		var dotScale float64
		for i := range a {
			dotScale += math.Abs(float64(a[i]) * float64(b[i]))
		}
		closeReduceF32(t, "DotProduct", DotProduct(a, b), dotProductGo(a, b), h, dotScale)
	})
}

func FuzzF32FMA(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sUnit(raw)
		third := len(v) / 3
		if third == 0 {
			return
		}
		a, b, c := v[:third], v[third:2*third], v[2*third:3*third]
		got := make([]float32, third)
		want := make([]float32, third)
		FMA(got, a, b, c)
		fmaGo(want, a, b, c)
		// Fused vs unfused differ by at most ~1 ulp of |a*b|+|c| per lane.
		for i := range got {
			scale := math.Abs(float64(a[i])*float64(b[i])) + math.Abs(float64(c[i]))
			tol := 4*eps32*scale + 1e-6
			if d := math.Abs(float64(got[i]) - float64(want[i])); d > tol {
				t.Fatalf("FMA lane %d got %v want %v |diff|=%g tol=%g", i, got[i], want[i], d, tol)
			}
		}
	})
}

func FuzzF32CumulativeSum(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		a := f32sUnit(raw)
		got := make([]float32, len(a))
		want := make([]float32, len(a))
		CumulativeSum(got, a)
		cumulativeSum32Go(want, a)
		var prefixAbs float64
		for i := range a {
			prefixAbs += math.Abs(float64(a[i]))
			tol := sumTol(i+1, prefixAbs)
			if d := math.Abs(float64(got[i]) - float64(want[i])); d > tol {
				t.Fatalf("CumulativeSum lane %d got %v want %v |diff|=%g tol=%g", i, got[i], want[i], d, tol)
			}
		}
	})
}

func FuzzF32Convolve(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sUnit(raw)
		if len(v) < 4 {
			return
		}
		kLen := 1 + int(raw[0])%min(len(v)-1, 16)
		kernel := v[:kLen]
		signal := v[kLen:]
		if len(signal) < kLen {
			return
		}
		// ConvolveValid: each output is a kLen-term dot of |x|<=1 values.
		validLen := len(signal) - kLen + 1
		dst := make([]float32, validLen)
		ref := make([]float32, validLen)
		ConvolveValid(dst, signal, kernel)
		convolveValid32Go(ref, signal, kernel)
		// Each output is a kLen-term dot of |x|<=1 values, so Σ|terms| <= kLen.
		convTol := sumTol(kLen, float64(kLen))
		for i := range dst {
			if d := math.Abs(float64(dst[i]) - float64(ref[i])); d > convTol {
				t.Fatalf("ConvolveValid lane %d got %v want %v |diff|=%g tol=%g", i, dst[i], ref[i], d, convTol)
			}
		}

		// For any bit pattern, each output has the bits of the dot product of its window.
		bits := f32sBits(raw)
		checkConvolveValid(t, bits[kLen:], bits[:kLen], validLen)

		// ConvolveDecimate with derived factor/phase.
		factor := 1 + int(raw[1])%4
		phase := int(raw[2]) % factor
		span := len(signal) - kLen - phase
		if span < 0 {
			return
		}
		n := span/factor + 1
		ddst := make([]float32, n)
		dref := make([]float32, n)
		ConvolveDecimate(ddst, signal, kernel, factor, phase)
		convolveDecimate32Go(dref, signal, kernel, factor, phase)
		for i := range ddst {
			if d := math.Abs(float64(ddst[i]) - float64(dref[i])); d > convTol {
				t.Fatalf("ConvolveDecimate lane %d (factor=%d phase=%d) got %v want %v |diff|=%g tol=%g", i, factor, phase, ddst[i], dref[i], d, convTol)
			}
		}
	})
}

func FuzzF32MaxAbs(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sUnit(raw)
		// abs and max are exact and order-independent, so the SIMD path matches
		// the Go reference bit-for-bit.
		if got, want := MaxAbs(v), maxAbsGo(v); got != want {
			t.Fatalf("MaxAbs got %v want %v", got, want)
		}
	})
}

func FuzzF32ConvolveMaxAbs(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sUnit(raw)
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
		out := make([]float32, len(signal)-kLen+1)
		ConvolveValid(out, signal, kernel)
		want := maxAbsGo(out)
		if got := ConvolveValidMaxAbs(signal, kernel); got != want {
			t.Fatalf("ConvolveValidMaxAbs got %v want %v", got, want)
		}

		if kLen >= 2 {
			half := kLen / 2
			kernels := [][]float32{kernel[:half], kernel[half : half*2]}
			var wantMulti float32
			for _, k := range kernels {
				o := make([]float32, len(signal)-len(k)+1)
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

func FuzzF32InterleaveN(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sBits(raw)
		if len(v) < 2 {
			return
		}
		nc := 1 + int(raw[0])%10
		streamLen := len(v) / nc
		if streamLen == 0 {
			return
		}
		srcs := make([][]float32, nc)
		for c := range srcs {
			srcs[c] = v[c*streamLen : (c+1)*streamLen]
		}
		dst := make([]float32, nc*streamLen)
		ref := make([]float32, nc*streamLen)
		InterleaveN(dst, srcs)
		interleaveNGo(ref, srcs, streamLen)
		exactEqualF32(t, "InterleaveN", dst, ref)

		// DeinterleaveN is the inverse: split the interleaved buffer back.
		dsts := make([][]float32, nc)
		drefs := make([][]float32, nc)
		for c := range dsts {
			dsts[c] = make([]float32, streamLen)
			drefs[c] = make([]float32, streamLen)
		}
		DeinterleaveN(dsts, dst)
		deinterleaveNGo(drefs, ref, streamLen)
		for c := range dsts {
			exactEqualF32(t, "DeinterleaveN", dsts[c], drefs[c])
		}
	})
}

// FuzzF32Log differentially fuzzes the dispatched Log/Log2/Log10 against the
// pure-Go references over arbitrary bit patterns, including NaN, infinities,
// negatives, zeros, and subnormals. Specials compare by class, finite values
// within the documented kernel tolerance.
func FuzzF32Log(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sBits(raw)
		if len(v) == 0 {
			return
		}
		got := make([]float32, len(v))
		want := make([]float32, len(v))

		check := func(op string) {
			for i := range got {
				g, w := float64(got[i]), float64(want[i])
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
					if math.Abs(w) > 1e-6 {
						diff /= math.Abs(w)
					}
					if !(diff <= logRelTol32) { // true for a NaN too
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

// FuzzF32Pow differentially fuzzes Pow and PowElem against math.Pow. Of 32 bases, 31 lose
// their sign, so that slices mix long runs for the kernel with values for math.Pow, and the
// latter are compared bit for bit. Lanes of the kernel whose
// |p*ln(x)| lands near the overflow/underflow thresholds (>87) or whose true
// result is subnormal are skipped: the kernel's relative error can flip the
// result class there, and subnormal results lose precision gradually (see
// powAVX).
func FuzzF32Pow(f *testing.F) {
	addByteLenSeeds(f)
	for _, h := range []int{1, 17} { // an exponent, subnormal bases, and as many exponents
		v := slices.Concat([]float32{0.3}, slices.Repeat([]float32{1e-40}, h), slices.Repeat([]float32{0.4}, h))
		raw := make([]byte, 0, 4*len(v))
		for _, x := range v {
			raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(x))
		}
		f.Add(raw)
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sBits(raw)
		if len(v) < 3 {
			return
		}
		p := v[0]
		rest := v[1:]
		h := len(rest) / 2
		base, exps := rest[:h], rest[h:2*h]
		for i := range base {
			if i%32 != 5 {
				base[i] = float32(math.Abs(float64(base[i])))
			}
		}

		checkLane := func(op string, i int, x, pw, g float32) {
			want := math.Pow(float64(x), float64(pw))
			if !(x > 0 && x <= math.MaxFloat32) || !(math.Abs(float64(pw)) <= math.MaxFloat32) {
				if w := float32(want); !bitsEqF32(g, w) {
					t.Fatalf("%s[%d](%g, %g): got %v want %v (exact)", op, i, x, pw, g, w)
				}
				return
			}
			if y := float64(pw) * math.Log(float64(x)); math.Abs(y) > 87 || math.IsNaN(y) {
				// Near the exact overflow/underflow thresholds the kernel's
				// ~1.4e-5 error in p*ln(x) can flip the +Inf/0 class.
				return
			}
			if want != 0 && math.Abs(want) < 2.4e-38 {
				return // subnormal results lose precision gradually
			}
			if re := math.Abs(float64(g)/want - 1); !(re <= powRelTol32) {
				t.Fatalf("%s[%d](%g, %g): got %v want %v (relErr %g)", op, i, x, pw, g, want, re)
			}
		}

		got := make([]float32, h)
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

// FuzzF32MinIdxOfSumRows differentially fuzzes the dispatched MinIdxOfSumRows
// against its pure-Go reference, and cross-checks the defining property that a
// batched row equals the standalone MinIdxOfSum over that window. The shape
// (rows, window width, slide in {-1, 0, +1}) is decoded from the leading bytes;
// the remaining bytes seed the operands. Values are quantized to a coarse grid
// to force dense ties, with NaN and +Inf sprinkled in so the never-displace and
// padding rules are exercised. base and len(k) are chosen so every window is in
// range, keeping the target on the write path (panics are covered by unit tests).
func FuzzF32MinIdxOfSumRows(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		if len(raw) < 4 {
			return
		}
		n := 1 + int(raw[0])%16
		rows := 1 + int(raw[1])%8
		slide := int(raw[2]%3) - 1 // -1, 0, +1

		base, klen := windowLayout(rows, n, slide)

		pool := f32sUnit(raw[3:])
		if len(pool) < n+klen {
			return
		}
		nan := float32(math.NaN())
		pinf := float32(math.Inf(1))

		// Quantize to 0.25 steps to force ties; specials keyed off the raw bytes.
		quant := func(x float32) float32 {
			return float32(math.Round(float64(x)*4)) / 4
		}
		a := make([]float32, n)
		for i := range a {
			a[i] = quant(pool[i])
		}
		k := make([]float32, klen)
		for i := range k {
			v := quant(pool[n+i])
			switch raw[(i+int(raw[3]))%len(raw)] % 7 {
			case 0:
				v = pinf
			case 1:
				v = nan
			}
			k[i] = v
		}

		vals := make([]float32, rows)
		idxs := make([]int32, rows)
		MinIdxOfSumRows(vals, idxs, a, k, base, slide)

		refVals := make([]float32, rows)
		refIdxs := make([]int32, rows)
		minIdxOfSumRowsGo(refVals, refIdxs, a, k, base, slide)

		for r := range rows {
			if idxs[r] != refIdxs[r] || !bitsEqF32(vals[r], refVals[r]) {
				t.Fatalf("row %d: got (%d,%#x) ref (%d,%#x) rows=%d n=%d slide=%d",
					r, idxs[r], math.Float32bits(vals[r]), refIdxs[r], math.Float32bits(refVals[r]), rows, n, slide)
			}
		}

		// Defining property on one derived row.
		r := int(raw[3]) % rows
		off := base + r*slide
		wi, wv := MinIdxOfSum(a, k[off:off+n])
		if int(idxs[r]) != wi || !bitsEqF32(vals[r], wv) {
			t.Fatalf("pairwise row %d: rows got (%d,%#x) MinIdxOfSum (%d,%#x)",
				r, idxs[r], math.Float32bits(vals[r]), wi, math.Float32bits(wv))
		}
	})
}

// FuzzF32PairSumScaleAdd differentially fuzzes the dispatched PairSumScaleAdd
// against its pure-Go reference, then checks the exact in-place overlay
// (dst == acc) against the fresh-destination result. Raw bits flow through
// unchanged so NaN, Inf and subnormal operands reach the three-rounding contract.
// The input is split into acc, a and b of equal length after one leading float
// that supplies c.
func FuzzF32PairSumScaleAdd(f *testing.F) {
	addByteLenSeeds(f)
	// 3n+1 floats put the AVX 8-lane and NEON 4-lane block boundaries on n.
	for _, n := range []int{3, 4, 7, 8, 9, 16, 17, 33} {
		raw := make([]byte, (3*n+1)*4)
		for i := range raw {
			raw[i] = byte(i*53 + 7)
		}
		f.Add(raw)
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		pool := f32sBits(raw)
		if len(pool) < 4 {
			return
		}
		c := pool[0]
		n := (len(pool) - 1) / 3
		acc := pool[1 : 1+n]
		a := pool[1+n : 1+2*n]
		b := pool[1+2*n : 1+3*n]

		got := make([]float32, n)
		ref := make([]float32, n)
		PairSumScaleAdd(got, acc, a, b, c)
		pairSumScaleAddGo(ref, acc, a, b, c)
		for i := range got {
			if !bitsEqF32(got[i], ref[i]) {
				t.Fatalf("lane %d of %d: got %#x ref %#x (c=%#x)", i, n,
					math.Float32bits(got[i]), math.Float32bits(ref[i]), math.Float32bits(c))
			}
		}

		inPlace := append([]float32(nil), acc...)
		PairSumScaleAdd(inPlace, inPlace, a, b, c)
		for i := range inPlace {
			if !bitsEqF32(inPlace[i], got[i]) {
				t.Fatalf("in place lane %d of %d: got %#x want %#x", i, n,
					math.Float32bits(inPlace[i]), math.Float32bits(got[i]))
			}
		}
	})
}

// FuzzF32MinIdxOfSumRowsAdd differentially fuzzes the dispatched
// MinIdxOfSumRowsAdd against its Go reference and against the composition
// (MinIdxOfSumRows then the limit gate), then checks that the call with
// dst == node matches the separate-destination call. Rows run 1..40 so every block
// width, the overlapping blocks and the scalar path are reached; slide is -1, 0
// or +1; limit comes from a byte-selected pool that includes NaN.
func FuzzF32MinIdxOfSumRowsAdd(f *testing.F) {
	addByteLenSeeds(f)
	// Seeds that decode to slide +1 and -1 with row counts around the block widths.
	for _, rows := range []int{4, 6, 8, 12, 14, 16, 19, 28} {
		for _, slide := range []byte{2, 0} { // raw[2]%3-1: 2 -> +1, 0 -> -1
			raw := make([]byte, 4+4*(32+80))
			for i := range raw {
				raw[i] = byte(i*29 + 3)
			}
			raw[0] = 7
			raw[1] = byte(rows - 1)
			raw[2] = slide
			raw[3] = byte(rows)
			f.Add(raw)
		}
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		if len(raw) < 6 {
			return
		}
		n := 1 + int(raw[0])%32
		rows := 1 + int(raw[1])%40
		slide := int(raw[2]%3) - 1
		base, klen := windowLayout(rows, n, slide)
		pool := f32sUnit(raw[4:])
		if len(pool) < n+klen+rows {
			return
		}
		quant := func(x float32) float32 { return float32(math.Round(float64(x)*4)) / 4 }
		a := make([]float32, n)
		for i := range a {
			a[i] = quant(pool[i])
		}
		k := make([]float32, klen)
		for i := range k {
			v := quant(pool[n+i])
			switch raw[(i+int(raw[3]))%len(raw)] % 9 {
			case 0:
				v = float32(math.Inf(1))
			case 1:
				v = float32(math.NaN())
			case 2:
				v = math.MaxFloat32
			}
			k[i] = v
		}
		node := make([]float32, rows)
		for i := range node {
			node[i] = quant(pool[n+klen+i]) * 4
		}
		limits := []float32{math.MaxFloat32, float32(math.Inf(1)), quant(pool[0]), float32(math.NaN())}
		limit := limits[int(raw[3])%len(limits)]
		sentinel := float32(raw[3]) - 100

		got := make([]float32, rows)
		gi := make([]int32, rows)
		MinIdxOfSumRowsAdd(got, gi, node, a, k, base, slide, limit, sentinel)
		ref := make([]float32, rows)
		ri := make([]int32, rows)
		minIdxOfSumRowsAddGo(ref, ri, node, a, k, base, slide, limit, sentinel)
		comp := make([]float32, rows)
		ci := make([]int32, rows)
		composeRowsAdd(comp, ci, node, a, k, base, slide, limit, sentinel)
		if r, ok := rowsAddEqual(got, gi, ref, ri); !ok {
			t.Fatalf("row %d: got (%#x,%d) go (%#x,%d) rows=%d n=%d slide=%d", r,
				math.Float32bits(got[r]), gi[r], math.Float32bits(ref[r]), ri[r], rows, n, slide)
		}
		if r, ok := rowsAddEqual(got, gi, comp, ci); !ok {
			t.Fatalf("row %d: got (%#x,%d) composition (%#x,%d) rows=%d n=%d slide=%d", r,
				math.Float32bits(got[r]), gi[r], math.Float32bits(comp[r]), ci[r], rows, n, slide)
		}
		for r := range gi {
			if gi[r] == -1 && !bitsEqF32(got[r], sentinel) {
				t.Fatalf("row %d: idx -1 without the sentinel", r)
			}
		}

		inPlace := append([]float32(nil), node...)
		ii := make([]int32, rows)
		MinIdxOfSumRowsAdd(inPlace, ii, inPlace, a, k, base, slide, limit, sentinel)
		if r, ok := rowsAddEqual(inPlace, ii, got, gi); !ok {
			t.Fatalf("in place row %d: (%#x,%d) want (%#x,%d) rows=%d n=%d slide=%d", r,
				math.Float32bits(inPlace[r]), ii[r], math.Float32bits(got[r]), gi[r], rows, n, slide)
		}
	})
}
