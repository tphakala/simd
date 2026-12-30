package f32

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"testing"
)

// affineRef is the scalar reference for Affine: dst[i] = alpha*a[i] + beta with a
// separate multiply and add (two roundings), matching the pure-Go fallback and the
// split-rounding kernels.
func affineRef(dst, a []float32, alpha, beta float32) {
	for i := range dst {
		// float32() rounds the product before the add so the arm64 backend cannot
		// contract this into a single FMADD (see affineGo).
		dst[i] = float32(a[i]*alpha) + beta
	}
}

// TestAffine checks Affine against two bit-exact references on every dispatch
// tier. Affine is split-rounding (multiply then add, two roundings), so it must
// be bit-identical to (1) Scale then AddScalar, the pair it fuses, and (2) the
// scalar affineRef. No tolerance: any bit difference is a bug.
func TestAffine(t *testing.T) {
	params := []struct{ alpha, beta float32 }{
		{10, -1.5}, {0.5, 2}, {-2, 0.25}, {1, 0}, {0, 3.5},
	}
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, n := range []int{0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 64, 127, 255, 1000} {
			src := make([]float32, n)
			for i := range src {
				src[i] = genF32(i)
			}
			for _, p := range params {
				got := make([]float32, n)
				Affine(got, src, p.alpha, p.beta)

				// (1) bit-identical to Scale then AddScalar (the pair it fuses).
				wantSA := append([]float32(nil), src...)
				Scale(wantSA, wantSA, p.alpha)
				AddScalar(wantSA, wantSA, p.beta)
				for i := range got {
					if math.Float32bits(got[i]) != math.Float32bits(wantSA[i]) {
						t.Fatalf("Affine vs Scale+AddScalar n=%d a=%v b=%v lane %d: got %v want %v",
							n, p.alpha, p.beta, i, got[i], wantSA[i])
					}
				}

				// (2) bit-identical to the scalar reference.
				wantRef := make([]float32, n)
				affineRef(wantRef, src, p.alpha, p.beta)
				for i := range got {
					if math.Float32bits(got[i]) != math.Float32bits(wantRef[i]) {
						t.Fatalf("Affine vs affineRef n=%d a=%v b=%v lane %d: got %v want %v",
							n, p.alpha, p.beta, i, got[i], wantRef[i])
					}
				}
			}
		}
	})
}

// TestAffineInPlace checks the documented in-place overlay (dst may alias src).
func TestAffineInPlace(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, n := range []int{1, 4, 7, 16, 31, 128} {
			src := make([]float32, n)
			for i := range src {
				src[i] = genF32(i)
			}
			want := make([]float32, n)
			affineRef(want, src, 3, -0.5)
			got := append([]float32(nil), src...)
			Affine(got, got, 3, -0.5)
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("Affine in-place n=%d lane %d: got %v want %v", n, i, got[i], want[i])
				}
			}
		}
	})
}

// TestAffineEdgeCases covers empty and mismatched-length inputs.
func TestAffineEdgeCases(t *testing.T) {
	Affine(nil, nil, 2, 1)
	Affine([]float32{}, []float32{}, 2, 1)

	// Mismatched lengths clamp to the shortest; trailing dst is untouched.
	dst := []float32{10, 20, 30, 40}
	src := []float32{2, 3}
	Affine(dst, src, 10, 1) // n = min(4,2) = 2
	want := []float32{2*10 + 1, 3*10 + 1, 30, 40}
	assertFloat32SlicesEqual(t, want, dst, "Affine mismatched lengths")
}

// TestAffineAllocFree asserts the separate-destination path allocates nothing on
// every dispatch tier.
func TestAffineAllocFree(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		dst := make([]float32, 1000)
		src := make([]float32, 1000)
		for i := range src {
			src[i] = genF32(i)
		}
		if got := testing.AllocsPerRun(10, func() { Affine(dst, src, 1.5, 0.25) }); got != 0 {
			t.Errorf("Affine allocated %v times per run, want 0", got)
		}
	})
}

// log10FlooredRef is the scalar reference: log10 of the input floored at floor (an
// exact lower clamp), matching Clamp(dst,src,floor,+Inf) then Log10.
func log10FlooredRef(src []float32, floor float32) []float32 {
	out := make([]float32, len(src))
	for i, v := range src {
		if v < floor {
			v = floor
		}
		out[i] = float32(math.Log10(float64(v)))
	}
	return out
}

// TestLog10Floored checks Log10Floored on every dispatch tier. It is defined as
// Clamp(dst,src,floor,+Inf) then Log10, so (1) it must be bit-identical to that
// explicit composition, and (2) it must match the scalar log10(max(src,floor))
// reference within the Log10 kernel's relative tolerance. Inputs include zeros and
// negatives, which the floor maps to a finite log10(floor).
func TestLog10Floored(t *testing.T) {
	const floor = 1e-4
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, n := range []int{0, 1, 3, 4, 7, 8, 15, 16, 31, 63, 255, 1023} {
			src := make([]float32, n)
			for i := range src {
				switch i % 5 {
				case 0:
					src[i] = 0 // exercise the floor: log10(0) would be -Inf
				case 1:
					src[i] = -genF32Pos(i) // negative: floored to a finite result
				default:
					src[i] = genF32Pos(i)
				}
			}

			got := make([]float32, n)
			Log10Floored(got, src, floor)

			// (1) bit-identical to the explicit Clamp-then-Log10 composition.
			comp := make([]float32, n)
			Clamp(comp, src, floor, float32(math.Inf(1)))
			Log10(comp, comp)
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(comp[i]) {
					t.Fatalf("Log10Floored vs Clamp+Log10 n=%d lane %d: got %v want %v", n, i, got[i], comp[i])
				}
			}

			// (2) parity with the scalar reference within tolerance, every result finite.
			ref := log10FlooredRef(src, floor)
			for i := range got {
				if math.IsInf(float64(got[i]), 0) || math.IsNaN(float64(got[i])) {
					t.Fatalf("Log10Floored n=%d lane %d not finite: got %v (src %v)", n, i, got[i], src[i])
				}
				if re := relErrF32(got[i], ref[i]); re > logRelTol32 {
					t.Fatalf("Log10Floored n=%d lane %d: got %v want %v relerr %g > %g",
						n, i, got[i], ref[i], re, logRelTol32)
				}
			}
		}
	})
}

// TestLog10FlooredInPlace checks the documented in-place overlay (dst may alias src).
func TestLog10FlooredInPlace(t *testing.T) {
	const floor = 1e-3
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, n := range []int{1, 4, 7, 16, 63} {
			src := make([]float32, n)
			for i := range src {
				if i%3 == 0 {
					src[i] = 0
				} else {
					src[i] = genF32Pos(i)
				}
			}
			want := make([]float32, n)
			Log10Floored(want, src, floor)
			got := append([]float32(nil), src...)
			Log10Floored(got, got, floor)
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("Log10Floored in-place n=%d lane %d: got %v want %v", n, i, got[i], want[i])
				}
			}
		}
	})
}

// TestLog10FlooredEdgeCases covers empty and mismatched-length inputs and the
// finite-result guarantee for a zero input.
func TestLog10FlooredEdgeCases(t *testing.T) {
	Log10Floored(nil, nil, 1e-3)
	Log10Floored([]float32{}, []float32{}, 1e-3)

	dst := []float32{5, 6, 7, 8}
	src := []float32{0, 100}     // 0 -> floor, 100 -> log10(100) = 2
	Log10Floored(dst, src, 1e-2) // n = min(4,2) = 2
	if dst[2] != 7 || dst[3] != 8 {
		t.Fatalf("Log10Floored overran: tail = %v %v, want 7 8", dst[2], dst[3])
	}
	if math.IsInf(float64(dst[0]), 0) || math.IsNaN(float64(dst[0])) {
		t.Fatalf("Log10Floored(0) not finite: %v", dst[0])
	}
	if d := math.Abs(float64(dst[1]) - 2); d > 1e-5 {
		t.Fatalf("Log10Floored(100) = %v, want ~2", dst[1])
	}
}

// TestLog10FlooredAllocFree asserts zero allocations of Log10Floored and Log10FlooredAffine on
// every tier.
func TestLog10FlooredAllocFree(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		dst := make([]float32, 1000)
		src := make([]float32, 1000)
		for i := range src {
			src[i] = genF32Pos(i)
		}
		if got := testing.AllocsPerRun(10, func() { Log10Floored(dst, src, 1e-4) }); got != 0 {
			t.Errorf("Log10Floored allocated %v times per run, want 0", got)
		}
		// 1000 leaves a tail behind the blocks of 16, which has a buffer of its own.
		if got := testing.AllocsPerRun(10, func() { Log10FlooredAffine(dst, src, 1e-4, 10, 0) }); got != 0 {
			t.Errorf("Log10FlooredAffine allocated %v times per run, want 0", got)
		}
	})
}

func BenchmarkAffine_1000(b *testing.B) {
	src := make([]float32, 1000)
	dst := make([]float32, 1000)
	for i := range src {
		src[i] = genF32(i)
	}
	b.SetBytes(1000 * 4 * 2) // read src, write dst
	for b.Loop() {
		Affine(dst, src, 10, -1.5)
	}
}

// log10FlooredBenchSizes covers one mel frame (128), STFT frames at nfft
// 512/1024/2048 (257, 513, 1025; ragged, so they reach every kernel tail), about
// one second of frames (48222) and a larger spectrogram (524800); the last two
// are where cache residency starts to matter.
var log10FlooredBenchSizes = []int{128, 257, 513, 1025, 48222, 524800}

// log10FlooredBenchFloor is a -100 dB power floor. The inputs are all positive
// and above it, so every variant takes the same path through the log kernel and
// the three variants differ only in the work they are meant to compare.
const log10FlooredBenchFloor = 1e-10

// BenchmarkLog10Floored compares Log10Floored with the explicit two-pass
// composition (ClampLog10, listed first so it is the benchstat base) and with
// Log10 alone. A fused single-pass kernel does more work than Log10 alone, so
// 1 - Log10/ClampLog10 is the ceiling on its win (#301). Read it with
// `benchstat -col /op`.
func BenchmarkLog10Floored(b *testing.B) {
	inf := float32(math.Inf(1))
	variants := []struct {
		name string
		fn   func(dst, src []float32)
	}{
		{"ClampLog10", func(dst, src []float32) {
			Clamp(dst, src, log10FlooredBenchFloor, inf)
			Log10(dst, dst)
		}},
		{"Log10Floored", func(dst, src []float32) { Log10Floored(dst, src, log10FlooredBenchFloor) }},
		{"Log10", Log10},
	}
	for _, n := range log10FlooredBenchSizes {
		src := make([]float32, n)
		dst := make([]float32, n)
		for i := range src {
			src[i] = genF32Pos(i)
		}
		for _, v := range variants {
			b.Run(fmt.Sprintf("n=%d/op=%s", n, v.name), func(b *testing.B) {
				b.SetBytes(int64(n) * 4 * 2) // read src, write dst
				for b.Loop() {
					v.fn(dst, src)
				}
			})
		}
	}
}

// FuzzF32Affine differentially fuzzes Affine against Scale then AddScalar over
// arbitrary bit patterns (NaN, Inf, subnormals included). Both perform the same
// two roundings, so the result must be bit-identical on every dispatch tier; a
// kernel that fused into an FMADD would diverge here.
func FuzzF32Affine(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sBits(raw)
		if len(v) < 3 {
			return
		}
		alpha, beta := v[0], v[1]
		src := v[2:]
		got := make([]float32, len(src))
		Affine(got, src, alpha, beta)
		want := append([]float32(nil), src...)
		Scale(want, want, alpha)
		AddScalar(want, want, beta)
		exactEqualF32(t, "Affine", got, want)
	})
}

// FuzzF32Log10Floored fuzzes Log10Floored against its defining composition (Clamp
// to the floor, then Log10) for bit-identity on every tier, and checks the
// finite-result guarantee: a positive finite floor maps every finite input to a
// finite log10.
func FuzzF32Log10Floored(f *testing.F) {
	addByteLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sBits(raw)
		if len(v) < 2 {
			return
		}
		floor := v[0]
		src := v[1:]
		got := make([]float32, len(src))
		Log10Floored(got, src, floor)
		want := make([]float32, len(src))
		Clamp(want, src, floor, float32(math.Inf(1)))
		Log10(want, want)
		exactEqualF32(t, "Log10Floored", got, want)
		// Finite-result guarantee: for a positive finite floor, every finite input
		// yields a finite result (a zero/negative/tiny input is lifted to floor).
		if floor > 0 && !math.IsInf(float64(floor), 0) {
			for i, g := range got {
				s := float64(src[i])
				if math.IsNaN(s) || math.IsInf(s, 0) {
					continue // out-of-domain input; the guarantee does not apply
				}
				if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) {
					t.Fatalf("Log10Floored(finite src=%v, floor=%v) not finite: %v", src[i], floor, g)
				}
			}
		}
	})
}

// BenchmarkLog10FlooredAffine compares Log10FlooredAffine with the passes it replaces.
func BenchmarkLog10FlooredAffine(b *testing.B) {
	variants := []struct {
		name string
		fn   func(dst, src []float32)
	}{
		{"Log10FlooredThenAffine", func(dst, src []float32) {
			Log10Floored(dst, src, log10FlooredBenchFloor)
			Affine(dst, dst, 10, -20)
		}},
		{"Log10FlooredAffine", func(dst, src []float32) { Log10FlooredAffine(dst, src, log10FlooredBenchFloor, 10, -20) }},
	}
	for _, n := range []int{16, 257, 1025} {
		src := make([]float32, n)
		dst := make([]float32, n)
		for i := range src {
			src[i] = genF32Pos(i)
		}
		for _, v := range variants {
			b.Run(fmt.Sprintf("n=%d/op=%s", n, v.name), func(b *testing.B) {
				b.SetBytes(int64(n) * 4 * 2) // read src, write dst
				for b.Loop() {
					v.fn(dst, src)
				}
			})
		}
	}
}

// TestLog10FlooredAffine checks every tier against the definition in float64. The error is at most
// logRelTol32 of |alpha*log10(x)| + |beta|, whether the two cancel or not. A NaN in src gives a NaN,
// and a NaN floor counts as no floor.
func TestLog10FlooredAffine(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	special := []float32{0, -5, -inf, inf, nan, 0x1p-149, 0x1p-126, 1, 0.99999994, 1.0000001, math.MaxFloat32}
	src := make([]float32, 53) // three blocks of 16 and a tail
	for i := range src {       // out of order, so that the special values do not replace one connected range
		src[i] = float32(math.Pow(10, float64(i*31%53-26)*1.4))
	}
	for _, at := range []int{0, 27, 48} { // so that +Inf and NaN lie in both halves of a block and in the tail
		copy(src[at:], special)
	}
	dst := make([]float32, len(src))
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, floor := range []float32{1e-10, 0x1p-126, 1, math.MaxFloat32, 0, -3, 1e-41, inf, -inf, nan} {
			for _, alpha := range []float32{10, -3.3, 0, 1e-40, 1e37, 3e38, -3e38, inf, nan} {
				for _, beta := range []float32{0, -20, -3e38, inf} {
					Log10FlooredAffine(dst, src, floor, alpha, beta)
					for i, x := range src {
						checkLog10FlooredAffine(t, dst[i], x, floor, alpha, beta)
					}
				}
			}
		}
	})
}

// checkLog10FlooredAffine compares one result with the definition. It skips a result close to the
// largest float32.
func checkLog10FlooredAffine(t *testing.T, got, x, floor, alpha, beta float32) {
	t.Helper()
	v := x
	if v < floor {
		v = floor
	}
	p := float64(alpha) * math.Log10(float64(v))
	want := p + float64(beta)
	size := math.Abs(p) + math.Abs(float64(beta))
	var ok bool
	switch {
	case math.IsNaN(want):
		ok = math.IsNaN(float64(got))
	case math.Abs(want) > 1.001*math.MaxFloat32:
		ok = math.IsInf(float64(got), 0) && (got > 0) == (want > 0)
	case math.Abs(want) > 0.999*math.MaxFloat32:
		ok = true
	default:
		ok = math.Abs(float64(got)-want) <= logRelTol32*size+0x1p-149
	}
	if !ok {
		t.Fatalf("Log10FlooredAffine(%v, floor %v, alpha %v, beta %v) = %v, want %v", x, floor, alpha, beta, got, want)
	}
}

// TestLog10FlooredAffineLengths covers an empty slice and slices of different lengths. The shorter
// dst is a view of a longer slice, where a write behind it would not panic.
func TestLog10FlooredAffineLengths(t *testing.T) {
	Log10FlooredAffine(nil, nil, 1e-3, 10, 0)
	want := append(slices.Repeat([]float32{-29}, 18), 7, 7)
	for _, l := range []struct{ dst, src int }{{20, 18}, {18, 20}} {
		dst := slices.Repeat([]float32{7}, 20)
		Log10FlooredAffine(dst[:l.dst], make([]float32, l.src), 1e-3, 10, 1)
		for i := range dst {
			if !(relErrF32(dst[i], want[i]) <= logRelTol32) { // fails on NaN too
				t.Fatalf("dst %d src %d: element %d = %v, want %v", l.dst, l.src, i, dst[i], want[i])
			}
		}
	}
}

// FuzzF32Log10FlooredAffine compares arbitrary bit patterns with the definition. The seeds of its
// own have a usual floor, alpha and beta, because beta hides the logarithm in the others.
func FuzzF32Log10FlooredAffine(f *testing.F) {
	addByteLenSeeds(f)
	for _, n := range []int{1, 16, 39} {
		v := []float32{1e-10, 10, -20}
		for i := range n {
			v = append(v, genF32Pos(i))
		}
		raw := []byte{}
		for _, x := range v {
			raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(x))
		}
		f.Add(raw)
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := f32sBits(raw)
		if len(v) < 4 {
			return
		}
		src := v[3:]
		dst := make([]float32, len(src))
		Log10FlooredAffine(dst, src, v[0], v[1], v[2])
		for i, x := range src {
			checkLog10FlooredAffine(t, dst[i], x, v[0], v[1], v[2])
		}
	})
}
