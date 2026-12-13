//go:build amd64

package f64

import (
	"reflect"
	"testing"

	"github.com/tphakala/simd/cpu"
)

func samePointer(a, b any) bool {
	return reflect.ValueOf(a).Pointer() == reflect.ValueOf(b).Pointer()
}

// Tests for init functions to ensure they properly configure function pointers
// These tests are AMD64-specific because they test x86 SIMD initialization paths.

func TestInitGo(t *testing.T) {
	t.Cleanup(bindHostTier)

	butterflyStageTier = -1 // no tier uses it: the check sees only this init function
	minSIMDElements = -1    // likewise
	initGo()

	if minSIMDElements != minAVXElements {
		t.Errorf("initGo: minSIMDElements = %d, want %d", minSIMDElements, minAVXElements)
	}

	if butterflyStageTier != stageTierGo {
		t.Errorf("InitGo: butterflyStageTier = %d, want stageTierGo", butterflyStageTier)
	}

	a := []float64{1, 2, 3, 4}
	b := []float64{4, 3, 2, 1}

	got := dotProductImpl(a, b)
	want := float64(20) // 1*4 + 2*3 + 3*2 + 4*1 = 20
	if got != want {
		t.Errorf("After initGo, dotProduct = %v, want %v", got, want)
	}
	if roundImpl == nil {
		t.Error("initGo: roundImpl is nil")
	}
}

func TestInitSSE2(t *testing.T) {
	t.Cleanup(bindHostTier)

	butterflyStageTier = -1 // no tier uses it: the check sees only this init function
	minSIMDElements = -1    // likewise
	initSSE2()

	if minSIMDElements != minAVXElements {
		t.Errorf("initSSE2: minSIMDElements = %d, want %d", minSIMDElements, minAVXElements)
	}

	if butterflyStageTier != stageTierSSE2 {
		t.Errorf("InitSSE2: butterflyStageTier = %d, want stageTierSSE2", butterflyStageTier)
	}

	a := []float64{1, 2, 3, 4}
	b := []float64{4, 3, 2, 1}

	got := dotProductImpl(a, b)
	want := float64(20)
	if got != want {
		t.Errorf("After initSSE2, dotProduct = %v, want %v", got, want)
	}
	if roundImpl == nil {
		t.Error("initSSE2: roundImpl is nil")
	}
}

func TestInitAVX(t *testing.T) {
	if !cpu.X86.AVX || !cpu.X86.FMA {
		t.Skip("AVX+FMA not supported on this CPU")
	}

	t.Cleanup(bindHostTier)

	butterflyStageTier = -1 // no tier uses it: the check sees only this init function
	minSIMDElements = -1    // likewise
	initAVX()

	if minSIMDElements != minAVXElements {
		t.Errorf("initAVX: minSIMDElements = %d, want %d", minSIMDElements, minAVXElements)
	}

	if butterflyStageTier != stageTierAVX {
		t.Errorf("initAVX: butterflyStageTier = %d, want stageTierAVX", butterflyStageTier)
	}
}

func TestInitAVX512(t *testing.T) {
	if !cpu.X86.AVX512F || !cpu.X86.AVX512VL {
		t.Skip("AVX-512 not supported on this CPU")
	}

	t.Cleanup(bindHostTier)

	butterflyStageTier = -1 // no tier uses it: the check sees only this init function
	minSIMDElements = -1    // likewise
	initAVX512()

	if butterflyStageTier != stageTierAVX {
		t.Errorf("initAVX512: butterflyStageTier = %d, want stageTierAVX", butterflyStageTier)
	}

	a := []float64{1, 2, 3, 4}
	b := []float64{4, 3, 2, 1}

	got := dotProductImpl(a, b)
	want := float64(20)
	if got != want {
		t.Errorf("After initAVX512, dotProduct = %v, want %v", got, want)
	}

	if minSIMDElements != minAVX512Elements {
		t.Errorf("initAVX512 didn't set minSIMDElements correctly")
	}
	if !samePointer(roundImpl, roundAVX) {
		t.Error("initAVX512: roundImpl should route to roundAVX")
	}
}

func TestInitAVXNoFMA(t *testing.T) {
	// initAVXNoFMA assigns AVX kernels (e.g. addAVX) to the global impl pointers.
	// Skip on CPUs without AVX so calling addImpl after init can't SIGILL.
	if !cpu.X86.AVX {
		t.Skip("AVX not supported on this CPU")
	}

	t.Cleanup(bindHostTier)

	butterflyStageTier = -1 // no tier uses it: the check sees only this init function
	minSIMDElements = -1    // likewise
	initAVXNoFMA()

	if butterflyStageTier != stageTierAVX {
		t.Errorf("initAVXNoFMA: butterflyStageTier = %d, want stageTierAVX", butterflyStageTier)
	}

	// FMA-free AVX kernels stay on AVX paths.
	for _, c := range []struct {
		name string
		got  any
		want any
	}{
		{"addImpl", addImpl, addAVX},
		{"subImpl", subImpl, subAVX},
		{"mulImpl", mulImpl, mulAVX},
		{"divImpl", divImpl, divAVX},
		{"scaleImpl", scaleImpl, scaleAVX},
		{"addScalarImpl", addScalarImpl, addScalarAVX},
		{"sumImpl", sumImpl, sumAVX},
		{"minImpl", minImpl, minAVX},
		{"maxImpl", maxImpl, maxAVX},
		{"absImpl", absImpl, absAVX},
		{"negImpl", negImpl, negAVX},
		{"sqrtImpl", sqrtImpl, sqrtAVX},
		{"reciprocalImpl", reciprocalImpl, reciprocalAVX},
		{"roundImpl", roundImpl, roundAVX},
		{"clampImpl", clampImpl, clampAVX},
		{"interleave2Impl", interleave2Impl, interleave2AVX},
		{"deinterleave2Impl", deinterleave2Impl, deinterleave2AVX},
	} {
		if !samePointer(c.got, c.want) {
			t.Errorf("initAVXNoFMA: %s not routed to AVX kernel", c.name)
		}
	}

	// FMA-dependent kernels fall back to SSE2/scalar variants.
	for _, c := range []struct {
		name string
		got  any
		want any
	}{
		{"dotProductImpl", dotProductImpl, dotProductSSE2},
		{"fmaImpl", fmaImpl, fmaSSE2},
		{"varianceImpl", varianceImpl, varianceSSE2},
		{"euclideanDistanceImpl", euclideanDistanceImpl, euclideanDistanceSSE2},
		{"addScaledImpl", addScaledImpl, addScaledSSE2},
		{"convolveValidMaxAbsImpl", convolveValidMaxAbsImpl, convolveValidMaxAbsSSE2},
	} {
		if !samePointer(c.got, c.want) {
			t.Errorf("initAVXNoFMA: %s should fall back to SSE2 (FMA-free)", c.name)
		}
	}

	if minSIMDElements != minAVXElements {
		t.Errorf("initAVXNoFMA: minSIMDElements = %d, want %d", minSIMDElements, minAVXElements)
	}

	// Sanity check the kernels still produce correct values.
	a := []float64{1, 2, 3, 4}
	b := []float64{4, 3, 2, 1}
	if got := dotProductImpl(a, b); got != 20 {
		t.Errorf("dotProductImpl(a,b) = %v, want 20", got)
	}
	dst := make([]float64, len(a))
	addImpl(dst, a, b)
	for i, want := range []float64{5, 5, 5, 5} {
		if dst[i] != want {
			t.Errorf("addImpl[%d] = %v, want %v", i, dst[i], want)
		}
	}
}
