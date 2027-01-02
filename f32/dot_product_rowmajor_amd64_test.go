//go:build amd64

package f32

import (
	"slices"
	"testing"
)

func TestDotProductRowMajorAMD64ThresholdPredicates(t *testing.T) {
	// The SIMD-vs-fallback gate is monotone in (rows, dims): small shapes use
	// the batched kernel, and shapes fall back once they cross a dim/row size.
	// Boundaries: dims < 768 always SIMD; 768 <= dims < 2048 needs rows < 256;
	// dims >= 2048 needs rows < 64. Plus rows >= 4, dims >= 1, queryLen >= dims,
	// and (for strided) stride > 0.
	indexedEnabled := []struct {
		rows int
		dims int
	}{
		{4, 1}, {4, 64}, {256, 64}, {4, 128}, {256, 128}, {64, 768}, {255, 768}, {32, 2048}, {63, 2048},
	}
	for _, tc := range indexedEnabled {
		if !batchDotIndexedSIMDEligible(tc.rows, tc.dims, tc.dims) {
			t.Fatalf("indexed rows=%d dims=%d unexpectedly gated", tc.rows, tc.dims)
		}
	}

	indexedGated := []struct {
		rows int
		dims int
	}{
		{1, 64}, {4, 0}, {256, 768}, {64, 2048}, {256, 2048},
	}
	for _, tc := range indexedGated {
		if batchDotIndexedSIMDEligible(tc.rows, tc.dims, tc.dims) {
			t.Fatalf("indexed rows=%d dims=%d unexpectedly enabled", tc.rows, tc.dims)
		}
	}
	if batchDotIndexedSIMDEligible(4, 64, 63) {
		t.Fatalf("indexed queryLen<dims unexpectedly enabled")
	}

	stridedEnabled := []struct {
		rows   int
		dims   int
		stride int
	}{
		{4, 1, 1}, {4, 64, 64}, {256, 64, 80}, {13, 128, 128}, {13, 128, 144},
		{255, 768, 768}, {255, 768, 784}, {32, 2048, 2048}, {63, 2048, 2064},
	}
	for _, tc := range stridedEnabled {
		if !batchDotStridedSIMDEligible(tc.rows, tc.dims, tc.stride, tc.dims) {
			t.Fatalf("strided rows=%d dims=%d stride=%d unexpectedly gated", tc.rows, tc.dims, tc.stride)
		}
	}

	stridedGated := []struct {
		rows   int
		dims   int
		stride int
	}{
		{1, 64, 64}, {4, 0, 64}, {256, 768, 768}, {256, 768, 784},
		{64, 2048, 2048}, {64, 2048, 2064}, {256, 2048, 2064},
	}
	for _, tc := range stridedGated {
		if batchDotStridedSIMDEligible(tc.rows, tc.dims, tc.stride, tc.dims) {
			t.Fatalf("strided rows=%d dims=%d stride=%d unexpectedly enabled", tc.rows, tc.dims, tc.stride)
		}
	}
	if batchDotStridedSIMDEligible(4, 64, 0, 64) {
		t.Fatalf("strided stride=0 unexpectedly enabled")
	}
	if batchDotStridedSIMDEligible(4, 64, -1, 64) {
		t.Fatalf("strided stride=-1 unexpectedly enabled")
	}
}

// TestDotProductRowMajorAMD64FallbackUsesDotProductForValidRows asserts that a shape below the
// batch threshold gets the result of the dispatched dot product for each row in range,
// bit for bit, and zero for the others.
func TestDotProductRowMajorAMD64FallbackUsesDotProductForValidRows(t *testing.T) {
	const dims = 64
	base := deterministicF32Vector(701, 3*dims)
	query := deterministicF32Vector(702, dims)
	row := func(i int) float32 { return dotProduct(base[i*dims:(i+1)*dims], query) }
	if hasSSE2 && row(0) == dotProductGo(base[:dims], query) {
		t.Fatal("the kernel and the Go loop agree on row 0, so this test cannot tell them apart")
	}

	got := make([]float32, 3)
	if DotProductIndexed(got, base, query, []uint32{0, 99, 2}, dims) {
		t.Error("indexed rows<4 unexpectedly reported optimized")
	}
	if want := []float32{row(0), 0, row(2)}; !slices.Equal(got, want) {
		t.Errorf("indexed = %v, want %v", got, want)
	}

	if DotProductStrided(got, base[:2*dims], query, 3, dims, dims) {
		t.Error("strided rows<4 unexpectedly reported optimized")
	}
	if want := []float32{row(0), row(1), 0}; !slices.Equal(got, want) {
		t.Errorf("strided = %v, want %v", got, want)
	}
}
