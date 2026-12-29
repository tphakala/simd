package f32

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

var sinkBatch4Results []float32

func TestDotProductBatchMatchesDotProductWideShapes(t *testing.T) {
	dims := []int{0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 64, 127, 128, 255, 256, 768}
	rowCounts := []int{0, 1, 2, 3, 4, 5, 7, 8, 16, 128}
	for _, dim := range dims {
		for _, rowCount := range rowCounts {
			t.Run("shape", func(t *testing.T) {
				vec := deterministicF32Vector(11, dim)
				rows := make([][]float32, rowCount)
				for i := range rows {
					rows[i] = deterministicF32Vector(100+i, dim)
				}
				got := make([]float32, rowCount)
				DotProductBatch(got, rows, vec)
				for i := range rows {
					// Anchor the oracle to the pure-scalar dotProductGo rather than the
					// dispatched DotProduct, so on amd64 this checks the batched SIMD
					// kernel against the scalar contract instead of SIMD-vs-SIMD.
					want := dotProductGo(rows[i], vec)
					if !closeFloat32(got[i], want) {
						t.Fatalf("dim=%d rows=%d row=%d got=%g want=%g", dim, rowCount, i, got[i], want)
					}
				}
			})
		}
	}
}

// TestDotProductBatch_LongCallMatchesShortCalls covers calls around one and two parts of
// dotProductBatchLong. Four rows at a time are never a long call. A part before the last that is not a
// whole number of four rows gives other bits on amd64, where one row and four rows add up in different
// orders. The second vector is so long that a part has only four rows.
func TestDotProductBatch_LongCallMatchesShortCalls(t *testing.T) {
	for _, c := range []struct{ dim, part int }{
		{100, dotProductBatchMaxProducts / 100 &^ (batchDotRows - 1)}, {dotProductBatchMaxProducts, batchDotRows},
	} {
		vec := deterministicF32Vector(7, c.dim)
		data := deterministicF32Vector(11, c.dim+2*c.part+7)
		for _, n := range []int{c.part + batchDotRows, c.part + 2*batchDotRows + 1, 2*c.part + 7} {
			rows := make([][]float32, n)
			for i := range rows {
				rows[i] = data[i : i+c.dim]
			}
			got, want := make([]float32, n), make([]float32, n)
			DotProductBatch(got, rows, vec)
			for i := 0; i < n; i += batchDotRows {
				end := min(i+batchDotRows, n)
				DotProductBatch(want[i:end], rows[i:end], vec)
			}
			if !slices.EqualFunc(got, want, bitsEqF32) {
				t.Errorf("%d rows of %d: not the bits of short calls", n, c.dim)
			}
		}
	}
}

func TestDotProductBatchVariedRowLengths(t *testing.T) {
	vec := deterministicF32Vector(7, 768)
	rows := [][]float32{
		deterministicF32Vector(1, 0),
		deterministicF32Vector(2, 1),
		deterministicF32Vector(3, 15),
		deterministicF32Vector(4, 16),
		deterministicF32Vector(5, 255),
		deterministicF32Vector(6, 768),
		deterministicF32Vector(7, 769),
	}
	got := make([]float32, len(rows))
	DotProductBatch(got, rows, vec)
	for i := range rows {
		want := DotProduct(rows[i], vec)
		if !closeFloat32(got[i], want) {
			t.Fatalf("row=%d len=%d got=%g want=%g", i, len(rows[i]), got[i], want)
		}
	}
}

// TestDotProductBatchEmptyVec verifies the contract that an empty vec zeroes
// results[:n] rather than leaving stale values (the dot product of an empty
// vector is 0, consistent with the empty-row rule and the i8 package). See #303.
func TestDotProductBatchEmptyVec(t *testing.T) {
	rows := [][]float32{
		deterministicF32Vector(1, 10),
		deterministicF32Vector(2, 20),
		nil,
		deterministicF32Vector(3, 5),
	}
	for _, vec := range [][]float32{nil, {}} {
		results := []float32{111, 222, 333, 444, 555} // one extra to pin results[:n]
		DotProductBatch(results, rows, vec)
		for r := range rows {
			if results[r] != 0 {
				t.Fatalf("empty vec (len %d): results[%d] = %g, want 0", len(vec), r, results[r])
			}
		}
		if results[len(rows)] != 555 {
			t.Fatalf("empty vec (len %d): results beyond n must be untouched, got %g", len(vec), results[len(rows)])
		}
	}
}

func TestDotProductBatchAllocs(t *testing.T) {
	for _, rowCount := range []int{4, 8, 16, 128} {
		vec := deterministicF32Vector(21, 768)
		rows := make([][]float32, rowCount)
		for i := range rows {
			rows[i] = deterministicF32Vector(2000+i, 768)
		}
		results := make([]float32, rowCount)
		allocs := testing.AllocsPerRun(100, func() {
			DotProductBatch(results, rows, vec)
		})
		if allocs != 0 {
			t.Fatalf("DotProductBatch rows=%d allocations = %v, want 0", rowCount, allocs)
		}
	}
}

func BenchmarkDotProductBatch768xRows(b *testing.B) {
	for _, rowsN := range []int{4, 8, 16, 128} {
		b.Run(fmt.Sprintf("batch_rows_%d", rowsN), func(b *testing.B) {
			benchmarkDotProductBatch768Rows(b, rowsN, true)
		})
		b.Run(fmt.Sprintf("loop_rows_%d", rowsN), func(b *testing.B) {
			benchmarkDotProductBatch768Rows(b, rowsN, false)
		})
	}
}

func benchmarkDotProductBatch768Rows(b *testing.B, rowsN int, batch bool) {
	b.Helper()
	const dim = 768
	vec := deterministicF32Vector(17, dim)
	rows := make([][]float32, rowsN)
	for i := range rows {
		rows[i] = deterministicF32Vector(1000+i, dim)
	}
	results := make([]float32, rowsN)
	b.ReportAllocs()
	b.ReportMetric(float64(rowsN), "dots/op")
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if batch {
			DotProductBatch(results, rows, vec)
		} else {
			for j, row := range rows {
				results[j] = DotProduct(row, vec)
			}
		}
	}
	sinkBatch4Results = results
}

func deterministicF32Vector(seed, n int) []float32 {
	out := make([]float32, n)
	x := uint32(seed)*747796405 + 2891336453
	for i := range out {
		x = x*1664525 + 1013904223
		out[i] = float32(int32(x>>9)%2000-1000) / 1000
	}
	return out
}

func closeFloat32(got, want float32) bool {
	diff := math.Abs(float64(got - want))
	return diff <= 1e-3*(1+math.Abs(float64(want)))
}
