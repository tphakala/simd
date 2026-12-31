package f64

import (
	"math"
	"testing"
)

// TestSumAndEuclideanDistance_EveryLength uses integers, whose sums are exact in every order, so that a
// result has one right value at each length: an element that is dropped or added twice shows in it.
func TestSumAndEuclideanDistance_EveryLength(t *testing.T) {
	const maxLen = 200
	forTiers(t, func(t *testing.T) {
		t.Helper()
		a, b := make([]float64, maxLen), make([]float64, maxLen)
		for i := range a {
			a[i], b[i] = float64(i*i%251+1), float64(-i*7%113)
		}
		var sum, squares int
		for n := 1; n <= maxLen; n++ {
			sum += int(a[n-1])
			d := int(a[n-1]) - int(b[n-1])
			squares += d * d
			if got := Sum(a[:n]); got != float64(sum) {
				t.Errorf("Sum of %d elements: got %v, want %d", n, got, sum)
			}
			if got, want := EuclideanDistance(a[:n], b[:n]), math.Sqrt(float64(squares)); got != want {
				t.Errorf("EuclideanDistance of %d elements: got %v, want %v", n, got, want)
			}
		}
	})
}
