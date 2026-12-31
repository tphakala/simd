package f32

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
		a, b := make([]float32, maxLen), make([]float32, maxLen)
		for i := range a {
			a[i], b[i] = float32(i*i%251+1), float32(-i*7%113)
		}
		var sum, squares int
		for n := 1; n <= maxLen; n++ {
			sum += int(a[n-1])
			d := int(a[n-1]) - int(b[n-1])
			squares += d * d
			if got := Sum(a[:n]); got != float32(sum) {
				t.Errorf("Sum of %d elements: got %v, want %d", n, got, sum)
			}
			if got, want := EuclideanDistance(a[:n], b[:n]), float32(math.Sqrt(float64(squares))); got != want {
				t.Errorf("EuclideanDistance of %d elements: got %v, want %v", n, got, want)
			}
		}
		if squares >= 1<<24 {
			t.Fatalf("%d is not exact in a float32", squares)
		}
	})
}
