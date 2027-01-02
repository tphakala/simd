package i8

import (
	"fmt"
	"testing"
)

// tailBenchLengths are the ways to cut a slice into the blocks of the AVX2 element-wise
// kernels, which are 32, 16 and 8 wide (#149): 8 and 15 are shorter than the loop, 15 with
// elements that only the last block takes; 32 is the loop alone; 40 adds the 8-wide block;
// 48 the 16-wide one; 63 and 95 both and the last block; 248 both, behind a longer loop.
var tailBenchLengths = []int{8, 15, 32, 40, 48, 63, 95, 248}

func BenchmarkAbs_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a := genI8(n, 1)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				Abs(dst, a)
			}
		})
	}
}

func BenchmarkNeg_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a := genI8(n, 1)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				Neg(dst, a)
			}
		})
	}
}

func BenchmarkAddSaturate_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a, c := genI8(n, 1), genI8(n, 2)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				AddSaturate(dst, a, c)
			}
		})
	}
}

func BenchmarkSubSaturate_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a, c := genI8(n, 1), genI8(n, 2)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				SubSaturate(dst, a, c)
			}
		})
	}
}

func BenchmarkMin_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a, c := genI8(n, 1), genI8(n, 2)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				Min(dst, a, c)
			}
		})
	}
}

func BenchmarkMax_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a, c := genI8(n, 1), genI8(n, 2)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				Max(dst, a, c)
			}
		})
	}
}

func BenchmarkClamp_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		src := genI8(n, 1)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				Clamp(dst, src, -64, 64)
			}
		})
	}
}

func BenchmarkAbsDiff_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a, c := genI8(n, 1), genI8(n, 2)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				AbsDiff(dst, a, c)
			}
		})
	}
}

func BenchmarkAddScalarSaturate_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a := genI8(n, 1)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				AddScalarSaturate(dst, a, 37)
			}
		})
	}
}

func BenchmarkSubScalarSaturate_N(b *testing.B) {
	for _, n := range tailBenchLengths {
		a := genI8(n, 1)
		dst := make([]int8, n)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				SubScalarSaturate(dst, a, 37)
			}
		})
	}
}
