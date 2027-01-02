package i8

import (
	"fmt"
	"testing"
)

// reduceBenchLengths are the ways MaxAbs and MinMax take a slice (#149, #286, #289), with blocks of 32
// on amd64 and of 16 on arm64: 15 is two halves of 8; 17 and 25 are two halves of 16 on amd64, and one
// block and the overlapping last one on arm64; 32 is full blocks alone; 48 is too on arm64 only; the
// others end with the overlapping block.
var reduceBenchLengths = []int{15, 17, 25, 32, 40, 48, 63, 95, 248}

func BenchmarkMaxAbs_N(b *testing.B) {
	for _, n := range reduceBenchLengths {
		a := genI8(n, 1)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				_ = MaxAbs(a)
			}
		})
	}
}

func BenchmarkMinMax_N(b *testing.B) {
	for _, n := range reduceBenchLengths {
		a := genI8(n, 1)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				_, _ = MinMax(a)
			}
		})
	}
}
