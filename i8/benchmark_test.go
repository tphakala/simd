package i8

import (
	"fmt"
	"testing"
)

const benchN = 4096

func BenchmarkAddSaturate(b *testing.B) {
	a, c := genI8(benchN, 1), genI8(benchN, 2)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		AddSaturate(dst, a, c)
	}
}

func BenchmarkSubSaturate(b *testing.B) {
	a, c := genI8(benchN, 1), genI8(benchN, 2)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		SubSaturate(dst, a, c)
	}
}

func BenchmarkToInt16(b *testing.B) {
	src := genI8(benchN, 1)
	dst := make([]int16, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		ToInt16(dst, src)
	}
}

func BenchmarkToInt32(b *testing.B) {
	src := genI8(benchN, 1)
	dst := make([]int32, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		ToInt32(dst, src)
	}
}

func BenchmarkSum(b *testing.B) {
	a := genI8(benchN, 1)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		_ = Sum(a)
	}
}

func BenchmarkDotProduct(b *testing.B) {
	a, c := genI8(benchN, 1), genI8(benchN, 2)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		_ = DotProduct(a, c)
	}
}

// BenchmarkSum_N and BenchmarkDotProduct_N guard the 8-wide block (#149) and the
// masked last block behind the 16-wide loop. The fixed 4096-byte benchmarks above
// are all n%16==0 and run neither, so other lengths must be measured explicitly.
func BenchmarkSum_N(b *testing.B) {
	// 16 is the loop alone; 24, 40 and 248 add the 8-wide block; 31 adds both, and 15 is
	// both without the loop.
	for _, n := range []int{15, 16, 24, 31, 40, 248} {
		a := genI8(n, 1)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				_ = Sum(a)
			}
		})
	}
}

func BenchmarkDotProduct_N(b *testing.B) {
	for _, n := range []int{15, 16, 24, 31, 40, 248} {
		a, c := genI8(n, 1), genI8(n, 2)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				_ = DotProduct(a, c)
			}
		})
	}
}

func BenchmarkMinMax(b *testing.B) {
	a := genI8(benchN, 1)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		_, _ = MinMax(a)
	}
}

func BenchmarkMin(b *testing.B) {
	a, c := genI8(benchN, 1), genI8(benchN, 2)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		Min(dst, a, c)
	}
}

func BenchmarkMax(b *testing.B) {
	a, c := genI8(benchN, 1), genI8(benchN, 2)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		Max(dst, a, c)
	}
}

func BenchmarkClamp(b *testing.B) {
	a := genI8(benchN, 1)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		Clamp(dst, a, -64, 64)
	}
}

func BenchmarkAbs(b *testing.B) {
	a := genI8(benchN, 1)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		Abs(dst, a)
	}
}

func BenchmarkNeg(b *testing.B) {
	a := genI8(benchN, 1)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		Neg(dst, a)
	}
}

func BenchmarkMaxAbs(b *testing.B) {
	a := genI8(benchN, 1)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		_ = MaxAbs(a)
	}
}

func BenchmarkAbsDiff(b *testing.B) {
	a, c := genI8(benchN, 1), genI8(benchN, 2)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		AbsDiff(dst, a, c)
	}
}

func BenchmarkAddScalarSaturate(b *testing.B) {
	a := genI8(benchN, 1)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		AddScalarSaturate(dst, a, 7)
	}
}

func BenchmarkSubScalarSaturate(b *testing.B) {
	a := genI8(benchN, 1)
	dst := make([]int8, benchN)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		SubScalarSaturate(dst, a, 7)
	}
}

func BenchmarkSumAbs(b *testing.B) {
	a := genI8(benchN, 1)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		_ = SumAbs(a)
	}
}

func BenchmarkSAD(b *testing.B) {
	a, c := genI8(benchN, 1), genI8(benchN, 2)
	b.SetBytes(benchN)
	b.ResetTimer()
	for b.Loop() {
		_ = SAD(a, c)
	}
}

// BenchmarkSumAbs_N and BenchmarkSAD_N guard the 16- and 8-wide AVX2 blocks (#149)
// and the masked last block on the 32-wide reduction bodies. The fixed 4096-byte
// benchmarks above are all n%32==0 and run none of them, so other lengths must be
// measured explicitly. 15 is the 8-wide and the masked block; 32 is the loop alone;
// 40 adds the 8-wide block; 48 the 16-wide one; 63 and 95 add all three, the worst
// case; 248 is a realistic length (both blocks, no masked one).
func BenchmarkSumAbs_N(b *testing.B) {
	for _, n := range []int{15, 32, 40, 48, 63, 95, 248} {
		a := genI8(n, 1)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				_ = SumAbs(a)
			}
		})
	}
}

func BenchmarkSAD_N(b *testing.B) {
	for _, n := range []int{15, 32, 40, 48, 63, 95, 248} {
		a, c := genI8(n, 1), genI8(n, 2)
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				_ = SAD(a, c)
			}
		})
	}
}

func BenchmarkQuantize(b *testing.B) {
	src := genF32(benchN, 1)
	dst := make([]int8, benchN)
	b.SetBytes(benchN * 4) // float32 input
	b.ResetTimer()
	for b.Loop() {
		Quantize(dst, src, 0.05, -3)
	}
}

func BenchmarkDequantize(b *testing.B) {
	src := genI8(benchN, 1)
	dst := make([]float32, benchN)
	b.SetBytes(benchN) // int8 input
	b.ResetTimer()
	for b.Loop() {
		Dequantize(dst, src, 0.05, -3)
	}
}

func BenchmarkRequantize(b *testing.B) {
	acc := genI32(benchN, 1)
	dst := make([]int8, benchN)
	b.SetBytes(benchN * 4) // int32 input
	b.ResetTimer()
	for b.Loop() {
		Requantize(dst, acc, 0x40000000, -2, 0)
	}
}

// BenchmarkDotProductBatch measures the register-blocked 4-row matrix-vector
// kernel across a dims x rows grid. BenchmarkDotProductBatchLoop is the per-row
// DotProduct baseline (same work, vec re-streamed per row) it is compared to.
func BenchmarkDotProductBatch(b *testing.B) {
	for _, dims := range []int{8, 64, 100, 256, 1024} {
		for _, nrows := range []int{16, 64} {
			vec := genI8(dims, 1)
			rows := make([][]int8, nrows)
			for r := range rows {
				rows[r] = genI8(dims, uint32(r+2))
			}
			results := make([]int32, nrows)
			b.Run(fmt.Sprintf("dims%d_rows%d", dims, nrows), func(b *testing.B) {
				b.SetBytes(int64(dims * nrows))
				b.ResetTimer()
				for b.Loop() {
					DotProductBatch(results, rows, vec)
				}
			})
		}
	}
}

func BenchmarkDotProductBatchLoop(b *testing.B) {
	for _, dims := range []int{8, 64, 100, 256, 1024} {
		for _, nrows := range []int{16, 64} {
			vec := genI8(dims, 1)
			rows := make([][]int8, nrows)
			for r := range rows {
				rows[r] = genI8(dims, uint32(r+2))
			}
			results := make([]int32, nrows)
			b.Run(fmt.Sprintf("dims%d_rows%d", dims, nrows), func(b *testing.B) {
				b.SetBytes(int64(dims * nrows))
				b.ResetTimer()
				for b.Loop() {
					for i, row := range rows {
						results[i] = DotProduct(row, vec)
					}
				}
			})
		}
	}
}
