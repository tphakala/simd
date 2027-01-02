package f64

import (
	"fmt"
	"math"
	"testing"
)

// Benchmark sizes: Small, Medium, Large
var benchSizes = []int{128, 512, 1024, 4096, 16384, 65536}

// =============================================================================
// IMPORTANT: Sink Variables for Accurate Benchmarking
// =============================================================================
//
// These package-level sink variables MUST be used for functions that return values.
// Without them, the Go compiler can apply dead code elimination (DCE) to optimize
// away function calls when their results are discarded.
//
// THE BUG (DO NOT REPEAT):
//
//	for i := 0; i < b.N; i++ {
//	    _ = sumGo(a)  // WRONG: compiler may optimize this away entirely!
//	}
//
// When benchmarking Go functions in the same package, the compiler can see their
// implementation. If the result is discarded with "_ = func()", the compiler may
// determine the computation has no observable side effects and eliminate it.
// This causes the Go implementation to appear artificially faster than SIMD.
//
// Assembly functions (SIMD) are opaque to the compiler and cannot be optimized
// away, which creates a false comparison where Go appears faster.
//
// THE FIX (ALWAYS USE THIS PATTERN):
//
//	for i := 0; i < b.N; i++ {
//	    sink64 = sumGo(a)  // CORRECT: result stored in package-level variable
//	}
//
// Package-level variables cannot be optimized away because the compiler cannot
// prove they won't be read by other code after the benchmark completes.
//
// ALTERNATIVE SAFE PATTERN (also acceptable):
//
//	var result float64
//	for i := 0; i < b.N; i++ {
//	    result = Sum(a)
//	}
//	_ = result  // Use result after loop to prevent DCE
var (
	sink64   float64
	sinkBool bool
)

// =============================================================================
// Helper functions
// =============================================================================

func makeBenchData64(n int) (a, b, c, dst []float64) {
	a = make([]float64, n)
	b = make([]float64, n)
	c = make([]float64, n)
	dst = make([]float64, n)
	for i := range n {
		a[i] = float64(i%100) + 0.5
		b[i] = float64((i+50)%100) + 0.5
		c[i] = float64((i+25)%100) + 0.5
	}
	return
}

// reportThroughput reports throughput in GB/s for the benchmark
// n is the number of float64 elements processed (8 bytes each)
func reportThroughput64(b *testing.B, n int) {
	b.Helper()
	const bytesPerElement = 8
	b.SetBytes(int64(n * bytesPerElement))
	b.ReportMetric(float64(n*bytesPerElement*b.N)/(1e9*b.Elapsed().Seconds()), "GB/s")
}

// =============================================================================
// DotProduct Benchmarks
// =============================================================================

func BenchmarkDotProduct(b *testing.B) {
	for _, size := range benchSizes {
		a, bb, _, _ := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = DotProduct(a, bb)
			}
			reportThroughput64(b, size*2) // 2 input vectors * 8 bytes
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = dotProductGo(a, bb)
			}
			reportThroughput64(b, size*2)
		})
	}
}

// =============================================================================
// Element-wise Binary Operations
// =============================================================================

func BenchmarkAdd(b *testing.B) {
	for _, size := range benchSizes {
		a, bb, _, dst := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Add(dst, a, bb)
			}
			reportThroughput64(b, size*3)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				addGo(dst, a, bb)
			}
			reportThroughput64(b, size*3)
		})
	}
}

func BenchmarkSub(b *testing.B) {
	for _, size := range benchSizes {
		a, bb, _, dst := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Sub(dst, a, bb)
			}
			reportThroughput64(b, size*3)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				subGo(dst, a, bb)
			}
			reportThroughput64(b, size*3)
		})
	}
}

func BenchmarkMul(b *testing.B) {
	for _, size := range benchSizes {
		a, bb, _, dst := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Mul(dst, a, bb)
			}
			reportThroughput64(b, size*3)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				mulGo(dst, a, bb)
			}
			reportThroughput64(b, size*3)
		})
	}
}

func BenchmarkDiv(b *testing.B) {
	for _, size := range benchSizes {
		a, bb, _, dst := makeBenchData64(size)
		for i := range bb {
			if bb[i] == 0 {
				bb[i] = 1
			}
		}
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Div(dst, a, bb)
			}
			reportThroughput64(b, size*3)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				divGo(dst, a, bb)
			}
			reportThroughput64(b, size*3)
		})
	}
}

// =============================================================================
// Scalar Operations
// =============================================================================

func BenchmarkScale(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		scalar := 2.5
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Scale(dst, a, scalar)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				scaleGo(dst, a, scalar)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkAddScalar(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		scalar := 10.5
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				AddScalar(dst, a, scalar)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				addScalarGo(dst, a, scalar)
			}
			reportThroughput64(b, size*2)
		})
	}
}

// =============================================================================
// Reduction Operations
// =============================================================================

func BenchmarkSum(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, _ := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = Sum(a)
			}
			reportThroughput64(b, size)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = sumGo(a)
			}
			reportThroughput64(b, size)
		})
	}
}

func BenchmarkMin(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, _ := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = Min(a)
			}
			reportThroughput64(b, size)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = minGo(a)
			}
			reportThroughput64(b, size)
		})
	}
}

func BenchmarkMax(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, _ := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = Max(a)
			}
			reportThroughput64(b, size)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = maxGo(a)
			}
			reportThroughput64(b, size)
		})
	}
}

// =============================================================================
// Unary Operations
// =============================================================================

func BenchmarkAbs(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		for i := 0; i < len(a); i += 2 {
			a[i] = -a[i]
		}
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Abs(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				absGo(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkNeg(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Neg(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				negGo(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkSqrt(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		// Ensure positive values
		for i := range a {
			if a[i] < 0 {
				a[i] = -a[i]
			}
		}
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Sqrt(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sqrt64Go(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkReciprocal(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		for i := range a {
			if a[i] == 0 {
				a[i] = 1
			}
		}
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Reciprocal(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				reciprocal64Go(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

// =============================================================================
// FMA and Clamp
// =============================================================================

func BenchmarkFMA(b *testing.B) {
	for _, size := range benchSizes {
		a, bb, c, dst := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				FMA(dst, a, bb, c)
			}
			reportThroughput64(b, size*4)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				fmaGo(dst, a, bb, c)
			}
			reportThroughput64(b, size*4)
		})
	}
}

func BenchmarkClamp(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		minVal, maxVal := 25.0, 75.0
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Clamp(dst, a, minVal, maxVal)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				clampGo(dst, a, minVal, maxVal)
			}
			reportThroughput64(b, size*2)
		})
	}
}

// =============================================================================
// Statistical Operations
// =============================================================================

func BenchmarkMean(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, _ := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = Mean(a)
			}
			reportThroughput64(b, size)
		})
	}
}

func BenchmarkVariance(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, _ := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = Variance(a)
			}
			// Two passes: mean + variance, so 2x data read
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = varianceFullGo(a)
			}
			// Two passes: mean + variance, so 2x data read
			reportThroughput64(b, size*2)
		})
	}
}

// BenchmarkStdDev mirrors BenchmarkVariance. StdDev is Variance plus one
// math.Sqrt, so this is not an independent kernel; it exists because the README
// publishes a float64 StdDev row and nothing here could reproduce it.
func BenchmarkStdDev(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, _ := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = StdDev(a)
			}
			// Two passes: mean + variance, so 2x data read
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = math.Sqrt(varianceFullGo(a))
			}
			// Two passes: mean + variance, so 2x data read
			reportThroughput64(b, size*2)
		})
	}
}

// BenchmarkVarianceKernel tests just the variance kernel with pre-computed mean
func BenchmarkVarianceKernel(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, _ := makeBenchData64(size)
		mean := Mean(a)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = variance64(a, mean)
			}
			reportThroughput64(b, size)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = variance64Go(a, mean)
			}
			reportThroughput64(b, size)
		})
	}
}

func BenchmarkEuclideanDistance(b *testing.B) {
	for _, size := range benchSizes {
		a, bb, _, _ := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = EuclideanDistance(a, bb)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sink64 = euclideanDistance64Go(a, bb)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkNormalize(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Normalize(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkCumulativeSum(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				CumulativeSum(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				cumulativeSum64Go(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

// =============================================================================
// Batch Operations
// =============================================================================

func BenchmarkDotProductBatch(b *testing.B) {
	vecSizes := []int{128, 256, 512}
	numRows := []int{10, 100, 1000}

	for _, vecSize := range vecSizes {
		for _, nRows := range numRows {
			vec := make([]float64, vecSize)
			rows := make([][]float64, nRows)
			results := make([]float64, nRows)

			for i := range vec {
				vec[i] = float64(i%100) + 0.5
			}
			for i := range rows {
				rows[i] = make([]float64, vecSize)
				for j := range rows[i] {
					rows[i][j] = float64((i+j)%100) + 0.5
				}
			}

			name := fmt.Sprintf("vec%d_rows%d", vecSize, nRows)
			b.Run(fmt.Sprintf("SIMD_%s", name), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					DotProductBatch(results, rows, vec)
				}
				totalBytes := int64(nRows*vecSize*8 + vecSize*8)
				b.SetBytes(totalBytes)
			})
			b.Run(fmt.Sprintf("Go_%s", name), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					dotProductBatch64Go(results, rows, vec)
				}
				totalBytes := int64(nRows*vecSize*8 + vecSize*8)
				b.SetBytes(totalBytes)
			})
		}
	}
}

func BenchmarkAutocorrelate(b *testing.B) {
	for _, n := range []int{16, 64, 4096} {
		x := make([]float64, n)
		for i := range x {
			x[i] = (float64((int64(i)*2654435761)%65536) - 32768) * 0.7
		}
		for _, maxLag := range []int{1, 3, 6, 8, 12, 32} {
			autoc := make([]float64, maxLag+1)
			name := fmt.Sprintf("n%d_lag%d", n, maxLag)
			b.Run("SIMD_"+name, func(b *testing.B) {
				b.SetBytes(int64(n * 8))
				for b.Loop() {
					Autocorrelate(autoc, x, maxLag)
				}
			})
			b.Run("Go_"+name, func(b *testing.B) {
				b.SetBytes(int64(n * 8))
				for b.Loop() {
					autocorrelateGo(autoc, x)
				}
			})
		}
	}
}

func BenchmarkConvolveValid(b *testing.B) {
	signalSizes := []int{1024, 4096, 16384}
	kernelSizes := []int{4, 16, 64, 256}

	for _, sigSize := range signalSizes {
		for _, kerSize := range kernelSizes {
			if kerSize >= sigSize {
				continue
			}
			signal := make([]float64, sigSize)
			kernel := make([]float64, kerSize)
			dstSize := sigSize - kerSize + 1
			dst := make([]float64, dstSize)

			for i := range signal {
				signal[i] = float64(i%100) + 0.5
			}
			for i := range kernel {
				kernel[i] = float64(i%10) + 0.1
			}

			name := fmt.Sprintf("sig%d_ker%d", sigSize, kerSize)
			b.Run(fmt.Sprintf("SIMD_%s", name), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					ConvolveValid(dst, signal, kernel)
				}
				b.SetBytes(int64(dstSize * kerSize * 8))
			})
			b.Run(fmt.Sprintf("Go_%s", name), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					convolveValid64Go(dst, signal, kernel)
				}
				b.SetBytes(int64(dstSize * kerSize * 8))
			})
		}
	}
}

// BenchmarkConvolveValid_FewOutputs measures ConvolveValid and ConvolveValidMaxAbs with few outputs, where
// the cost around the dot products and the outputs that do not fill a block count most.
func BenchmarkConvolveValid_FewOutputs(b *testing.B) {
	for _, taps := range []int{1, 2, 4, 8, 16} {
		for _, outputs := range []int{1, 7, 8, 9, 11, 15, 16} {
			signal, kernel, dst := make([]float64, outputs+taps-1), make([]float64, taps), make([]float64, outputs)
			for i := range signal {
				signal[i] = float64(i%100) + 0.5
			}
			for i := range kernel {
				kernel[i] = float64(i%10) + 0.1
			}
			b.Run(fmt.Sprintf("out%d_ker%d", outputs, taps), func(b *testing.B) {
				for b.Loop() {
					ConvolveValid(dst, signal, kernel)
				}
			})
			b.Run(fmt.Sprintf("MaxAbs_out%d_ker%d", outputs, taps), func(b *testing.B) {
				for b.Loop() {
					ConvolveValidMaxAbs(signal, kernel)
				}
			})
		}
	}
}

// BenchmarkConvolveValidMaxAbs compares the fused kernel against the Go-level
// fusion it replaces (rc.1 behavior: a loop over the dispatched dotProduct). The
// fused kernel keeps the kernel resident and folds the abs-max in, removing the
// per-output dispatch overhead; the win is largest for short kernels.
func BenchmarkConvolveValidMaxAbs(b *testing.B) {
	signalSizes := []int{4096, 48000}
	kernelSizes := []int{16, 32, 64}

	for _, sigSize := range signalSizes {
		for _, kerSize := range kernelSizes {
			signal := make([]float64, sigSize)
			kernel := make([]float64, kerSize)
			for i := range signal {
				signal[i] = float64(i%100) - 50
			}
			for i := range kernel {
				kernel[i] = float64(i%10) - 5
			}

			name := fmt.Sprintf("sig%d_ker%d", sigSize, kerSize)
			b.Run(fmt.Sprintf("Fused_%s", name), func(b *testing.B) {
				var sink float64
				for i := 0; i < b.N; i++ {
					sink = ConvolveValidMaxAbs(signal, kernel)
				}
				_ = sink
			})
			b.Run(fmt.Sprintf("GoFusion_%s", name), func(b *testing.B) {
				var sink float64
				for i := 0; i < b.N; i++ {
					sink = convolveValidMaxAbsGo(signal, kernel)
				}
				_ = sink
			})
		}
	}
}

// =============================================================================
// Activation Functions
// =============================================================================

func BenchmarkReLU(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		// Use values in range that includes negative values
		for i := range a {
			a[i] = (a[i] - 50) / 10 // Range roughly -5 to +5
		}
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				ReLU(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				relu64Go(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkSigmoid(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		// Use values in a reasonable range for sigmoid
		for i := range a {
			a[i] = (a[i] - 50) / 10 // Range roughly -5 to +5
		}
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Sigmoid(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				sigmoid64Go(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkTanh(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		// Use values in reasonable range for tanh
		for i := range a {
			a[i] = (a[i] - 50) / 10 // Range roughly -5 to +5
		}
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Tanh(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				tanh64Go(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

func BenchmarkExp(b *testing.B) {
	for _, size := range benchSizes {
		a, _, _, dst := makeBenchData64(size)
		// Use values in a reasonable range for exp
		for i := range a {
			a[i] = (a[i] - 50) / 10 // Range roughly -5 to +5
		}
		b.Run(fmt.Sprintf("SIMD_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Exp(dst, a)
			}
			reportThroughput64(b, size*2)
		})
		b.Run(fmt.Sprintf("Go_%d", size), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				exp64Go(dst, a)
			}
			reportThroughput64(b, size*2)
		})
	}
}

// BenchmarkShortSlices covers slices that are shorter than an AVX2 vector.
func BenchmarkShortSlices(b *testing.B) {
	src, dst := []float64{0.7, 2.5, 0.03, 1.3, 9, 0.4, 3.1}, make([]float64, 7)
	for _, f := range []struct {
		name string
		fn   func(dst, src []float64)
	}{
		{"Sigmoid", Sigmoid},
		{"Tanh", Tanh},
		{"Exp", Exp},
		{"Log", Log},
		{"Pow", func(dst, src []float64) { Pow(dst, src, 0.35) }},
		{"PowElem", func(dst, src []float64) { PowElem(dst, src, src) }},
	} {
		for _, n := range []int{1, 3} {
			b.Run(fmt.Sprintf("%s_%d", f.name, n), func(b *testing.B) {
				for b.Loop() {
					f.fn(dst[:n], src[:n])
				}
			})
		}
	}
}

// =============================================================================
// Quick Summary Benchmark
// =============================================================================

func BenchmarkSummary(b *testing.B) {
	size := 4096
	a, bb, c, dst := makeBenchData64(size)

	ops := []struct {
		name string
		simd func()
		goFn func()
	}{
		{"DotProduct", func() { sink64 = DotProduct(a, bb) }, func() { sink64 = dotProductGo(a, bb) }},
		{"Add", func() { Add(dst, a, bb) }, func() { addGo(dst, a, bb) }},
		{"Mul", func() { Mul(dst, a, bb) }, func() { mulGo(dst, a, bb) }},
		{"Scale", func() { Scale(dst, a, 2.5) }, func() { scaleGo(dst, a, 2.5) }},
		{"Sum", func() { sink64 = Sum(a) }, func() { sink64 = sumGo(a) }},
		{"FMA", func() { FMA(dst, a, bb, c) }, func() { fmaGo(dst, a, bb, c) }},
		{"Sqrt", func() { Sqrt(dst, a) }, func() { sqrt64Go(dst, a) }},
		{"EuclideanDist", func() { sink64 = EuclideanDistance(a, bb) }, func() { sink64 = euclideanDistance64Go(a, bb) }},
	}

	for _, op := range ops {
		b.Run("SIMD_"+op.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				op.simd()
			}
		})
		b.Run("Go_"+op.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				op.goFn()
			}
		})
	}
}

// BenchmarkVecMat measures VecMat at the shapes of its consumers (filterbank,
// MDCT, psychoacoustic spreading) and in two long calls. ScaleAdd is the same
// result composed from existing ops: clear, then Scale and Add per row.
func BenchmarkVecMat(b *testing.B) {
	shapes := []struct {
		name         string
		r, c, stride int
	}{
		{"filterbank_64x32", 64, 32, 32},
		{"mdct_36x32", 36, 32, 32},
		{"mdcttr_36x18", 36, 18, 18},
		{"psylong_62x62s62", 62, 62, 62},
		{"psylong_59x59s62", 59, 59, 62},
		{"psyshort_44x44s44", 44, 44, 44},
		{"psyshort_41x41s44", 41, 41, 44},
		{"psyshort_39x39s44", 39, 39, 44},
		{"fixed_1x32", 1, 32, 32},
		{"long_512x512", 512, 512, 512},
		{"long_1024x1024", 1024, 1024, 1024},
	}
	for _, s := range shapes {
		x := make([]float64, s.r)
		m := make([]float64, (s.r-1)*s.stride+s.c)
		for i := range x {
			x[i] = float64(i%7) - 3.25
		}
		for i := range m {
			m[i] = float64(i%11)*0.125 - 0.5
		}
		dst := make([]float64, s.c)
		tmp := make([]float64, s.c)
		b.Run(s.name+"/SIMD", func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				VecMat(dst, x, m, s.stride)
			}
		})
		b.Run(s.name+"/Go", func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				vecMatGo(dst, x, m, s.stride)
			}
		})
		b.Run(s.name+"/ScaleAdd", func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				clear(dst)
				for r, xr := range x {
					Scale(tmp, m[r*s.stride:r*s.stride+s.c], xr)
					Add(dst, dst, tmp)
				}
			}
		})
	}
}
