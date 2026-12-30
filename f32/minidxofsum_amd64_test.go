//go:build amd64

package f32

var minIdxRowKernels = []minIdxRowKernel{
	{"4AVX2", minIdxRows4, minIdxOfSumRows4AVX2},
	{"8AVX2", minIdxRows8, minIdxOfSumRows8AVX2},
	{"16AVX2", minIdxRows16, minIdxOfSumRows16AVX2},
}
