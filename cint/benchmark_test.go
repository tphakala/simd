package cint

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

// Benchmarks pair the dispatched (SIMD) path with the pure-Go baseline so the
// speedup is visible directly. benchN is the int32 lane count (benchN/2 complex).

const benchN = 2048

func benchData() (dst, a []int32, tw []int16) {
	dst = make([]int32, benchN)
	a = genI32(benchN, 1)
	tw = genI16(benchN, 2)
	return
}

func BenchmarkMul(b *testing.B) {
	dst, a, tw := benchData()
	b.SetBytes(benchN * (4 + 4 + 2)) // a read (int32), dst write (int32), tw read (int16)
	for b.Loop() {
		Mul(dst, a, tw)
	}
}

func BenchmarkMulGo(b *testing.B) {
	dst, a, tw := benchData()
	b.SetBytes(benchN * (4 + 4 + 2))
	for b.Loop() {
		mulGo(dst, a, tw)
	}
}

// BenchmarkMulShort runs Mul on one, two and eight blocks of the arm64 kernel.
func BenchmarkMulShort(b *testing.B) {
	dst, a, tw := benchData()
	for _, n := range []int{8, 16, 64} {
		name := fmt.Sprintf("n%d", n)
		b.Run(name, func(b *testing.B) {
			for b.Loop() {
				Mul(dst[:n], a, tw)
			}
		})
		b.Run(name+"/Go", func(b *testing.B) {
			for b.Loop() {
				mulGo(dst[:n], a, tw)
			}
		})
	}
}

func BenchmarkMulConj(b *testing.B) {
	dst, a, tw := benchData()
	b.SetBytes(benchN * (4 + 4 + 2))
	for b.Loop() {
		MulConj(dst, a, tw)
	}
}

func BenchmarkMulConjGo(b *testing.B) {
	dst, a, tw := benchData()
	b.SetBytes(benchN * (4 + 4 + 2))
	for b.Loop() {
		mulConjGo(dst, a, tw)
	}
}

func BenchmarkMulByScalar(b *testing.B) {
	a := genI32(benchN, 3)
	b.SetBytes(benchN * 4)
	for b.Loop() {
		MulByScalar(a, 0x1234)
	}
}

func BenchmarkMulByScalarGo(b *testing.B) {
	a := genI32(benchN, 3)
	b.SetBytes(benchN * 4)
	for b.Loop() {
		mulByScalarGo(a, 0x1234)
	}
}

func BenchmarkAdd(b *testing.B) {
	dst := make([]int32, benchN)
	a := genI32(benchN, 4)
	c := genI32(benchN, 5)
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		Add(dst, a, c)
	}
}

func BenchmarkAddGo(b *testing.B) {
	dst := make([]int32, benchN)
	a := genI32(benchN, 4)
	c := genI32(benchN, 5)
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		addGo(dst, a, c)
	}
}

func BenchmarkSub(b *testing.B) {
	dst := make([]int32, benchN)
	a := genI32(benchN, 4)
	c := genI32(benchN, 5)
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		Sub(dst, a, c)
	}
}

func BenchmarkSubGo(b *testing.B) {
	dst := make([]int32, benchN)
	a := genI32(benchN, 4)
	c := genI32(benchN, 5)
	b.SetBytes(benchN * 4 * 3)
	for b.Loop() {
		subGo(dst, a, c)
	}
}

// BenchmarkButterfly runs each stage at the sizes it has in transforms of 60 to 480
// points, and on one block of m = 4, the shortest call with a SIMD path on every target.
func BenchmarkButterfly(b *testing.B) {
	for _, c := range []struct {
		*stage
		m, blocks int
	}{
		{stage4x1, 1, 1}, {stage4x1, 1, 15}, {stage4x1, 1, 120},
		{stage2x4, 4, 1}, {stage2x4, 4, 60},
		{stage3, 4, 1}, {stage3, 4, 5}, {stage3, 32, 5},
		{stage4, 4, 1}, {stage4, 4, 15}, {stage4, 8, 15},
		{stage5, 4, 1}, {stage5, 12, 1}, {stage5, 96, 1},
	} {
		x := genI32(2*c.radix*c.m*c.blocks, 1)
		tw := dftTwiddles(c.radix, c.m)
		name := fmt.Sprintf("%s/m%dx%d", c.name, c.m, c.blocks)
		b.Run(name, func(b *testing.B) {
			for b.Loop() {
				c.run(x, tw)
			}
		})
		b.Run(name+"/Go", func(b *testing.B) {
			for b.Loop() {
				c.goRef(x, tw, c.m)
			}
		})
	}
}

// BenchmarkTransform runs the stages of a 60-point and of a 480-point transform.
func BenchmarkTransform(b *testing.B) {
	for _, tr := range []*transform{fft60, fft480} {
		x := genI32(2*tr.points, 1)
		name := fmt.Sprintf("%dpoints", tr.points)
		b.Run(name, func(b *testing.B) {
			for b.Loop() {
				tr.run(x)
			}
		})
		b.Run(name+"/Go", func(b *testing.B) {
			for b.Loop() {
				for i, s := range tr.stages {
					s.goRef(x, tr.tws[i], tr.ms[i])
				}
			}
		})
	}
}

// BenchmarkRotation runs the MDCT rotations at the sizes of the shortest and the longest
// transform of the codec, at stride 8 for the two that take one, and on one to eight
// columns, where a kernel has the least to gain.
func BenchmarkRotation(b *testing.B) {
	for _, rot := range allRotations {
		for _, c := range []struct{ n, stride int }{{1, 1}, {2, 1}, {4, 1}, {8, 1}, {60, 1}, {60, 8}, {480, 1}} {
			if !slices.Contains(rot.strides(1, 8), c.stride) {
				continue
			}
			r := rot.genRotArgs(c.n, c.stride, 3, rotScales[0], -math.MaxInt16, 1)
			lenDst, _ := rot.lens(2*c.n, c.stride)
			dst := make([]int32, lenDst)
			name := fmt.Sprintf("%s/n%dx%d", rot.name, c.n, c.stride)
			b.Run(name, func(b *testing.B) {
				for b.Loop() {
					rot.run(dst, r)
				}
			})
			b.Run(name+"/Go", func(b *testing.B) {
				for b.Loop() {
					rot.goRef(dst, r)
				}
			})
		}
	}
}
