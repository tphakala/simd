package i32

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

func TestRoutes(t *testing.T) {
	x, y, dst := make([]int32, 64), make([]int32, 64), make([]int32, 64)
	sign, taps, pcm := make([]float32, 64), make([]int16, 8), make([]byte, 128)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "Interleave2", "AVX 8 interleave2AVX", "NEON 4 interleave2NEON", func(n int) { Interleave2(dst[:2*n], x[:n], y[:n]) })
		steptest.Check(t, "Deinterleave2", "AVX 8 deinterleave2AVX", "NEON 4 deinterleave2NEON", func(n int) { Deinterleave2(dst[:n], dst[32:32+n], x[:2*n]) })
		steptest.Check(t, "Add", "AVX2 8 addAVX2", "NEON 4 addNEON", func(n int) { Add(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Sub", "AVX2 8 subAVX2", "NEON 4 subNEON", func(n int) { Sub(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Abs", "AVX2 8 absAVX2", "NEON 4 absNEON", func(n int) { Abs(dst[:n], x[:n]) })
		steptest.Check(t, "Sum", "AVX2 8 sumAVX2", "NEON 16 sumNEON, NEON 4 sumNEON", func(n int) { Sum(x[:n]) })
		steptest.Check(t, "MinMax", "AVX2 8 minMaxAVX2", "NEON 4 minMaxNEON", func(n int) { MinMax(x[:n]) })
		steptest.Check(t, "MaxAbs", "AVX2 8 maxAbsAVX2", "NEON 4 maxAbsNEON", func(n int) { MaxAbs(x[:n]) })
		steptest.Check(t, "NegWhereNeg", "AVX2 8 negWhereNegAVX2", "NEON 4 negWhereNegNEON", func(n int) { NegWhereNeg(dst[:n], x[:n], sign[:n]) })
		steptest.Check(t, "ScaleQ31", "AVX2 8 scaleQ31AVX2", "NEON 4 scaleQ31NEON", func(n int) { ScaleQ31(dst[:n], x[:n], 1<<30) })
		steptest.Check(t, "ScaleQ15", "AVX2 8 scaleQ15AVX2", "NEON 4 scaleQ15NEON", func(n int) { ScaleQ15(dst[:n], x[:n], 1<<14) })
		steptest.Check(t, "GainQ31", "AVX2 8 gainQ31AVX2", "NEON 4 gainQ31NEON", func(n int) { GainQ31(dst[:n], x[:n], 1<<30, 9, 12) })
		steptest.Check(t, "Butterfly", "AVX2 8 butterflyAVX2", "NEON 4 butterflyNEON", func(n int) { Butterfly(x[:n], y[:n]) })
		steptest.Check(t, "Clamp", "AVX2 8 clampAVX2", "NEON 4 clampNEON", func(n int) { Clamp(dst[:n], x[:n], -3, 3) })
		steptest.Check(t, "SumSqShiftedQ31", "AVX2 8 sumSqShiftedQ31AVX2", "NEON 4 sumSqShiftedQ31NEON", func(n int) { SumSqShiftedQ31(x[:n], 3) })
		steptest.Check(t, "SumAbsShifted", "AVX2 4 sumAbsShiftedAVX2", "NEON 16 sumAbsShiftedNEON, NEON 4 sumAbsShiftedNEON", func(n int) { SumAbsShifted(x[:n], 3) })
		steptest.Check(t, "DotProduct", "AVX2 8 dotAVX2", "NEON 8 dotNEON", func(n int) { DotProduct(x[:n], y[:n]) })
		steptest.Check(t, "ShiftLeft", "AVX2 4 shiftLeftAVX2", "NEON 16 shiftLeftNEON, NEON 4 shiftLeftNEON", func(n int) { ShiftLeft(dst[:n], x[:n], 3) })
		steptest.Check(t, "ShiftRight", "AVX2 8 shiftRightAVX2", "NEON 8 shiftRightNEON", func(n int) { ShiftRight(dst[:n], x[:n], 3) })
		steptest.Check(t, "ShiftRightRound", "AVX2 8 shiftRightAVX2", "NEON 8 shiftRightNEON", func(n int) { ShiftRightRound(dst[:n], x[:n], 3) })
		steptest.Check(t, "FIRValidQ15", "AVX2 8 firValidQ15AVX2", "NEON 4 firValidQ15NEON", func(n int) { FIRValidQ15(dst[:n], x[:n+4], taps[:5]) })
		steptest.Check(t, "FIRSymValidQ15", "AVX2 8 firSymValidQ15AVX2", "NEON 4 firSymValidQ15NEON", func(n int) { FIRSymValidQ15(dst[:n], x[:n+4], 5, taps[:2]) })
		steptest.Check(t, "WindowOverlapAddQ31", "AVX2 8 windowOverlapAddQ31AVX2", "NEON 4 windowOverlapAddQ31NEON", func(n int) { WindowOverlapAddQ31(dst[:2*n], x[:n], y[:n], x[16:16+2*n]) })
		steptest.Check(t, "PackInt16LE", "AVX2 8 packInt16LEAVX2", "NEON 32 packInt16LENEON, NEON 8 packInt16LENEON", func(n int) { PackInt16LE(pcm[:2*n], x[:n]) })
		steptest.Check(t, "PackInt24LE", "AVX2 32 packInt24LEAVX2, AVX2 8 packInt24LEAVX2", "NEON 16 packInt24LENEON, NEON 8 packInt24LENEON", func(n int) { PackInt24LE(pcm[:3*n], x[:n]) })
		steptest.Check(t, "PackInt16LESaturate", "AVX2 8 packInt16LESaturateAVX2", "NEON 8 packInt16LESaturateNEON", func(n int) { PackInt16LESaturate(pcm[:2*n], x[:n], 3) })
		steptest.Check(t, "UnpackInt16LE", "AVX2 8 unpackInt16LEAVX2", "NEON 16 unpackInt16LENEON, NEON 8 unpackInt16LENEON", func(n int) { UnpackInt16LE(dst[:n], pcm[:2*n]) })
		steptest.Check(t, "UnpackInt24LE", "AVX2 8 unpackInt24LEAVX2", "NEON 16 unpackInt24LENEON, NEON 8 unpackInt24LENEON", func(n int) { UnpackInt24LE(dst[:n], pcm[:3*n]) })
		steptest.Check(t, "Interleave2Int16LE", "AVX2 8 interleave2Int16LEAVX2", "NEON 16 interleave2Int16LENEON, NEON 8 interleave2Int16LENEON", func(n int) { Interleave2Int16LE(pcm[:4*n], x[:n], y[:n]) })
		steptest.Check(t, "Interleave2Int24LE", "AVX2 8 interleave2Int24LEAVX2", "NEON 8 interleave2Int24LENEON", func(n int) { Interleave2Int24LE(pcm[:6*n], x[:n], y[:n]) })
		steptest.Check(t, "Interleave2Int16LESaturate", "AVX2 8 interleave2Int16LESaturateAVX2", "NEON 8 interleave2Int16LESaturateNEON", func(n int) { Interleave2Int16LESaturate(pcm[:4*n], x[:n], y[:n], 3) })
		steptest.Check(t, "Deinterleave2Int16LE", "AVX2 8 deinterleave2Int16LEAVX2", "NEON 8 deinterleave2Int16LENEON", func(n int) { Deinterleave2Int16LE(dst[:n], dst[32:32+n], pcm[:4*n]) })
		steptest.Check(t, "Deinterleave2Int24LE", "AVX2 8 deinterleave2Int24LEAVX2", "NEON 8 deinterleave2Int24LENEON", func(n int) { Deinterleave2Int24LE(dst[:n], dst[32:32+n], pcm[:6*n]) })
	})
}
