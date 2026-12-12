//go:build arm64

package i32

import (
	"fmt"
	"math"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestFIRValidQ15NEON_ParityWithGo drives the kernel directly across output
// lengths that force the 8-wide and 4-wide vector blocks plus every scalar-output-tail
// remainder, over the combFilterConst tap count (5) and neighbors. -MaxInt16/MaxInt16
// ride the ends of taps and the extremes of int32 are in x. A tap of -32768 sends the
// call to the scalar-output tail, so it is planted at each position in turn, over a
// MinInt32 sample, and left out once for the vector blocks.
func TestFIRValidQ15NEON_ParityWithGo(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	tapCounts := []int{1, 2, 3, 5, 8, 16}
	outLens := []int{4, 5, 6, 7, 8, 9, 11, 13, 16, 17, 23, 24, 31, 32, 33, 40}
	for _, kl := range tapCounts {
		for bad := -1; bad < kl; bad++ { // the tap that is -32768, or none
			taps := genI16(kl, uint32(kl)*17+3)
			taps[0] = -math.MaxInt16
			taps[kl-1] = math.MaxInt16
			if bad >= 0 {
				taps[bad] = math.MinInt16
			}
			for _, outLen := range outLens {
				xl := outLen + kl - 1
				x := genI32(xl, uint32(xl)*7+uint32(kl))
				x[xl-1] = math.MaxInt32
				x[max(bad, 0)] = math.MinInt32 // meets taps[bad] in output 0
				got := make([]int32, outLen)
				want := make([]int32, outLen)
				firValidQ15NEON(got, x, taps)
				firValidQ15Go(want, x, taps)
				equalI32(t, fmt.Sprintf("firValidQ15NEON kl=%d bad=%d", kl, bad), got, want)
			}
		}
	}
}

// TestFIRValidQ15NEON_OverRead catches a kernel that reads x past len(x). The
// in-range body is tame (samples in -2..2), while the slack past len(x) is
// poisoned with 0x55555555, a large non-zero value that is NOT an additive
// identity (unlike a zero or an even count of MinInt32, whose over-read would be
// invisible in an additive accumulate). x is backing[:xl] over a backing with 16
// int32 of still-allocated slack, so a kernel that loads a stray window block or
// runs the tap loop one element too far lands in the poison and its result flips
// away from the reference over x[:xl]; a correct kernel stops at len(x)-1 and
// stays equal. The taps are 0x4000 (0.5 in Q15) so every poisoned lane makes a
// large, visible contribution.
func TestFIRValidQ15NEON_OverRead(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	const poison = int32(0x55555555)
	for _, kl := range []int{1, 2, 5, 8} {
		taps := make([]int16, kl)
		for i := range taps {
			taps[i] = 0x4000
		}
		for _, outLen := range []int{4, 5, 6, 7, 8, 9, 11, 13, 17, 23} {
			xl := outLen + kl - 1
			const slack = 16 // >= one widest output block worth of window
			backing := make([]int32, xl+slack)
			for i := range backing {
				if i < xl {
					backing[i] = int32(i%5 - 2) // tame body: -2..2
				} else {
					backing[i] = poison
				}
			}
			x := backing[:xl]
			got := make([]int32, outLen)
			want := make([]int32, outLen)
			firValidQ15NEON(got, x, taps)
			firValidQ15Go(want, x, taps)
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("firValidQ15NEON kl=%d outLen=%d: dst[%d] = %d, want %d: kernel read x past len into poison", kl, outLen, i, got[i], want[i])
				}
			}
		}
	}
}

// TestFIRValidQ15NEON_NoOverwrite guards the scalar-output tail: the kernel may
// not write past n. outLen=15 runs the 8-output loop, the block of 4 and 3 tail outputs.
func TestFIRValidQ15NEON_NoOverwrite(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	const outLen = 15
	taps := genI16(5, 81)
	x := genI32(outLen+len(taps)-1, 82)
	dst := make([]int32, outLen+8)
	for i := range dst {
		dst[i] = math.MaxInt32 // sentinel
	}
	firValidQ15NEON(dst[:outLen], x, taps)
	for i := outLen; i < len(dst); i++ {
		if dst[i] != math.MaxInt32 {
			t.Errorf("firValidQ15NEON wrote past end at dst[%d] = %d", i, dst[i])
		}
	}
}

// TestFIRValidQ15NEON_AllocFree asserts the kernel runs allocation-free, the
// repo's zero-allocation contract enforced at the kernel boundary.
func TestFIRValidQ15NEON_AllocFree(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	x := make([]int32, 1024)
	taps := make([]int16, 5)
	dst := make([]int32, 1020)
	if got := testing.AllocsPerRun(100, func() { firValidQ15NEON(dst, x, taps) }); got != 0 {
		t.Errorf("firValidQ15NEON allocated %v times per run, want 0", got)
	}
}

// TestFIRValidQ15Dispatch_ReachesNEON pins the dispatch state FIRValidQ15 depends
// on. It is a white-box check: the NEON kernel is bit-identical to the Go
// reference by design, so a dispatcher that silently routed every call to Go would
// pass every parity test. It must not call t.Parallel(): it reads package-level
// dispatch state.
func TestFIRValidQ15Dispatch_ReachesNEON(t *testing.T) {
	if hasNEON != cpu.ARM64.NEON {
		t.Fatalf("hasNEON = %v but cpu.ARM64.NEON = %v: dispatch flag is not wired to CPU detection", hasNEON, cpu.ARM64.NEON)
	}
	if minNEONFIR > 8 {
		t.Fatalf("minNEONFIR = %d exceeds two vector blocks: FIRValidQ15 would not vectorize at the lengths it was written for", minNEONFIR)
	}
}

// TestFIRSymValidQ15NEON_ParityWithGo drives the kernel directly across output
// lengths that force the 8-wide and 4-wide vector blocks plus every scalar-output-tail
// remainder, over the combFilterConst pair count (2) and neighbors including K=0.
// -MaxInt16/MaxInt16 ride the center and pair extremes and the extremes of int32 are in
// x. A coefficient of -32768 sends the call to the scalar-output tail, so it is planted
// as the center and as each pair in turn, over a sample or a fold of MinInt32, and left
// out once for the vector blocks.
func TestFIRSymValidQ15NEON_ParityWithGo(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	pairCounts := []int{0, 1, 2, 3, 5, 8}
	outLens := []int{4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17, 23, 24, 31, 32, 33, 40}
	for _, k := range pairCounts {
		for bad := -1; bad <= k; bad++ { // what is -32768: nothing, the center (0) or pair bad
			center := int16(-math.MaxInt16)
			pairs := genI16(k, uint32(k)*19+5)
			if k > 0 {
				pairs[0] = -math.MaxInt16
				pairs[k-1] = math.MaxInt16
			}
			switch {
			case bad == 0:
				center = math.MinInt16
			case bad > 0:
				pairs[bad-1] = math.MinInt16
			}
			for _, outLen := range outLens {
				xl := outLen + 2*k
				x := genI32(xl, uint32(xl)*7+uint32(k))
				x[0] = math.MinInt32
				x[xl-1] = math.MaxInt32
				switch {
				case bad == 0:
					x[k] = math.MinInt32
				case bad > 0: // the fold of output 0 wraps to MinInt32
					x[k-bad], x[k+bad] = 1<<30, 1<<30
				}
				got := make([]int32, outLen)
				want := make([]int32, outLen)
				firSymValidQ15NEON(got, x, center, pairs)
				firSymValidQ15Go(want, x, center, pairs)
				equalI32(t, fmt.Sprintf("firSymValidQ15NEON k=%d bad=%d", k, bad), got, want)
			}
		}
	}
}

// TestFIRSymValidQ15NEON_OverRead catches a kernel that reads x outside [0, len(x)).
// The in-range body is tame (samples in -2..2), while a slack region past len(x)
// is poisoned with 0x55555555, a large non-zero value that is NOT an additive
// identity. A kernel that loads a stray window block or runs the pair loop one
// element too far lands in the poison and its result flips away from the reference;
// a correct kernel reads only x[0 .. (n-1)+2K] and stays equal. The center and
// pair coeffs are 0x4000 (0.5 in Q15) so every poisoned lane makes a large, visible
// contribution.
func TestFIRSymValidQ15NEON_OverRead(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	const poison = int32(0x55555555)
	for _, k := range []int{0, 1, 2, 5} {
		center := int16(0x4000)
		pairs := make([]int16, k)
		for i := range pairs {
			pairs[i] = 0x4000
		}
		for _, outLen := range []int{4, 5, 7, 8, 9, 11, 13, 16, 17, 23, 31} {
			xl := outLen + 2*k
			const slack = 8 // >= one widest output block worth of window
			backing := make([]int32, xl+slack)
			for i := range backing {
				if i < xl {
					backing[i] = int32(i%5 - 2) // tame body: -2..2
				} else {
					backing[i] = poison
				}
			}
			x := backing[:xl]
			got := make([]int32, outLen)
			want := make([]int32, outLen)
			firSymValidQ15NEON(got, x, center, pairs)
			firSymValidQ15Go(want, x, center, pairs)
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("firSymValidQ15NEON k=%d outLen=%d: dst[%d] = %d, want %d: kernel read x past len into poison", k, outLen, i, got[i], want[i])
				}
			}
		}
	}
}

// TestFIRSymValidQ15NEON_NoOverwrite guards the scalar-output tail: the kernel may
// not write past n. outLen=15 runs the 8-output loop, the block of 4 and 3 tail outputs.
func TestFIRSymValidQ15NEON_NoOverwrite(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	const outLen = 15
	center := int16(0x1111)
	pairs := genI16(2, 81)
	x := genI32(outLen+2*len(pairs), 82)
	dst := make([]int32, outLen+8)
	for i := range dst {
		dst[i] = math.MaxInt32 // sentinel
	}
	firSymValidQ15NEON(dst[:outLen], x, center, pairs)
	for i := outLen; i < len(dst); i++ {
		if dst[i] != math.MaxInt32 {
			t.Errorf("firSymValidQ15NEON wrote past end at dst[%d] = %d", i, dst[i])
		}
	}
}

// TestFIRSymValidQ15NEON_AllocFree asserts the kernel runs allocation-free, the
// repo's zero-allocation contract enforced at the kernel boundary.
func TestFIRSymValidQ15NEON_AllocFree(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	x := make([]int32, 1024)
	pairs := make([]int16, 2)
	dst := make([]int32, 1020)
	if got := testing.AllocsPerRun(100, func() { firSymValidQ15NEON(dst, x, 0x4000, pairs) }); got != 0 {
		t.Errorf("firSymValidQ15NEON allocated %v times per run, want 0", got)
	}
}

// TestFIRSymValidQ15Dispatch_ReachesNEON pins the dispatch state FIRSymValidQ15
// depends on. It is a white-box check: the NEON kernel is bit-identical to the Go
// reference by design, so a dispatcher that silently routed every call to Go would
// pass every parity test. It must not call t.Parallel(): it reads package-level
// dispatch state.
func TestFIRSymValidQ15Dispatch_ReachesNEON(t *testing.T) {
	if hasNEON != cpu.ARM64.NEON {
		t.Fatalf("hasNEON = %v but cpu.ARM64.NEON = %v: dispatch flag is not wired to CPU detection", hasNEON, cpu.ARM64.NEON)
	}
	if minNEONSymFIR > 8 {
		t.Fatalf("minNEONSymFIR = %d exceeds two vector blocks: FIRSymValidQ15 would not vectorize at the lengths it was written for", minNEONSymFIR)
	}
}
