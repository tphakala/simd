//go:build linux && arm.6

package i16

import (
	"fmt"
	"runtime"
	"testing"
	"unsafe"

	"github.com/tphakala/simd/internal/aliastest"
	"github.com/tphakala/simd/internal/memtest"
)

// offsetI16 returns n random elements starting off bytes past a word boundary.
func offsetI16(n, off int, seed uint32) []int16 {
	s := memtest.Offset[int16](n, off)
	copy(s, genI16(n, seed))
	return s
}

// TestARMv6Kernels_ByteOffsets runs the kernels on operands at every offset from a word
// boundary. Two elements make a word, so half of all slices are not word aligned, and
// unsafe can make one that starts on an odd byte. A MOVM would fault on either.
func TestARMv6Kernels_ByteOffsets(t *testing.T) {
	for _, n := range dotLengths[1:] { // XCorr stops an empty x
		for offA := range 4 {
			a := offsetI16(n, offA, 121)
			if got, want := maxAbsI16(a), maxAbsGo(a); got != want {
				t.Fatalf("maxAbsI16 n=%d offset %d: got %d, want %d", n, offA, got, want)
			}
			for offB := range 4 {
				b := offsetI16(n+4, offB, 122)
				if got, want := dotI16(a, b), dotOracle(a, b); got != want {
					t.Fatalf("dotI16 n=%d offsets %d, %d: got %d, want %d", n, offA, offB, got, want)
				}
				for _, shift := range dotShifts {
					if got, want := dotShiftedI16(a, b, shift), dotShiftedOracle(a, b, shift); got != want {
						t.Fatalf("dotShiftedI16 n=%d offsets %d, %d shift=%d: got %d, want %d", n, offA, offB, shift, got, want)
					}
				}
				dst := memtest.Offset[int32](5, offB)
				xcorrI16(dst, a, b)
				equalI32(t, fmt.Sprintf("xcorrI16 n=%d offsets %d, %d", n, offA, offB), dst, xcorrOracle(make([]int32, 5), a, b))
			}
		}
	}
}

// atDepth calls f below depth stack frames of 128 bytes and more.
//
//go:noinline
func atDepth(depth int, f func()) {
	var frame [128]byte
	if depth > 0 {
		atDepth(depth-1, f)
	} else {
		f()
	}
	runtime.KeepAlive(&frame)
}

// TestXCorr_StackMovesInReference has the runtime move the stack while a Go function works
// on the arguments of a kernel: xcorrRest for the lags left over, and xcorrGo when the
// kernels are off. The slices live on that stack, so the runtime has to find their pointers
// in the argument slots as the caller left them. A few of the depths use up the stack so far
// that XCorr is where it has to grow.
func TestXCorr_StackMovesInReference(t *testing.T) {
	x, y := [24]int16(genI16(24, 145)), [30]int16(genI16(30, 146))
	want := [7]int32(xcorrOracle(make([]int32, 7), x[:], y[:]))
	aliastest.ForGate(t, &hasARMv6, "ARMv6", func(t *testing.T) {
		t.Helper()
		moves := 0
		for depth := range 120 {
			var got [7]int32
			var moved bool
			done := make(chan struct{})
			go func() {
				defer close(done)
				atDepth(depth, func() {
					x, y, dst := x, y, [7]int32{} // on the stack of this goroutine
					before := uintptr(unsafe.Pointer(&dst))
					XCorr(dst[:], x[:], y[:])
					got, moved = dst, uintptr(unsafe.Pointer(&dst)) != before
				})
			}()
			<-done
			if got != want {
				t.Fatalf("depth %d: got %v, want %v", depth, got, want)
			}
			if moved {
				moves++
			}
		}
		if moves == 0 {
			t.Error("the stack did not move during any call")
		}
	})
}
