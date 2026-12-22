//go:build linux && arm.6

package i16

import (
	"fmt"
	"runtime"
	"slices"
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

// TestXCorr_LongCallCanBeStopped stops the world while a call for many lags runs, as the garbage
// collector does. That has to wait until the goroutine reaches a stack check or a signal finds
// it in Go code. In a call that runs assembly nearly all the time and has no such check, every
// lag is written by then.
func TestXCorr_LongCallCanBeStopped(t *testing.T) {
	const lags, untouched = 1 << 12, 1
	// y is 0, and so is every result.
	x, y, dst := genI16(4800, 147), make([]int16, lags+4799), make([]int32, lags)
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(2)) // the call and this goroutine at once
	const calls = 5
	stopped := 0
	for range calls {
		for i := range dst {
			dst[i] = untouched
		}
		done := make(chan struct{})
		go func() {
			defer close(done)
			XCorr(dst, x, y)
		}()
		for !slices.Contains(dst, 0) { // until the call has started
			select {
			case <-done:
				if !slices.Contains(dst, 0) {
					t.Fatal("the call wrote nothing")
				}
			default:
				runtime.Gosched()
			}
		}
		var stats runtime.MemStats
		runtime.ReadMemStats(&stats) // stops the world
		if slices.Contains(dst, untouched) {
			stopped++
		}
		<-done
	}
	// A busy machine can finish a call before the world stops, and a signal can arrive at the
	// right moment, but neither happens most of the time.
	if stopped <= calls/2 {
		t.Errorf("the world stopped during %d of %d calls", stopped, calls)
	}
}

// TestXCorr_LagsAroundParts covers lag counts around one and two parts of xcorrLong. dst or y has
// room for more lags, up to more than another part, and the other one sets the limit.
func TestXCorr_LagsAroundParts(t *testing.T) {
	x := genI16(11, 148)
	const part = xcorrMaxLags
	for _, m := range []int{part - 1, part, part + 1, part + 4, 2*part - 1, 2 * part, 2*part + 1, 2*part + 7} {
		for _, more := range []struct{ dst, y int }{{0, 0}, {3, 0}, {part + 44, 0}, {0, part + 44}} {
			y, dst, want := genI16(len(x)+m-1+more.y, 149), make([]int32, m+more.dst), make([]int32, m+more.dst)
			for k := range m {
				want[k] = dotOracle(x, y[k:])
			}
			XCorr(dst, x, y)
			equalI32(t, fmt.Sprintf("%d lags, room for more %+v", m, more), dst, want)
		}
	}
}
