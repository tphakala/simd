//go:build linux && arm.6

package cint

import (
	"fmt"
	"slices"
	"testing"
	"unsafe"

	"github.com/tphakala/simd/cpu"
)

// TestMulDispatch_ReachesARMv6 pins the flag and the threshold the dispatcher of Mul
// compares with. The kernel is bit-identical to mulGo, so no parity test fails when one
// of these sends every call to Go. TestArmKernelDispatchRequiresARMv6 in the root
// package checks that the dispatcher tests the flag. It must not call t.Parallel(): it
// reads package-level dispatch state.
func TestMulDispatch_ReachesARMv6(t *testing.T) {
	if hasARMv6 != cpu.ARM.ARMv6 {
		t.Fatalf("hasARMv6 = %v but cpu.ARM.ARMv6 = %v: dispatch flag is not wired to the cpu package", hasARMv6, cpu.ARM.ARMv6)
	}
	if minARMv6Mul > 2*4 {
		t.Fatalf("minARMv6Mul = %d lanes: short calls would run the Go loop", minARMv6Mul)
	}
}

// TestMulARMv6_Parity calls the kernel directly, so it keeps covering the assembly,
// and the lengths below the dispatch cut, whatever the threshold is. checkMul
// compares with both the Go reference and the arbitrary-precision oracle.
func TestMulARMv6_Parity(t *testing.T) {
	for _, n := range evenLengths {
		a, tw := genI32(n, 101), genI16(n, 102)
		plantExtremes(a, tw)
		dst := make([]int32, n)
		mulARMv6(dst, a, tw)
		checkMul(t, "mulARMv6", false, dst, a, tw)
	}
}

// TestButterflyARMv6_Parity runs the stage kernels on an x at every byte offset from a
// word boundary, where a MOVM would fault, and on a tw at a halfword boundary, where a
// []int16 often starts.
func TestButterflyARMv6_Parity(t *testing.T) {
	kernels := []stageKernel{
		{"butterfly4x1ARMv6", stage4x1, noTwiddles(butterfly4x1ARMv6)},
		{"butterfly2x4ARMv6", stage2x4, noTwiddles(butterfly2x4ARMv6)},
		{"butterfly3ARMv6", stage3, butterfly3ARMv6},
		{"butterfly4ARMv6", stage4, butterfly4ARMv6},
		{"butterfly5ARMv6", stage5, butterfly5ARMv6},
	}
	checkKernels(t, kernels, 1, 3, 4, 5, 8, 12)
	for off := 1; off < 4; off++ {
		moved := slices.Clone(kernels)
		for i, k := range kernels {
			moved[i].name = fmt.Sprintf("%s at byte offset %d", k.name, off)
			moved[i].run = func(x []int32, tw []int16, m int) {
				buf := make([]int32, len(x)+1)
				at := unsafe.Slice((*int32)(unsafe.Add(unsafe.Pointer(&buf[0]), off)), len(x))
				copy(at, x)
				k.run(at, append(make([]int16, 1, len(tw)+1), tw...)[1:], m)
				copy(x, at)
			}
		}
		checkKernels(t, moved, 1, 4)
	}
}

// TestRotationsARMv6_Parity runs the rotation kernels on dst and a at every byte offset
// from a word boundary and on a tw at a halfword boundary, as TestButterflyARMv6_Parity
// does.
func TestRotationsARMv6_Parity(t *testing.T) {
	if !hasARMv6 {
		t.Skip("the ARMv6 kernels are masked")
	}
	for off := range 4 {
		// moved calls f with copies of dst, a and tw off their boundaries.
		moved := func(dst, a []int32, tw []int16, f func(dst, a []int32, tw []int16)) {
			at := func(x []int32) []int32 {
				buf := make([]int32, len(x)+1)
				return unsafe.Slice((*int32)(unsafe.Add(unsafe.Pointer(&buf[0]), off)), len(x))
			}
			d, s := at(dst), at(a)
			copy(d, dst)
			copy(s, a)
			f(d, s, append(make([]int16, 1, len(tw)+1), tw...)[1:])
			copy(dst, d)
		}
		k := &rotationKernels{
			name: fmt.Sprintf("ARMv6, byte offset %d,", off), group: 1,
			pre: func(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32) {
				moved(dst, a, tw, func(dst, a []int32, tw []int16) {
					done, peak = mdctPreRotateARMv6(dst, a, tw, perm, scale)
				})
				return done, peak
			},
			invPre: func(dst, a []int32, tw, perm []int16, stride, shift int) (done int) {
				moved(dst, a, tw, func(dst, a []int32, tw []int16) {
					done = imdctPreRotateARMv6(&dst[0], &a[0], &a[len(a)-1], tw, perm, bytesPerComplex*stride, shift)
				})
				return done
			},
			post: func(dst, a []int32, tw []int16, stride, shift int, inverse bool) {
				moved(dst, a, tw, func(dst, a []int32, tw []int16) {
					p, q, step := &dst[0], &dst[len(dst)-1], bytesPerComplex*stride
					if inverse {
						p, q, step = q, p, -step
					}
					postRotateARMv6(p, q, &a[0], tw, step, shift)
				})
			},
		}
		k.check(t, []int{1, 2, 3, 8}, []int{1, 3})
	}
}
