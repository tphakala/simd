//go:build linux || darwin

package memtest

import (
	"os"
	"runtime/debug"
	"testing"
	"unsafe"
)

var (
	sink    byte
	escaped []int16
)

// TestGuarded_FaultsNextToTheSlice covers no element, slices within a page and slices that fill one
// exactly. Every element has to be usable, and the byte next to the elements that touch the page not.
func TestGuarded_FaultsNextToTheSlice(t *testing.T) {
	perPage := os.Getpagesize() / 4
	for _, side := range Sides {
		for _, n := range []int{0, 1, 3, perPage - 1, perPage, perPage + 1} {
			s := Guarded[int32](t, side, n)
			if len(s) != n {
				t.Fatalf("%d elements %s the page: got %d", n, side, len(s))
			}
			for i := range s {
				s[i]++
			}
			for _, part := range [][]int32{s, Touching(s, side, (n+1)/2), Touching(s, side, 0)} {
				outside := -1
				if side == Before {
					outside = 4 * len(part)
				}
				if !faults((*byte)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(part)), outside))) {
					t.Errorf("reading the byte next to %d of %d elements %s the page did not fault", len(part), n, side)
				}
			}
		}
	}
}

// TestOffset checks the address and that the last element is still inside the allocation.
func TestOffset(t *testing.T) {
	for _, n := range []int{1, 2, 3} {
		for off := range 5 {
			s := Offset[int16](n, off)
			if got := int(uintptr(unsafe.Pointer(&s[0])) % 4); len(s) != n || got != off%4 {
				t.Errorf("Offset(%d, %d) has %d elements and starts %d bytes past a word", n, off, len(s), got)
			}
			// On the heap, the pointer check of a race build stops at a slice that is longer
			// than its allocation.
			escaped = s
		}
	}
}

// faults reports whether reading *p is a memory fault.
func faults(p *byte) (faulted bool) {
	defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
	defer func() { faulted = recover() != nil }()
	sink = *p
	return false
}
