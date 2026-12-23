//go:build linux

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

// TestBeforeGuard_FaultsRightPastTheEnd covers no element, slices within a page and slices that
// fill one exactly. Every element has to be usable, and the byte after the last one not.
func TestBeforeGuard_FaultsRightPastTheEnd(t *testing.T) {
	perPage := os.Getpagesize() / 4
	for _, n := range []int{0, 1, 3, perPage - 1, perPage, perPage + 1} {
		s := BeforeGuard[int32](t, n)
		if len(s) != n {
			t.Fatalf("BeforeGuard(%d) has %d elements", n, len(s))
		}
		for i := range s {
			s[i]++
		}
		end := (*byte)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(s)), 4*n))
		if !faults(end) {
			t.Errorf("reading the byte after %d elements did not fault", n)
		}
	}
}

// TestAfterGuard_FaultsRightBeforeTheStart is the same check for the page in front.
func TestAfterGuard_FaultsRightBeforeTheStart(t *testing.T) {
	perPage := os.Getpagesize() / 4
	for _, n := range []int{0, 1, perPage, perPage + 1} {
		s := AfterGuard[int32](t, n)
		if len(s) != n {
			t.Fatalf("AfterGuard(%d) has %d elements", n, len(s))
		}
		for i := range s {
			s[i]++
		}
		if !faults((*byte)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(s)), -1))) {
			t.Errorf("reading the byte before %d elements did not fault", n)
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
