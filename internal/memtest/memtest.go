//go:build linux || darwin

// Package memtest gives tests slices in places where a wrong load or store faults.
package memtest

import (
	"os"
	"syscall"
	"testing"
	"unsafe"
)

// BeforeGuard returns n zeroed elements followed by a page that can be neither read nor
// written. A kernel that loads past the end of its input and drops the value still returns the
// right result, so only a fault shows the read. The memory is unmapped when the test ends.
func BeforeGuard[T any](tb testing.TB, n int) []T {
	tb.Helper()
	mem, size, page := guarded[T](tb, n)
	return unsafe.Slice((*T)(unsafe.Pointer(&mem[len(mem)-page-size])), n)
}

// AfterGuard is BeforeGuard with the guard page in front of the elements.
func AfterGuard[T any](tb testing.TB, n int) []T {
	tb.Helper()
	mem, _, page := guarded[T](tb, n)
	return unsafe.Slice((*T)(unsafe.Pointer(&mem[page])), n)
}

// Side is the place of a slice next to a guard page.
type Side string

// The two places, as from [BeforeGuard] and from [AfterGuard].
const (
	Before Side = "before"
	After  Side = "after"
)

// Sides is for a test that puts its slices on one side of a guard page and then on the other.
var Sides = []Side{Before, After}

// Guarded returns n zeroed elements on the given side of a guard page.
func Guarded[T any](tb testing.TB, side Side, n int) []T {
	tb.Helper()
	if side == Before {
		return BeforeGuard[T](tb, n)
	}
	return AfterGuard[T](tb, n)
}

// Touching returns the n elements of s, a slice from [Guarded], that are next to the page.
func Touching[T any](s []T, side Side, n int) []T {
	if side != Before {
		return s[:n]
	}
	if n == 0 && len(s) > 0 {
		// s[len(s):] points at s[0], because Go does not move the pointer of a slice without capacity.
		last := &s[len(s)-1]
		return unsafe.Slice((*T)(unsafe.Add(unsafe.Pointer(last), unsafe.Sizeof(*last))), 0)
	}
	return s[len(s)-n:]
}

// guarded maps enough pages for n elements between two guard pages. It returns the whole
// mapping, the size of the elements and the size of a page.
func guarded[T any](tb testing.TB, n int) (mem []byte, size, page int) {
	tb.Helper()
	var elem T
	size, page = n*int(unsafe.Sizeof(elem)), os.Getpagesize()
	data := (size + page - 1) / page * page
	mem, err := syscall.Mmap(-1, 0, page+data+page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		tb.Fatalf("mmap: %v", err)
	}
	tb.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			tb.Errorf("munmap: %v", err)
		}
	})
	for _, guard := range [][]byte{mem[:page], mem[page+data:]} {
		if err := syscall.Mprotect(guard, syscall.PROT_NONE); err != nil {
			tb.Fatalf("mprotect: %v", err)
		}
	}
	return mem, size, page
}

// Offset returns n zeroed elements that start off bytes past a word boundary. On 32-bit ARM a
// load or a store of several registers faults there unless off is a multiple of four.
func Offset[T any](n, off int) []T {
	var elem T
	words := make([]uint32, (n*int(unsafe.Sizeof(elem))+off)/4+1)
	return unsafe.Slice((*T)(unsafe.Add(unsafe.Pointer(&words[0]), off)), n)
}
