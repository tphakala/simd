//go:build linux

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
