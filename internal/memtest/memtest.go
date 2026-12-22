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
	var elem T
	size, page := n*int(unsafe.Sizeof(elem)), os.Getpagesize()
	guard := (size + page - 1) / page * page // where the guard page starts
	mem, err := syscall.Mmap(-1, 0, guard+page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		tb.Fatalf("mmap: %v", err)
	}
	tb.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			tb.Errorf("munmap: %v", err)
		}
	})
	if err := syscall.Mprotect(mem[guard:], syscall.PROT_NONE); err != nil {
		tb.Fatalf("mprotect: %v", err)
	}
	return unsafe.Slice((*T)(unsafe.Pointer(&mem[guard-size])), n)
}

// Offset returns n zeroed elements that start off bytes past a word boundary. On 32-bit ARM a
// load or a store of several registers faults there unless off is a multiple of four.
func Offset[T any](n, off int) []T {
	var elem T
	words := make([]uint32, (n*int(unsafe.Sizeof(elem))+off)/4+1)
	return unsafe.Slice((*T)(unsafe.Add(unsafe.Pointer(&words[0]), off)), n)
}
