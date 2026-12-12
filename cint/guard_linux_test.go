package cint

import (
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns n zero elements that end right before an unreadable page (atEnd) or
// start right after one. A read outside the slice faults even when its value is thrown
// away, which values planted around the slice do not show.
func guarded[T any](t *testing.T, n int, atEnd bool) []T {
	t.Helper()
	page := syscall.Getpagesize()
	size := n * int(unsafe.Sizeof(*new(T)))
	body := (size + page - 1) / page * page
	mem, err := syscall.Mmap(-1, 0, body+2*page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatalf("mmap: %v", err)
	}
	t.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			t.Errorf("munmap: %v", err)
		}
	})
	for _, guard := range [][]byte{mem[:page], mem[page+body:]} {
		if err := syscall.Mprotect(guard, syscall.PROT_NONE); err != nil {
			t.Fatalf("mprotect: %v", err)
		}
	}
	off := page
	if atEnd {
		off += body - size
	}
	return unsafe.Slice((*T)(unsafe.Pointer(&mem[off])), n)
}

// TestButterflyStages_GuardPages runs every stage with x and tw against an unreadable
// page. The twiddles are zero, so on arm64 the NEON kernels run.
func TestButterflyStages_GuardPages(t *testing.T) {
	const blocks = 3
	for _, atEnd := range []bool{false, true} {
		for _, s := range allStages {
			for _, m := range s.runLens(1, 3, 4, 8, 12) {
				for n := 1; n <= blocks; n++ {
					s.run(guarded[int32](t, 2*s.radix*m*n, atEnd), guarded[int16](t, 2*(s.radix-1)*m, atEnd))
				}
			}
		}
	}
}

// TestRotations_GuardPages runs every rotation with each of its slices against an
// unreadable page. Twiddles and indices are zero, so the kernels run on every target. The
// low end matters for the rotations that read or write a slice from its end.
func TestRotations_GuardPages(t *testing.T) {
	for _, atEnd := range []bool{false, true} {
		for _, rot := range allRotations {
			for _, n := range []int{1, 3, 4, 8, 12, 13, 16} {
				for _, stride := range rot.strides(1, 3) {
					lenDst, lenA := rot.lens(2*n, stride)
					rot.run(guarded[int32](t, lenDst, atEnd), &rotArgs{
						a:      guarded[int32](t, lenA, atEnd),
						tw:     guarded[int16](t, 2*n, atEnd),
						perm:   guarded[int16](t, n, atEnd),
						stride: stride,
					})
				}
			}
		}
	}
}
