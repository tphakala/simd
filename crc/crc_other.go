//go:build !amd64 && !arm64

package crc

// update16 uses the scalar slice-by-16 loop on architectures without a fold kernel.
func update16(c uint16, p []byte) uint16 { return update16Go(c, p) }
