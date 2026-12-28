//go:build !amd64 && !arm64

package crc

// minWordFoldBytes is the smallest input that goes to foldWords, which beats the table loop
// from here on an ARM1176 and from fewer bytes on faster CPUs.
const minWordFoldBytes = 384

// update16 gives a long p to foldWords and a shorter one to the table loop.
func update16(c uint16, p []byte) uint16 {
	if len(p) >= minWordFoldBytes {
		return foldWords(c, p)
	}
	return update16Go(c, p)
}
