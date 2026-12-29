// Package md5 computes the MD5 hash of RFC 1321, faster than crypto/md5 on arm64.
//
// On every other architecture it uses crypto/md5. SIMD_DISABLE=neon replaces the arm64 kernel by a Go
// loop that is 3 to 5 times slower than crypto/md5.
//
// MD5 is broken as a cryptographic hash. Use this package only where a format asks for MD5 as a
// checksum, such as FLAC for its audio data, and never where someone could profit from a collision.
package md5

import "hash"

// New returns a hash that computes the MD5 checksum of what is written to it. It has only the
// methods of [hash.Hash] on every architecture: unlike the hash of crypto/md5 it is no [hash.Cloner]
// and its state cannot be marshaled. Like that one, it is not safe for concurrent use.
//
// It refuses to work where crypto/md5 does, in FIPS 140-only mode: Write returns an error and Sum
// panics.
func New() hash.Hash { return newHash() }
