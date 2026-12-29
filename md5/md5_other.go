//go:build !arm64

package md5

import (
	"crypto/md5"
	"hash"
)

// newHash hides the methods that the hash of crypto/md5 has besides those of hash.Hash.
func newHash() hash.Hash { return struct{ hash.Hash }{md5.New()} }
