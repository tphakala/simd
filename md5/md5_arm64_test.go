//go:build arm64

package md5

import (
	"bytes"
	"crypto/fips140"
	"crypto/md5"
	"encoding/binary"
	"os"
	"os/exec"
	"testing"
)

// TestWrite_WithoutKernel runs the Go reference, as SIMD_DISABLE does. The other tests run the kernel.
func TestWrite_WithoutKernel(t *testing.T) {
	defer func(old bool) { hasNEON = old }(hasNEON)
	hasNEON = false
	p, h := testData(300), New()
	h.Write(p)
	if got, want := h.Sum(nil), md5.Sum(p); !bytes.Equal(got, want[:]) {
		t.Errorf("Sum = %x, want %x", got, want)
	}
}

// TestSum_LongMessage starts from the state behind 4 GiB instead of writing them. The length in bits
// passes 32 bits at 512 MiB, which is less than an hour of CD audio.
func TestSum_LongMessage(t *testing.T) {
	var d digest
	d.Reset()
	d.size = 1 << 32
	want := d.state
	last := [md5.BlockSize]byte{0: 0x80, lengthOffset + 4: 1 << 3} // 1<<35 bits, the lowest byte first
	blocks(&want, last[:])
	wantSum, err := binary.Append(nil, binary.LittleEndian, want)
	if got := d.Sum(nil); err != nil || !bytes.Equal(got, wantSum) {
		t.Errorf("Sum = %x, want %x, %v", got, wantSum, err)
	}
}

// TestNew_FIPS140Only asserts that Write and Sum refuse MD5 where crypto/md5 does, and that they check
// at each call, not in New. GODEBUG is read when a process starts, so the test runs itself again.
func TestNew_FIPS140Only(t *testing.T) {
	const godebug = "fips140=only"
	if os.Getenv("GODEBUG") != godebug {
		cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^"+t.Name()+"$", "-test.timeout=1m")
		cmd.Env = append(os.Environ(), "GODEBUG="+godebug, "GORACE=atexit_sleep_ms=0")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		return
	}
	h := New()
	fips140.WithoutEnforcement(func() {
		if _, err := h.Write([]byte("abc")); err != nil {
			t.Errorf("Write without enforcement: %v", err)
		}
		h.Sum(nil) // panics if Sum decides by anything but the enforcement
	})
	if _, err := h.Write([]byte("abc")); err == nil {
		t.Error("Write did not fail")
	}
	defer func() {
		if recover() == nil {
			t.Error("Sum did not panic")
		}
	}()
	h.Sum(nil)
}
