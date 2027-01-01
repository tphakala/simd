//go:build linux && (amd64 || arm64) && !race

package steptest

import (
	"os"
	"slices"
	"testing"

	"github.com/tphakala/simd/c64"
	"github.com/tphakala/simd/cpu"
	"github.com/tphakala/simd/internal/aliastest"
)

var sink int

//go:noinline
func narrow() { sink++ }

//go:noinline
func wide(n int) {
	if n >= 16 {
		sink += 2
	}
	sink--
}

// TestWrongSpecs asserts that a spec fails as soon as one of its sizes is wrong.
func TestWrongSpecs(t *testing.T) {
	call := func(n int) {
		if n >= 8 {
			wide(n)
			return
		}
		narrow()
	}
	for spec, want := range map[string]int{
		"Go 8 wide, Go 1 narrow":             0,
		"Go 9 wide, Go 1 narrow":             1, // at 8
		"Go 7 wide, Go 1 narrow":             1, // at 7
		"Go 16 wide, Go 8 wide, Go 1 narrow": 0,
		"Go 32 wide, Go 8 wide, Go 1 narrow": 1, // 31 has run the loop of 32
	} {
		if got := problems(t, spec, call); len(got) != want {
			t.Errorf("%q: %q, want %d of them", spec, got, want)
		}
	}
}

// TestUnnamedKernel asserts that a spec fails when a kernel runs that it does not name.
func TestUnnamedKernel(t *testing.T) {
	if !cpu.X86.SSE41 && !cpu.ARM64.NEON {
		t.Skip("c64 has no kernel for this CPU, or SIMD_DISABLE masks it")
	}
	x := make([]complex64, 2)
	got := problems(t, "Go 1 narrow", func(n int) {
		narrow()
		c64.Conj(x[:n], x[:n])
	})
	if len(got) != 2 { // at the sizes 1 and 2
		t.Errorf("%q, want 2 of them", got)
	}
}

// TestGapSkips asserts that Check skips the run of a tier with a missing one behind it, and no other run.
func TestGapSkips(t *testing.T) {
	if os.Getenv("SIMD_TEST_EMULATED") == "1" {
		t.Skip("every run skips under an emulator")
	}
	first, second, third := true, false, true
	var skipped []bool
	aliastest.ForTiers(t, []aliastest.Tier{{Name: "first", Flag: &first}, {Name: "second", Flag: &second}, {Name: "third", Flag: &third}}, func(t *testing.T) {
		t.Helper()
		defer func() { skipped = append(skipped, t.Skipped()) }()
		Check(t, "narrow", "Go 1 narrow", "Go 1 narrow", func(int) { narrow() })
	})
	if want := []bool{true, false, false}; !slices.Equal(skipped, want) { // first, third, Go
		t.Errorf("skipped is %v, want %v", skipped, want)
	}
}
