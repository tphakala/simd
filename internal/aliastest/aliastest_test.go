package aliastest

import (
	"fmt"
	"path"
	"slices"
	"testing"
)

// TestForTiers asserts that ForTiers clears the flags from the best one down, skips one the host
// does not have, and has set the others again when it returns. A flag that is still cleared then
// would let a second sweep in the same test, and every later test, run on the Go code only.
func TestForTiers(t *testing.T) {
	best, missing, base := true, false, true
	var got []string
	ForTiers(t, []Tier{{"best", &best}, {"missing", &missing}, {"base", &base}}, func(t *testing.T) {
		t.Helper()
		got = append(got, fmt.Sprintln(path.Base(t.Name()), best, missing, base))
	})
	want := []string{"best true false true\n", "base false false true\n", "Go false false false\n"}
	if !slices.Equal(got, want) {
		t.Errorf("runs = %q, want %q", got, want)
	}
	if !best || missing || !base {
		t.Errorf("flags after the sweep = %v %v %v, want true false true", best, missing, base)
	}
}
