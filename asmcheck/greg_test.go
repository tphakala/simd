package asmcheck

import (
	"slices"
	"strings"
	"testing"
)

func TestGoroutineRegisterUses(t *testing.T) {
	cases := []struct {
		goarch string
		line   string
		want   bool
	}{
		{"amd64", "MOVQ R14, AX", true},
		{"amd64", "MOVB AL, R14B", true},
		{"amd64", "MOVQ g, AX", true},
		{"amd64", "MOVQ R1, AX", false},
		{"amd64", "MOVQ R140, AX", false},
		{"amd64", "MOVQ R13, BX // BX (not R14) holds pos", false},

		{"arm64", "MOVD R(28), R0", true},
		{"arm64", "MOVW W28, R1", true},
		{"arm64", "WORD $0x9100079C", true},                   // decodes to add x28, x28, #0x1
		{"arm64", "WORD $0xD503201F; WORD $0x9100079C", true}, // nop, then add x28, x28, #0x1
		{"arm64", "MOVD R1, R0", false},
		{"arm64", "MOVD WORD_OFF(R0), R1 // was WORD $0x9100079C", false},
		{"arm64", "MOVD R2, R0 // R28 holds g, not used here", false},

		{"arm", "MOVW R(10), R0", true},
		{"arm", "MOVM.IA [R8-R11], (R0)", true},
		{"arm", "WORD $0xE1A0A000", true}, // decodes to mov sl, r0
		{"arm", "MOVM.IA [R0-R3], (R1)", false},
		{"arm", "MOVW R1, R0", false},
	}
	for _, c := range cases {
		// The fixture's line sits on line 2 behind leading tabs, so the case also
		// pins 1-based numbering and the trimmed text.
		src := "#include \"textflag.h\"\n\t\t" + c.line + "\n"
		uses, err := GoroutineRegisterUses(c.goarch, src)
		if err != nil {
			t.Fatalf("%s %q: %v", c.goarch, c.line, err)
		}
		var want []RegisterUse
		if c.want {
			want = []RegisterUse{{Line: 2, Text: strings.TrimSpace(c.line)}}
		}
		if !slices.Equal(uses, want) {
			t.Errorf("%s %q: got %+v, want %+v", c.goarch, c.line, uses, want)
		}
	}

	if _, err := GoroutineRegisterUses("386", "MOVL g, AX\n"); err == nil {
		t.Error("goarch 386: got nil error, want one")
	}
}
