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
		{"amd64", "MOVQ R15, AX", false},
		{"amd64", "MOVQ R13, BX // BX (not R14) holds pos", false},
		{"amd64", `DATA ·s+0(SB)/8, $"//"; MOVQ R14, AX`, true},
		{"amd64", `DATA ·s+0(SB)/8, $"R14"; MOVQ R13, AX`, false},
		{"amd64", `DATA ·s+0(SB)/8, $"\"//"; MOVQ R14, AX`, true},
		{"amd64", `DATA ·s+0(SB)/8, $"/* */"; MOVQ R14, AX`, true},
		{"amd64", `DATA ·s+0(SB)/8, $"BYTE R14"; MOVQ R13, AX`, false},
		{"amd64", `DATA ·s+0(SB)/8, $"//"; MOVQ R13, AX // R14`, false},
		{"amd64", `DATA ·s+0(SB)/8, $"//"; BYTE $0x49; BYTE $0x89; BYTE $0xC6`, true},
		{"amd64", `MOVQ $'g', AX`, false},
		{"amd64", `MOVQ R13, AX // "/*" R14`, false},
		{"amd64", "BYTE $0x49; BYTE $0x89; BYTE $0xC6 // MOVQ AX, R14", true},
		{"amd64", "BYTE $0x41; BYTE $0x89; BYTE $0xC6 // MOVL AX, R14", true},
		{"amd64", "BYTE $0xC4; BYTE $0x42; BYTE $0x78; BYTE $0xF2; BYTE $0xF1 // ANDNL R9, AX, R14", true},
		{"amd64", "BYTE $0x48; BYTE $0x89; BYTE $0xC3 // MOVQ AX, BX", false},
		{"amd64", "loop: BYTE $0x48; BYTE $0x89; BYTE $0xC3; RET", false},
		{"amd64", "BYTE $0xC4; BYTE $0xE2; BYTE $0x41; BYTE $0x50; BYTE $0xE8 // VPDPBUSD X0, X7, X5", false},

		{"arm64", "MOVD R(28), R0", true},
		{"arm64", "MOVD R28, R0", true},
		{"arm64", "MOVD R ( 28 ), R0", true},
		{"arm64", "MOVD g, R0", true},
		{"arm64", "MOVW W28, R1", true},
		{"arm64", "WORD $0x9100079C", true},                   // decodes to add x28, x28, #0x1
		{"arm64", "WORD $0xD503201F; WORD $0x9100079C", true}, // nop, then add x28, x28, #0x1
		{"arm64", "WORD $0x2A1C03E1", true},                   // decodes to mov w1, w28
		{"arm64", "MOVD R1, R0", false},
		{"arm64", "MOVD R280, R0", false},
		{"arm64", "WORD $0xAA0103E0", false}, // decodes to mov x0, x1
		{"arm64", "MOVD WORD_OFF(R0), R1 // was WORD $0x9100079C", false},
		{"arm64", "MOVD R2, R0 // R28 holds g, not used here", false},
		{"arm64", `DATA ·s+0(SB)/8, $"//"; MOVD R28, R0`, true},
		{"arm64", `DATA ·s+0(SB)/8, $"R28"; MOVD R1, R0`, false},
		{"arm64", `DATA ·s+0(SB)/8, $"//"; WORD $0x9100079C`, true},

		{"arm", "MOVW R(10), R0", true},
		{"arm", "MOVW R ( 10 ), R0", true},
		{"arm", "MOVW g, R0", true},
		{"arm", "MOVM.IA [R8-R11], (R0)", true},
		{"arm", "MOVM.IA [R( 8 )-R( 11 )], (R0)", true},
		{"arm", "MOVM.IA [R12-R9], (R0)", true},
		{"arm", "MOVM.IA.W (R13), [R4-LR]", true},
		{"arm", "MOVM.IA [R8-PC], (R0)", true},
		{"arm", "MOVM.IA [R8-SP], (R0)", true},
		{"arm", "MOVM.IA [LR-R4], (R0)", true},
		{"arm", "MOVM.IA.W (R13), [R4-R9, LR]", false},
		{"arm", "WORD $0xE1A0A000", true}, // decodes to mov sl, r0
		{"arm", "MOVM.IA [R0-R3], (R1)", false},
		{"arm", "MOVW R1, R0", false},
		{"arm", "MOVW R1, R0 // g lives in R10", false},
		{"arm", `DATA ·s+0(SB)/8, $"//"; MOVW R(10), R0`, true},
		{"arm", `DATA ·s+0(SB)/8, $"R10"; MOVW R1, R0`, false},
		{"arm", `DATA ·s+0(SB)/8, $"//"; WORD $0xE1A0A000`, true},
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

	// Every use in a file is reported, on the first line and on a last line with
	// no trailing newline too.
	src := "MOVQ R14, AX\n\tMOVQ R1, BX\n\tMOVB AL, R14B\n\tRET\n\tMOVQ g, CX"
	uses, err := GoroutineRegisterUses("amd64", src)
	want := []RegisterUse{{1, "MOVQ R14, AX"}, {3, "MOVB AL, R14B"}, {5, "MOVQ g, CX"}}
	if err != nil || !slices.Equal(uses, want) {
		t.Errorf("multi-line source: got %+v, %v, want %+v", uses, err, want)
	}

	for _, goarch := range []string{"386", "", "AMD64"} {
		if uses, err := GoroutineRegisterUses(goarch, "MOVL g, AX\n"); err == nil || uses != nil {
			t.Errorf("goarch %q: got %+v, %v, want nil and an error", goarch, uses, err)
		}
	}
}

// TestGoroutineRegisterUsesUnreadable covers what the check cannot read. It has to be an error that
// names the line, because the register could be in it.
func TestGoroutineRegisterUsesUnreadable(t *testing.T) {
	const undecodable = "the bytes "
	for _, c := range []struct{ goarch, line, reason string }{
		{"amd64", "BYTE $0x49; BYTE $0x89", undecodable},                                     // an instruction cut short
		{"amd64", "BYTE $0xC4; BYTE $0x62; BYTE $0xE0; BYTE $0xF2", undecodable},             // VEX without its ModR/M byte
		{"amd64", "BYTE $0x49; BYTE $0x0F; BYTE $0xC7; BYTE $0xF6", undecodable},             // RDRAND R14, decoded without the operand
		{"amd64", "BYTE $0x48; BYTE $0x89; BYTE $0xC3; BYTE $0x48; BYTE $0xF7", undecodable}, // more than one instruction
		{"amd64", "BYTE $0x41; POPQ SI; BYTE $0x89; BYTE $0xC3", "POPQ SI stands between"},   // POPQ R14 for the assembler
		{"amd64", "BYTE $(0x48+1); BYTE $0x89; BYTE $0xC6", "operand "},
		{"amd64", "LONG $0x00C68949", "LONG is not decoded"},
		{"amd64", "QUAD $0x00C68949", "QUAD is not decoded"},
		{"arm64", "WORD $(0x91000000 | 0x79C)", "operand "},
		{"arm64", "/* a // b */ MOVD R1, R28", "block comments"},
		{"amd64", `DATA ·s+0(SB)/8, $"//"; /* a */ MOVQ R14, AX`, "block comments"},
		{"arm64", `DATA ·s+0(SB)/8, $"//"; /* a */ MOVD R28, R0`, "block comments"},
		{"arm", `DATA ·s+0(SB)/8, $"//"; /* a */ MOVW R(10), R0`, "block comments"},
	} {
		uses, err := GoroutineRegisterUses(c.goarch, "\n"+c.line+"\n")
		if err == nil || !strings.HasPrefix(err.Error(), "line 2: "+c.reason) {
			t.Errorf("%s %q: got %+v, %v, want an error for line 2 that starts with %q", c.goarch, c.line, uses, err, c.reason)
		}
	}
}
