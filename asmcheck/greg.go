package asmcheck

import (
	"fmt"
	"regexp"
	"strings"
)

// RegisterUse is a source line that uses the register holding the current goroutine g.
type RegisterUse struct {
	Line int    // 1-based line number
	Text string // the line, trimmed
}

// goroutineRegister is how one architecture spells the g register in source and in
// decoded WORDs.
type goroutineRegister struct {
	re     *regexp.Regexp
	decode func(uint32) (string, error) // nil: WORDs are not decoded
}

var goroutineRegisters = map[string]goroutineRegister{
	"amd64": {regexp.MustCompile(`\bg\b|\bR14B?\b`), nil},
	"arm64": {regexp.MustCompile(`\bg\b|\bR\(28\)|\b[RWwx]28\b`), Decode},
	"arm": {regexp.MustCompile(`\bg\b|\bR\(10\)|\bsl\b|\br10\b|` +
		`\bR\(?\d\)?\s*-\s*(?:R\(?1[1-5]\b|(?:SP|LR|PC)\b)|` +
		`\b(?:R\(?1[1-5]\)?|SP|LR|PC)\s*-\s*R\(?\d\b`), DecodeARM},
}

// GoroutineRegisterUses reports every line of the Go assembly source src, written for
// goarch ("amd64", "arm64" or "arm"), that uses the register holding g as an operand.
// Writing that register corrupts g: a latent crash that shows up once the function
// gains a CALL into the runtime or a stack map.
//
// Everything from // to the end of a line is ignored, so a comment may name the
// register. On arm64 and arm, every WORD $0x... statement of the line is decoded
// with Decode or DecodeARM, and its disassembly is matched together with the rest
// of the line. The names matched per goarch are:
//
//   - amd64: g, R14 and its low byte R14B. R15, which holds a GOT address only when
//     dynamically linked, is not reported. Hand-encoded BYTE directives are not
//     decoded.
//   - arm64: g, R(28), R28 and its 32-bit view W28, and x28 and w28 as the
//     disassembly spells them.
//   - arm: g, R(10), a MOVM register range that spans R10, such as [R8-R11], and sl
//     and r10 as the disassembly spells them.
//
// Each name is matched as a whole word anywhere in the source or the disassembly,
// so an identifier spelled like one, such as a parameter g or sl or a symbol ·g, is
// reported too.
//
// A WORD that does not decode is not checked; check WORDs with Verify or
// VerifyDecoded as well. GoroutineRegisterUses returns an error for any other goarch,
// so a caller cannot check nothing by mistake. Like Decode, it is not safe for
// concurrent use.
func GoroutineRegisterUses(goarch, src string) ([]RegisterUse, error) {
	reg, ok := goroutineRegisters[goarch]
	if !ok {
		return nil, fmt.Errorf("asmcheck: no goroutine register rules for goarch %q", goarch)
	}
	var uses []RegisterUse
	for i, line := range strings.Split(src, "\n") {
		code := stripAsmComment(line)
		if reg.decode != nil {
			// A line may hold several statements separated by ';'.
			for stmt := range strings.SplitSeq(code, ";") {
				if hex, _, isWord := ParseWordLine(stmt); isWord {
					if dec, err := reg.decode(hex); err == nil {
						code += "\n" + dec
					}
				}
			}
		}
		if reg.re.MatchString(code) {
			uses = append(uses, RegisterUse{Line: i + 1, Text: strings.TrimSpace(line)})
		}
	}
	return uses, nil
}
