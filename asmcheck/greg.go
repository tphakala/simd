package asmcheck

import (
	"fmt"
	"regexp"
	"strings"

	"golang.org/x/arch/x86/x86asm"
)

// RegisterUse is a source line that uses the register holding the current goroutine g.
type RegisterUse struct {
	Line int    // 1-based line number
	Text string // the line, trimmed
}

// goroutineRegister is how one architecture spells the g register in source and in
// disassembly, and how the hand encodings on a line of code are disassembled.
type goroutineRegister struct {
	re     *regexp.Regexp
	decode func(code string) (string, error)
}

var goroutineRegisters = map[string]goroutineRegister{
	"amd64":     {regexp.MustCompile(`\bg\b|\bR14B?\b`), decodeBytes},
	goarchARM64: {regexp.MustCompile(`\bg\b|\bR\(28\)|\b[RWwx]28\b`), decodeWords(Decode)},
	"arm": {regexp.MustCompile(`\bg\b|\bR\(10\)|\bsl\b|\br10\b|` +
		`\bR\(?\d\)?\s*-\s*(?:R\(?1[1-5]\b|(?:SP|LR|PC)\b)|` +
		`\b(?:R\(?1[1-5]\)?|SP|LR|PC)\s*-\s*R\(?\d\b`), decodeWords(DecodeARM)},
}

// parenSpaceRe matches a parenthesis with the spaces around it, which the assembler skips.
var parenSpaceRe = regexp.MustCompile(`\s*([()])\s*`)

// decodeWords returns a function that disassembles the WORDs in a line of code with decode.
// It leaves out a WORD that does not decode.
func decodeWords(decode func(uint32) (string, error)) func(string) (string, error) {
	return func(code string) (string, error) {
		var text strings.Builder
		for _, d := range ScanSource(code) {
			if d.Err != nil {
				return "", d.Err
			}
			if dec, err := decode(d.Hex); err == nil {
				text.WriteString("\n" + dec)
			}
		}
		return text.String(), nil
	}
}

// x86LongMode is the mode of x86asm for amd64.
const x86LongMode = 64

// decodeBytes disassembles the BYTE directives in a line of code, which have to be one
// instruction.
//
// x86asm gives no error for some input that it cannot read. It returns only a prefix of the
// instruction (ADCX), leaves out the operand (RDRAND), or takes a VEX instruction that ends
// before its ModR/M byte. The conditions on the length and on the operand, and the zero
// byte added behind the instruction, turn these into errors.
func decodeBytes(code string) (string, error) {
	var run []byte
	for _, m := range handEncodingRe.FindAllStringSubmatch(code, -1) {
		v, err := encodedValue(m, mnemBYTE, byteBits)
		if err != nil {
			return "", err
		}
		run = append(run, byte(v))
	}
	if run == nil {
		return "", nil
	}
	for _, gap := range handEncodingRe.Split(code, -1)[1:len(run)] {
		if stmt := strings.Trim(gap, "; \t"); stmt != "" {
			return "", fmt.Errorf("%s stands between BYTE directives", stmt)
		}
	}
	inst, err := x86asm.Decode(append(run, 0), x86LongMode)
	if err != nil || inst.Len != len(run) || inst.Args[0] == nil {
		return "", fmt.Errorf("the bytes % x do not decode as one instruction with operands", run)
	}
	return "\n" + x86asm.GoSyntax(inst, 0, nil), nil
}

// registerCode strips quoted text before looking for line and block comments.
// Keep actual comments intact for upperStripLine: unlike the x86 ISA scanners,
// the register check deliberately rejects even a block comment on one line.
func registerCode(raw string, line int) (string, error) {
	code := x86NoiseRe.ReplaceAllStringFunc(raw, func(s string) string {
		switch s[0] {
		case '"':
			return `""`
		case '\'':
			return `''`
		default:
			return s
		}
	})
	return upperStripLine(code, line)
}

// GoroutineRegisterUses reports every line of the Go assembly source src, written for
// goarch ("amd64", "arm64" or "arm"), that uses the register holding g as an operand.
// Writing that register corrupts g: a latent crash that shows up once the function
// gains a CALL into the runtime or a stack map.
//
// Text in double-quoted strings and single-quoted characters is ignored, as is
// everything from an unquoted // to the end of a line. The WORD directives of a
// line on arm64 and arm, and its BYTE directives on amd64, are decoded, and the
// disassembly is matched together with the rest of the line. The names matched
// per goarch are:
//
//   - amd64: g, R14 and its low byte R14B. R15, which holds a GOT address only when
//     dynamically linked, is not reported.
//   - arm64: g, R(28), R28 and its 32-bit view W28, and x28 and w28 as the
//     disassembly spells them.
//   - arm: g, R(10), a MOVM register range that spans R10, such as [R8-R11], and sl
//     and r10 as the disassembly spells them.
//
// Each name is matched as a whole word anywhere in the source or the disassembly,
// so an identifier spelled like one, such as a parameter g or sl or a symbol ·g, is
// reported too.
//
// GoroutineRegisterUses returns an error that names the line for a block comment and for
// a hand encoding that it cannot read: an operand that is not an integer literal, a
// directive other than BYTE on amd64 or WORD on arm64 and arm, and on amd64 a line whose
// BYTE directives are not one instruction with operands. A WORD that does not decode is
// not checked; check WORDs with Verify or VerifyDecoded as well. Any other goarch is an
// error too, so a caller cannot check nothing by mistake. Like Decode, it is not safe for
// concurrent use.
func GoroutineRegisterUses(goarch, src string) ([]RegisterUse, error) {
	reg, ok := goroutineRegisters[goarch]
	if !ok {
		return nil, fmt.Errorf("asmcheck: no goroutine register rules for goarch %q", goarch)
	}
	var uses []RegisterUse
	for i, line := range strings.Split(src, "\n") {
		code, err := registerCode(line, i+1)
		if err != nil {
			return nil, err
		}
		decoded, err := reg.decode(code)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", i+1, err)
		}
		if reg.re.MatchString(parenSpaceRe.ReplaceAllString(code, "$1") + decoded) {
			uses = append(uses, RegisterUse{Line: i + 1, Text: strings.TrimSpace(line)})
		}
	}
	return uses, nil
}
