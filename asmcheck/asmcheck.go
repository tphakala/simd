// Package asmcheck validates hand-written Go assembly.
//
// Five independent checks live here. Hand-encoded ARM64 and 32-bit ARM WORD
// directives are decoded and compared against the instruction their comment claims,
// using the same disassemblers go tool objdump uses. AMD64 kernels are classified by
// the x86 SIMD feature level their instructions require, so a kernel's body cannot
// outrun the CPU feature its dispatch guard demands. AMD64 kernels are also checked
// for legacy SSE instructions, and returns, reached while the YMM/ZMM upper state
// may be dirty (ScanX86UpperState). AMD64, ARM64 and 32-bit ARM sources are checked
// for operands that use the register holding the current goroutine g
// (GoroutineRegisterUses). The Go code of a package is checked for uses of its AMD64 and
// ARM64 kernels that are not behind a test of the CPU features the kernel needs, and for
// kernels that never run (CheckDispatch).
//
// All five are pure source analysis, so they run on any architecture with no ARM
// or x86 hardware.
package asmcheck

import (
	"encoding/binary"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"golang.org/x/arch/arm/armasm"
	"golang.org/x/arch/arm64/arm64asm"
)

// goarchARM64 is the GOARCH of ARM64.
const goarchARM64 = "arm64"

// Status is the outcome of verifying one WORD directive.
type Status int

const (
	// Match means the decoded instruction matches the comment.
	Match Status = iota + 1
	// Mismatch means the bytes decode to a different instruction than claimed.
	Mismatch
	// Undecodable means the disassembler could not decode the bytes.
	Undecodable
)

// CommentSource records where a directive's describing comment came from.
type CommentSource int

const (
	// NoComment means the WORD directive has no associated comment.
	NoComment CommentSource = iota
	// InlineComment means the comment is on the same line as the WORD.
	InlineComment
	// PrecedingComment means the comment is on the line directly above.
	PrecedingComment
)

// Directive is one parsed WORD directive with its associated comment.
type Directive struct {
	Line    int    // 1-based line number
	Hex     uint32 // the 32-bit instruction word
	Comment string // the claimed instruction text, empty if NoComment
	Source  CommentSource
	Err     error // why the encoding cannot be read; every field but Line is then zero
}

// ScanSource parses every ARM64 or 32-bit ARM WORD directive in src, associating each
// with its inline comment, or the comment on the line directly above it. For the AMD64
// feature-level scanner see ScanX86Source.
//
// The operand has to be an integer literal. A WORD with any other operand, such as an
// expression or a macro parameter, and any other directive for raw bytes, such as DWORD,
// give a Directive with Err set and no comment, so a caller that requires a comment
// rejects them. So does a line with a block comment, which could hide a directive.
func ScanSource(src string) []Directive {
	lines := strings.Split(src, "\n")
	out := make([]Directive, 0, len(lines))
	for i, line := range lines {
		code, err := upperStripLine(line, i+1)
		if err != nil {
			out = append(out, Directive{Line: i + 1, Err: err})
			continue
		}
		_, inline, _ := strings.Cut(line, "//")
		d := Directive{Line: i + 1}
		if inline = strings.TrimSpace(inline); inline != "" {
			d.Comment = inline
			d.Source = InlineComment
		} else if i > 0 {
			if prev := strings.TrimSpace(lines[i-1]); strings.HasPrefix(prev, "//") {
				// Use the line above as the description only if it is a
				// non-empty comment that is not itself a commented-out WORD
				// directive (matched case-insensitively).
				text := strings.TrimSpace(strings.TrimPrefix(prev, "//"))
				if text != "" && !strings.HasPrefix(strings.ToUpper(text), "WORD") {
					d.Comment = text
					d.Source = PrecedingComment
				}
			}
		}
		for _, m := range handEncodingRe.FindAllStringSubmatch(code, -1) {
			hex, err := encodedValue(m, "WORD", wordBits)
			if err != nil {
				out = append(out, Directive{Line: i + 1, Err: err})
				continue
			}
			d.Hex = uint32(hex)
			out = append(out, d)
		}
	}
	return out
}

// Result is the outcome of Verify.
type Result struct {
	Status  Status
	Decoded string // normalized decoded instruction (empty when Undecodable)
	Claimed string // normalized claimed instruction
	Err     error  // decode error when Undecodable
}

// aliases maps mnemonics the comments use to the form the disassembler emits.
// INS (element) and MOV (element) are documented aliases; objdump prefers MOV.
var aliases = map[string]string{
	"INS": "MOV",
}

// handEncodingRe matches a directive for raw bytes and its operand, without the backslash
// that continues a #define. A name after a middle dot is a symbol.
var handEncodingRe = regexp.MustCompile(`(?:^|[^\w·])(BYTE|D?WORD|LONG|QUAD)\b([^;\\]*)`)

// The operand sizes of a BYTE, and of a WORD on ARM64 and 32-bit ARM.
const (
	byteBits = 8
	wordBits = 32
)

// encodedValue returns the operand of a match of handEncodingRe. It is an error if the
// directive is not the given one.
func encodedValue(m []string, directive string, bits int) (uint64, error) {
	if m[1] != directive {
		return 0, fmt.Errorf("%s is not decoded, use %s", m[1], directive)
	}
	return parseOperand(m[2], bits)
}

// parseOperand returns the value of a directive operand, which has to be an integer literal
// of at most the given size.
func parseOperand(operand string, bits int) (uint64, error) {
	operand = strings.TrimSpace(operand)
	lit, ok := strings.CutPrefix(operand, "$")
	v, err := strconv.ParseUint(lit, 0, bits)
	if !ok || err != nil {
		return 0, fmt.Errorf("operand %q is not a %d-bit integer literal", operand, bits)
	}
	return v, nil
}

// ParseWordLine extracts the value of the first WORD directive and the inline comment from
// a single assembly line. ok is false when the line has none, or one that cannot be read:
// ScanSource tells the two apart.
func ParseWordLine(line string) (hex uint32, comment string, ok bool) {
	ds := ScanSource(line)
	if len(ds) == 0 || ds[0].Err != nil {
		return 0, "", false
	}
	return ds[0].Hex, ds[0].Comment, true
}

// Decode returns the GNU-syntax disassembly of a 32-bit ARM64 instruction word.
// It is not safe for concurrent use, because arm64asm writes package state without
// synchronization.
func Decode(hex uint32) (string, error) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], hex)
	inst, err := arm64asm.Decode(b[:])
	if err != nil {
		return "", err
	}
	return arm64asm.GNUSyntax(inst), nil
}

// DecodeARM is Decode for a 32-bit ARM (A32) instruction word, with the same limit
// on concurrent use.
func DecodeARM(hex uint32) (string, error) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], hex)
	inst, err := armasm.Decode(b[:], armasm.ModeARM)
	if err != nil {
		return "", err
	}
	return armasm.GNUSyntax(inst), nil
}

// Normalize canonicalizes an instruction string for comparison: upper case,
// single-spaced, no space after commas, with aliased mnemonics folded.
func Normalize(s string) string {
	s = strings.ToUpper(strings.TrimSpace(s))
	s = strings.Join(strings.Fields(s), " ")
	s = strings.ReplaceAll(s, " ,", ",")
	s = strings.ReplaceAll(s, ", ", ",")
	mnem, rest, hasRest := strings.Cut(s, " ")
	if canon, found := aliases[mnem]; found {
		mnem = canon
	}
	if hasRest {
		return mnem + " " + rest
	}
	return mnem
}

// Verify decodes hex as an ARM64 instruction and checks it against the claimed
// instruction text. The decoded instruction must equal the claim or be a
// token-boundary prefix of it, so comments may carry a trailing free-form annotation
// after the operands. For a 32-bit ARM word, pass the result of DecodeARM to
// VerifyDecoded instead. Like Decode, it is not safe for concurrent use.
func Verify(hex uint32, claimed string) Result {
	gnu, err := Decode(hex)
	if err != nil {
		return Result{Status: Undecodable, Err: err}
	}
	return VerifyDecoded(gnu, claimed)
}

// VerifyDecoded checks an already-decoded instruction string against the
// claimed instruction text, using the same normalization and token-boundary
// prefix rule as Verify. It lets callers supply a disassembly from a source
// other than arm64asm (for example aarch64 objdump, see objdump.go) while
// sharing one comparison policy. The status is never Undecodable: the input is
// already decoded, so the result is either Match or Mismatch.
func VerifyDecoded(decoded, claimed string) Result {
	nd := Normalize(decoded)
	nc := Normalize(claimed)
	if nc == nd || strings.HasPrefix(nc, nd+" ") {
		return Result{Status: Match, Decoded: nd, Claimed: nc}
	}
	return Result{Status: Mismatch, Decoded: nd, Claimed: nc}
}
