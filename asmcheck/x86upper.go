package asmcheck

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
)

// X86UpperIssueKind classifies an X86UpperIssue.
type X86UpperIssueKind int

const (
	// X86LegacyWhileDirty is a legacy-encoded XMM instruction reached with the
	// upper YMM/ZMM state possibly dirty.
	X86LegacyWhileDirty X86UpperIssueKind = iota + 1
	// X86ReturnWhileDirty is a RET, or the end of the TEXT, reached with the upper
	// state possibly dirty.
	X86ReturnWhileDirty
	// X86Unreachable is an instruction that no path from the TEXT entry reaches.
	X86Unreachable
)

// X86UpperIssue is one finding of ScanX86UpperState.
type X86UpperIssue struct {
	// Line is the 1-based source line. A statement expanded from a macro takes the
	// line of the outermost invocation in the TEXT. The end of the TEXT takes the
	// line of its last instruction.
	Line int
	// Text is the statement as expanded, or "(end of TEXT)".
	Text string
	// Kind classifies the finding.
	Kind X86UpperIssueKind
	// Reason explains the finding and names the macro the statement came from, if
	// any.
	Reason string
}

// X86UpperKernel is the upper-state analysis of one TEXT symbol.
type X86UpperKernel struct {
	// Name is the TEXT symbol without the package qualifier.
	Name string
	// Line is the line of the TEXT directive.
	Line int
	// Wide reports that some statement has a YMM or ZMM operand or is a
	// hand-encoded VEX.256 instruction.
	Wide bool
	// Issues lists the findings in source order; nil when the kernel is clean.
	Issues []X86UpperIssue
}

// maxMacroDepth bounds nested macro expansion, so a recursive macro is an error
// rather than a hang.
const maxMacroDepth = 16

// maxMacroText bounds the bytes that the macros of one source expand to. The nesting
// limit does not: 16 macros that each invoke the next one four times make 4^15 statements.
const maxMacroText = 1 << 18

// The one hand encoding the scanner decodes: a register-form VEX3 instruction
// in opcode map 0F38. The C4 prefix is followed by RXBmmmmm, WvvvvLpp, the
// opcode and a ModR/M byte whose mod field is 0b11, which leaves no room for a
// SIB byte or a displacement. Every map 0F38 opcode has a ModR/M byte and none
// takes an immediate, so five bytes are exactly one instruction. Map 0F has
// VZEROUPPER, which has no ModR/M, and opcodes with an imm8, and every map 0F3A
// opcode takes one, so in those maps the five bytes could end mid-instruction
// or hold the start of the next one.
const (
	vex3Prefix   = 0xC4
	vex3Len      = 5
	vex3MapMask  = 0x1F // mmmmm field of the RXBmmmmm byte
	vex3Map0F38  = 2
	vex3LByte    = 2    // index of the WvvvvLpp byte
	vex3LMask    = 0x04 // VEX.L: 1 selects 256-bit operation
	vex3PPMask   = 0x03 // pp field of the same byte, the implied prefix
	vex3PP66     = 0x01 // pp for the prefix 66
	vex3Opcode   = 3    // index of the opcode byte
	modRMRegForm = 0xC0 // mod field 0b11 in bits 7:6
)

const (
	mnemBYTE = "BYTE"
	mnemJMP  = "JMP"
	mnemRET  = "RET"
	mnemTEXT = "TEXT"

	endOfText = "(end of TEXT)"
)

// upperCleanMnemonics zero the upper halves of every vector register.
var upperCleanMnemonics = map[string]bool{"VZEROUPPER": true, "VZEROALL": true}

// upperNoNodeMnemonics emit no instruction at their position, so they take no
// part in the control-flow graph.
var upperNoNodeMnemonics = map[string]bool{"PCALIGN": true, "FUNCDATA": true, "PCDATA": true}

// upperDataMnemonics declare data and are skipped wherever they appear.
var upperDataMnemonics = map[string]bool{"DATA": true, "GLOBL": true}

const (
	whyNonJBranch = "a branch without a J mnemonic"
	whyFarReturn  = "a far return"
	whyLeaves     = "control leaves the TEXT without a RET"
)

// upperUnmodeled are instructions whose effect the scanner does not model, each
// with the reason. Every opaqueDirectives entry other than BYTE is rejected too.
var upperUnmodeled = map[string]string{
	"CALL":   "a call leaves the TEXT",
	"LOOP":   whyNonJBranch,
	"LOOPEQ": whyNonJBranch,
	"LOOPNE": whyNonJBranch,
	"XBEGIN": "a transaction abort branches",
	"RETFL":  whyFarReturn,
	"RETFQ":  whyFarReturn,
	"RETFW":  whyFarReturn,

	"IRETL":      whyLeaves,
	"IRETQ":      whyLeaves,
	"IRETW":      whyLeaves,
	"SYSRET":     whyLeaves,
	"SYSEXIT":    whyLeaves,
	"SYSEXIT64":  whyLeaves,
	"SYSENTER":   whyLeaves,
	"SYSENTER64": whyLeaves,
}

var (
	// upperLabelRe matches a label at the start of a statement. Go allows blanks before
	// the colon and drops a suffix, so DATA.x : is the label DATA.
	upperLabelRe = regexp.MustCompile(`^([A-Za-z_]\w*)\s*(?:\.[^:,]*)?:`)
	// upperIdentRe matches a whole identifier.
	upperIdentRe = regexp.MustCompile(`^[A-Za-z_]\w*$`)
	// upperTopRe matches a statement that can stand before the first TEXT, and not a label
	// that is spelled like one.
	upperTopRe = regexp.MustCompile(`^(?:TEXT|DATA|GLOBL)\s+[^\s:.]`)
	// upperTokenRe splits text into identifier and number tokens the way Go's
	// asm lexer does: an identifier takes letters, digits, '_', the interpunct
	// and the division slash, so ·foo, pkg·foo and a∕b·foo are single tokens,
	// and a number such as 0xF5 is one token.
	upperTokenRe = regexp.MustCompile(`\p{Nd}[\p{L}\p{Nd}_·∕]*|[\p{L}_·∕][\p{L}\p{Nd}_·∕]*`)
	// upperInvocationRe matches a statement that is exactly NAME or NAME(args)
	// behind any labels. Go's lexer allows whitespace before the parenthesis.
	upperInvocationRe = regexp.MustCompile(`^((?:[A-Za-z_]\w*\s*:\s*)*)([A-Za-z_]\w*)\s*(\((.*)\))?$`)
	// upperDefineRe matches a #define and captures the name, the parenthesized
	// parameter list (empty for an object-like macro) and the rest of the line. The
	// rest is set apart, or N·x would define N, and N(a without the end of the list too.
	upperDefineRe = regexp.MustCompile(`^#define\s+([A-Za-z_]\w*)(\(([^)]*)\))?([\s\\].*)?$`)
)

type upperState uint8

const (
	upperUnvisited upperState = iota
	upperClean
	upperDirty
)

type upperNodeKind uint8

const (
	upperPlain upperNodeKind = iota
	upperRet
	upperJump
	upperCondJump
)

type upperNode struct {
	line   int
	text   string
	macro  string
	kind   upperNodeKind
	target string     // label of a jump
	to     int        // node index of target, after resolution
	effect upperState // the state after this node; upperUnvisited passes the state through
	legacy bool
	vex3   [vex3Len]byte // the bytes of a hand-encoded instruction, otherwise 0
}

type upperMacro struct {
	object bool // defined without a parameter list, so invoked without arguments
	params []string
	body   []string
}

type upperText struct {
	stmt   string         // the TEXT statement
	kernel X86UpperKernel // Name and Line set at the TEXT, the rest by analyze
	nodes  []upperNode
	labels map[string]int
}

type upperParser struct {
	macros map[string]*upperMacro
	text   int // bytes that macros have expanded to
	cur    *upperText
	texts  []*upperText
}

// ScanX86UpperState checks every TEXT symbol in an AMD64 assembly source for
// legacy-encoded SSE work while the upper halves of the YMM/ZMM registers may be
// dirty, and for a return with dirty uppers. On many x86 parts either one costs a
// state transition or a false dependency on every vector register.
//
// Each TEXT becomes a control-flow graph over its labels, J-mnemonic branches and
// RETs, and a forward dataflow tracks whether the uppers may be dirty: a YMM or
// ZMM operand or a hand-encoded VEX.256 instruction dirties them, VZEROUPPER and
// VZEROALL clean them. The uppers are assumed clean on entry: Go's ABI does not
// promise it, but a function that leaves them dirty already slows the caller's
// own SSE code. A legacy instruction
// is a mnemonic without the V prefix of the VEX forms (VERR and VERW count as
// legacy) that has an XMM register operand. Unlike in ScanX86Source, macros are
// expanded at their invocation, so labels and jumps inside them are part of the
// graph.
//
// The check fails closed. Every instruction no path reaches is reported, so a
// branch the graph got wrong cannot hide code from it. Anything it does not model
// returns an error naming the line: a CALL, LOOP, IRET, SYSRET or other exit
// besides RET and the J branches, a branch to anything but a label of the same
// TEXT, a preprocessor directive other than #define and an #include of textflag.h
// or go_asm.h, a macro that is not a whole statement behind any labels, such as one
// that stands for an operand, macros that nest too deep or expand to more than
// 256 KiB, a statement other than DATA and GLOBL before the first TEXT, a block
// comment, and any hand encoding other than one register-form VEX3 (C4) instruction
// in opcode map 0F38 spelled as five BYTE directives on one line.
func ScanX86UpperState(src string) ([]X86UpperKernel, error) {
	texts, err := parseX86Texts(src)
	if err != nil {
		return nil, err
	}
	out := make([]X86UpperKernel, 0, len(texts))
	for _, t := range texts {
		out = append(out, t.kernel)
	}
	return out, nil
}

// parseX86Texts returns the TEXT symbols of an AMD64 assembly source with the statements that
// their macros expand to, analyzed as ScanX86UpperState describes.
func parseX86Texts(src string) ([]*upperText, error) {
	p := &upperParser{macros: map[string]*upperMacro{}}
	lines := strings.Split(src, "\n")
	for i := 0; i < len(lines); i++ {
		line, err := upperStripLine(lines[i], i+1)
		if err != nil {
			return nil, err
		}
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "#") {
			if i, err = p.directive(lines, i, line); err != nil {
				return nil, err
			}
			continue
		}
		if err := p.addStmts(line, i+1, "", 0); err != nil {
			return nil, err
		}
	}
	if err := p.finishText(); err != nil {
		return nil, err
	}
	return p.texts, nil
}

// upperStripLine removes the // comment and rejects a block comment, which
// stripAsmComment leaves in place and which could hide an operand.
func upperStripLine(raw string, line int) (string, error) {
	s := stripAsmComment(raw)
	if strings.Contains(s, "/*") || strings.Contains(s, "*/") {
		return "", fmt.Errorf("line %d: block comments are not modeled", line)
	}
	return s, nil
}

// directive handles a preprocessor line and returns the index of the last line
// it consumed.
func (p *upperParser) directive(lines []string, i int, line string) (int, error) {
	fields := strings.Fields(line)
	switch fields[0] {
	case "#include":
		// Every macro of go_asm.h, which the go command generates, stands for a value.
		if len(fields) == 2 && (fields[1] == `"textflag.h"` || fields[1] == `"go_asm.h"`) {
			return i, nil
		}
		return i, fmt.Errorf("line %d: %s: a header could define macros the check cannot see", i+1, line)
	case "#define":
		return p.define(lines, i, line)
	}
	return i, fmt.Errorf("line %d: preprocessor directive %s is not modeled", i+1, fields[0])
}

// define records a macro whose body continues over following lines while each one
// ends in a backslash.
func (p *upperParser) define(lines []string, i int, line string) (int, error) {
	m := upperDefineRe.FindStringSubmatch(line)
	if m == nil {
		return i, fmt.Errorf("line %d: %s: malformed #define", i+1, line)
	}
	name := m[1]
	if name == mnemTEXT || upperDataMnemonics[name] {
		// The check knows these by name.
		return i, fmt.Errorf("line %d: macro %s is named after a directive the check handles itself", i+1, name)
	}
	if p.macros[name] != nil {
		return i, fmt.Errorf("line %d: macro %s is defined twice", i+1, name)
	}
	params, err := parseMacroParams(m[3])
	if err != nil {
		return i, fmt.Errorf("line %d: macro %s: %w", i+1, name, err)
	}
	mac := &upperMacro{object: m[2] == "", params: params}
	rest := strings.TrimSpace(m[4])
	for {
		cont := strings.HasSuffix(rest, `\`)
		if cont {
			rest = strings.TrimSpace(strings.TrimSuffix(rest, `\`))
		}
		if rest != "" {
			mac.body = append(mac.body, rest)
		}
		if !cont {
			break
		}
		i++
		if i >= len(lines) {
			// i is past the last line now, so as a 1-based number it names the
			// line holding the trailing backslash.
			return i, fmt.Errorf("line %d: macro %s: continuation at the end of the source", i, name)
		}
		if rest, err = upperStripLine(lines[i], i+1); err != nil {
			return i, err
		}
	}
	p.macros[name] = mac
	return i, nil
}

// parseMacroParams splits a macro's parameter list. An empty list has no
// parameters.
func parseMacroParams(s string) ([]string, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	var params []string
	seen := map[string]bool{}
	for param := range strings.SplitSeq(s, ",") {
		param = strings.TrimSpace(param)
		if !upperIdentRe.MatchString(param) || seen[param] {
			return nil, fmt.Errorf("bad parameter %q", param)
		}
		seen[param] = true
		params = append(params, param)
	}
	return params, nil
}

// splitMacroArgs splits an invocation's arguments at the commas outside any
// parentheses. An empty argument list has no arguments.
func splitMacroArgs(s string) ([]string, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	var args []string
	depth, start := 0, 0
	for i, r := range s {
		switch r {
		case '(':
			depth++
		case ')':
			depth--
			if depth < 0 {
				return nil, errors.New("unbalanced parentheses in macro arguments")
			}
		case ',':
			if depth == 0 {
				args = append(args, strings.TrimSpace(s[start:i]))
				start = i + 1
			}
		}
	}
	if depth != 0 {
		return nil, errors.New("unbalanced parentheses in macro arguments")
	}
	return append(args, strings.TrimSpace(s[start:])), nil
}

// startText closes the current TEXT and opens the one stmt declares.
func (p *upperParser) startText(stmt string, n int) error {
	m := textRe.FindStringSubmatch(stmt)
	if m == nil {
		return fmt.Errorf("line %d: %s: TEXT symbol without the package qualifier is not modeled", n, stmt)
	}
	if err := p.finishText(); err != nil {
		return err
	}
	p.cur = &upperText{stmt: stmt, kernel: X86UpperKernel{Name: m[1], Line: n}, labels: map[string]int{}}
	return nil
}

// invocation finds the macro that stmt invokes as a whole. It returns what stands
// before it, which is all of stmt if there is none.
func (p *upperParser) invocation(stmt string) (before, name, args string) {
	if m := upperInvocationRe.FindStringSubmatch(stmt); m != nil {
		if mac := p.macros[m[2]]; mac != nil && mac.object == (m[3] == "") {
			return strings.TrimSpace(m[1]), m[2], m[4]
		}
	}
	return stmt, "", ""
}

// rejectMacros returns an error if Go would expand a macro in text: one without
// parameters anywhere, another one where a parenthesis follows. Whitespace (space,
// tab or carriage return, as Go's tokenizer skips) may sit before the parenthesis.
func (p *upperParser) rejectMacros(text string, line int) error {
	for _, loc := range upperTokenRe.FindAllStringIndex(text, -1) {
		name := text[loc[0]:loc[1]]
		if mac := p.macros[name]; mac != nil && (mac.object || strings.HasPrefix(strings.TrimLeft(text[loc[1]:], " \t\r"), "(")) {
			return fmt.Errorf("line %d: %s: macro %s used inside a statement is not modeled", line, text, name)
		}
	}
	return nil
}

// addStmts adds the statements of one source line, or of one line that the macros
// named in macro expand to. Leading labels are stripped first; consecutive BYTE
// statements then form one hand-encoded instruction.
func (p *upperParser) addStmts(text string, line int, macro string, depth int) error {
	var group []string
	flush := func() error {
		if len(group) == 0 {
			return nil
		}
		b, err := decodeVEX3(group)
		if err != nil {
			return fmt.Errorf("line %d: %w", line, err)
		}
		n := upperNode{line: line, text: strings.Join(group, "; "), macro: macro, vex3: b}
		if b[vex3LByte]&vex3LMask != 0 { // 256 bits wide
			n.effect = upperDirty
		}
		p.cur.nodes = append(p.cur.nodes, n)
		group = nil
		return nil
	}
	for stmt := range strings.SplitSeq(text, ";") {
		stmt = strings.TrimSpace(stmt)
		before, name, args := p.invocation(stmt)
		if err := p.rejectMacros(before, line); err != nil {
			return err
		}
		if p.cur == nil && before != "" && !upperTopRe.MatchString(before) {
			return fmt.Errorf("line %d: %s: statement before the first TEXT", line, stmt)
		}
		for m := upperLabelRe.FindStringSubmatch(stmt); m != nil; m = upperLabelRe.FindStringSubmatch(stmt) {
			if err := flush(); err != nil {
				return err
			}
			if _, dup := p.cur.labels[m[1]]; dup {
				return fmt.Errorf("line %d: duplicate label %s in %s", line, m[1], p.cur.kernel.Name)
			}
			p.cur.labels[m[1]] = len(p.cur.nodes)
			stmt = strings.TrimSpace(stmt[len(m[0]):])
		}
		if stmt == "" {
			continue
		}
		first := strings.Fields(stmt)[0]
		if name == "" && first == mnemBYTE {
			group = append(group, stmt)
			continue
		}
		err := flush()
		if err != nil {
			return err
		}
		switch {
		case name != "":
			err = p.expand(name, args, line, macro, depth)
		case first == mnemTEXT && macro == "":
			err = p.startText(stmt, line)
		default:
			err = p.statement(stmt, line, macro)
		}
		if err != nil {
			return err
		}
	}
	return flush()
}

// statement adds one instruction to the current TEXT.
func (p *upperParser) statement(stmt string, line int, macro string) error {
	n, emit, err := classifyUpperStmt(stmt)
	if err != nil {
		return fmt.Errorf("line %d: %s: %w", line, stmt, err)
	}
	if emit {
		n.line, n.macro = line, macro
		p.cur.nodes = append(p.cur.nodes, n)
	}
	return nil
}

// expand substitutes the arguments into each body line of a macro, in one pass
// over its identifier tokens, and adds the result at the invocation's line.
func (p *upperParser) expand(name, argText string, line int, outer string, depth int) error {
	mac := p.macros[name]
	if depth >= maxMacroDepth {
		return fmt.Errorf("line %d: macro %s nests deeper than %d", line, name, maxMacroDepth)
	}
	args, err := splitMacroArgs(argText)
	if err != nil {
		return fmt.Errorf("line %d: macro %s: %w", line, name, err)
	}
	if len(args) != len(mac.params) {
		return fmt.Errorf("line %d: macro %s takes %d arguments, got %d", line, name, len(mac.params), len(args))
	}
	sub := make(map[string]string, len(args))
	for i, param := range mac.params {
		sub[param] = args[i]
	}
	chain := name
	if outer != "" {
		chain = outer + " > " + name
	}
	for _, body := range mac.body {
		expanded := upperTokenRe.ReplaceAllStringFunc(body, func(tok string) string {
			if arg, ok := sub[tok]; ok {
				return arg
			}
			return tok
		})
		if p.text += len(expanded); p.text > maxMacroText {
			return fmt.Errorf("line %d: macro %s: the source expands to more than %d bytes", line, name, maxMacroText)
		}
		if err := p.addStmts(expanded, line, chain, depth+1); err != nil {
			return err
		}
	}
	return nil
}

// classifyUpperStmt returns the node for one instruction, emit false for a
// statement that places no instruction, or an error for one the check does not
// model.
func classifyUpperStmt(stmt string) (n upperNode, emit bool, err error) {
	m := instrRe.FindStringSubmatch(stmt)
	if m == nil {
		return n, false, errors.New("not an instruction the check recognizes")
	}
	mnem, operands := m[1], strings.TrimSpace(m[3])
	if upperNoNodeMnemonics[mnem] || upperDataMnemonics[mnem] {
		return n, false, nil
	}
	if why, ok := upperUnmodeled[mnem]; ok {
		return n, false, fmt.Errorf("%s is not modeled (%s)", mnem, why)
	}
	if opaqueDirectives[mnem] {
		// BYTE never gets here: addStmts groups it into a VEX3 run.
		return n, false, fmt.Errorf("%s is not modeled (hand-encoded bytes other than a BYTE run)", mnem)
	}
	if mnem == mnemTEXT {
		// Outside a macro, addStmts handles it before it gets here.
		return n, false, fmt.Errorf("%s produced by macro expansion is not modeled", mnem)
	}
	n.text = stmt
	switch {
	case mnem == mnemRET:
		n.kind = upperRet
	case strings.HasPrefix(mnem, "J"):
		// The operand is a label, which may be spelled like a register, so a
		// branch is never classified as dirty or legacy.
		if !upperIdentRe.MatchString(operands) {
			return n, false, fmt.Errorf("branch target %q is not a label", operands)
		}
		n.kind, n.target = upperCondJump, operands
		if mnem == mnemJMP {
			n.kind = upperJump
		}
	case upperCleanMnemonics[mnem]:
		n.effect = upperClean
	default:
		// The whole operand string is matched on purpose: it can only
		// over-report, where a per-operand match would miss shapes it does not
		// list, such as a VSIB index.
		if hasWideOperand(operands) {
			n.effect = upperDirty
		}
		n.legacy = isLegacyXMM(mnem, operands)
	}
	return n, true, nil
}

// isLegacyXMM reports whether an instruction takes the legacy SSE encoding and
// has an XMM register operand.
func isLegacyXMM(mnem, operands string) bool {
	if isVEXMnemonic(mnem) {
		return false
	}
	for op := range strings.SplitSeq(operands, ",") {
		if xmmOperandRe.MatchString(strings.TrimSpace(op)) {
			return true
		}
	}
	return false
}

// decodeVEX3 checks that a run of BYTE statements is exactly one register-form
// VEX3 instruction in opcode map 0F38 and returns its bytes.
func decodeVEX3(stmts []string) (b [vex3Len]byte, err error) {
	if len(stmts) != vex3Len {
		return b, fmt.Errorf("BYTE run of %d bytes: only a %d-byte register-form VEX3 instruction is modeled", len(stmts), vex3Len)
	}
	for i, stmt := range stmts {
		v, err := parseOperand(strings.TrimPrefix(stmt, mnemBYTE), byteBits)
		if err != nil {
			return b, err
		}
		b[i] = byte(v)
	}
	if b[0] != vex3Prefix {
		return b, fmt.Errorf("BYTE run starts with %#x: only VEX3 (0xc4) is decoded", b[0])
	}
	if b[1]&vex3MapMask != vex3Map0F38 {
		return b, fmt.Errorf("BYTE run in VEX opcode map %d: only map 0F38 (2) is decoded", b[1]&vex3MapMask)
	}
	if b[vex3Len-1]&modRMRegForm != modRMRegForm {
		return b, errors.New("BYTE run has a memory-form ModR/M: only the register form is modeled")
	}
	return b, nil
}

// finishText analyzes the current TEXT, if any, and appends its result.
func (p *upperParser) finishText() error {
	if p.cur == nil {
		return nil
	}
	k, err := p.cur.analyze()
	if err != nil {
		return err
	}
	p.cur.kernel = k
	p.texts = append(p.texts, p.cur)
	p.cur = nil
	return nil
}

// successors returns the nodes control reaches after node i. Index len(nodes) is
// the exit, reached by falling off the end.
func (t *upperText) successors(i int) []int {
	n := &t.nodes[i]
	switch n.kind {
	case upperRet:
		return nil
	case upperJump:
		return []int{n.to}
	case upperCondJump:
		return []int{n.to, i + 1}
	default:
		return []int{i + 1}
	}
}

// analyze resolves branch targets, runs the may-dirty dataflow from a clean entry
// and reports the findings by node index.
func (t *upperText) analyze() (X86UpperKernel, error) {
	k := t.kernel
	for i := range t.nodes {
		n := &t.nodes[i]
		k.Wide = k.Wide || n.effect == upperDirty
		if n.kind != upperJump && n.kind != upperCondJump {
			continue
		}
		to, ok := t.labels[n.target]
		if !ok {
			return k, fmt.Errorf("line %d: %s: branch target %s is not a label in %s", n.line, n.text, n.target, k.Name)
		}
		n.to = to
	}

	exit := len(t.nodes)
	in := make([]upperState, exit+1)
	in[0] = upperClean
	work := []int{0}
	for len(work) > 0 {
		i := work[len(work)-1]
		work = work[:len(work)-1]
		if i == exit {
			continue
		}
		out := in[i]
		if e := t.nodes[i].effect; e != upperUnvisited {
			out = e
		}
		for _, s := range t.successors(i) {
			if out > in[s] {
				in[s] = out
				work = append(work, s)
			}
		}
	}

	for i := range t.nodes {
		n := &t.nodes[i]
		switch {
		case in[i] == upperUnvisited:
			k.Issues = append(k.Issues, n.issue(X86Unreachable, "no path from the TEXT entry reaches this instruction"))
		case in[i] == upperDirty && n.legacy:
			k.Issues = append(k.Issues, n.issue(X86LegacyWhileDirty, "legacy-encoded XMM instruction while the upper YMM/ZMM state may be dirty"))
		case in[i] == upperDirty && n.kind == upperRet:
			k.Issues = append(k.Issues, n.issue(X86ReturnWhileDirty, "RET while the upper YMM/ZMM state may be dirty"))
		}
	}
	if in[exit] == upperDirty {
		line := k.Line
		if exit > 0 {
			line = t.nodes[exit-1].line
		}
		k.Issues = append(k.Issues, X86UpperIssue{
			Line: line, Text: endOfText, Kind: X86ReturnWhileDirty,
			Reason: "control falls off the end of the TEXT while the upper YMM/ZMM state may be dirty",
		})
	}
	return k, nil
}

// issue builds a finding for this node, naming the macro it came from.
func (n *upperNode) issue(kind X86UpperIssueKind, reason string) X86UpperIssue {
	if n.macro != "" {
		reason += " (expanded from macro " + n.macro + ")"
	}
	return X86UpperIssue{Line: n.line, Text: n.text, Kind: kind, Reason: reason}
}
