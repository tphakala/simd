//go:build !race

package simd

import (
	"fmt"
	"go/ast"
	"go/types"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// armv6GateIdents are the identifiers that establish the ARMv6 tier. A package
// cache such as `var hasARMv6 = cpu.ARM.ARMv6` is resolved to its initializer.
var armv6GateIdents = map[string]bool{"ARMv6": true}

// armKernel is one ARM assembly function as go tool asm -debug lists it, which is what the parser
// makes of the source: macros are expanded and every instruction has one spelling.
type armKernel struct {
	name string
	pc   int      // the number of the TEXT line, from which the instructions count on
	body []string // the flags and the size of the TEXT line, then the instructions
}

const (
	armReg  = `R(?:\d|1[24])` // a register that a kernel may load, see AGENTS.md
	armMove = `^MOV[A-Z]*(?:\.[A-Z]{2})? `

	armGateLen = 5 // the lines of a body that armGate matches
)

var (
	armListed = regexp.MustCompile(`(?m)^\d+ (\d+) \(.*:\d+\)\t(.*)$`)
	// armGate is how a kernel starts: with NOSPLIT, because the stack check of a kernel with a
	// frame would come first, and with what GO_UNLESS_ARMV6 expands to. The branch goes to the
	// instruction after it.
	armGate = regexp.MustCompile(`^NOSPLIT, \$(\d+)(?:-\d+)?; MOVBU ·hasARMv6\(SB\), R12; CMP \$0, R12; BNE (\d+)\(PC\); RET ·(\w+)\(SB\)`)

	// armTouches matches an instruction that uses an argument, the stack or a symbol, or that
	// leaves the kernel, a WORD in the lower case of its decoder. The next four are the forms
	// in which a kernel may do so: anything else gets reported, because a list of the wrong
	// forms would never be complete.
	armTouches = regexp.MustCompile(`\((?:FP|SP|SB|PC)\)|\b(?:R13|R15|sp|pc)\b|\.[+-]0x|^(?:JMP.*R\d|CALL|BX|RET|WORD|bl?x|push|pop)`)
	armLoad    = regexp.MustCompile(armMove + `(?:\w+(?:\+\d+)?\(FP\)|\w+-\d+\(SP\)|\$?[^\s(]+\(SB\)), ` + armReg + `$`)
	armSpill   = regexp.MustCompile(armMove + armReg + `, \w+-\d+\(SP\)$`)
	armStore   = regexp.MustCompile(armMove + armReg + `, (\w+)(?:\+\d+)?\(FP\)$`)
	armLeave   = regexp.MustCompile(`^RET ·(\w+)\(SB\)$`)
	armBack    = regexp.MustCompile(`^(?:JMP|B[A-Z]{2}) (\d+)$`) // to a label further up

	// AGENTS.md allows R14 only in a kernel with a frame, and R9 only without a package variable.
	armR14      = regexp.MustCompile(`\b(?:R14|lr)\b`)
	armR9       = regexp.MustCompile(`\b[Rr]9\b`)
	armVariable = regexp.MustCompile(`^MOV.*\(SB\)`)
)

// parseArmListing returns the kernels in a listing of the package at path.
func parseArmListing(listing, path string) []armKernel {
	var kernels []armKernel
	for _, m := range armListed.FindAllStringSubmatch(strings.ReplaceAll(listing, path+".", "·"), -1) {
		stmt := strings.ReplaceAll(m[2], "\t", " ")
		if text, ok := strings.CutPrefix(stmt, "TEXT "); ok {
			name, size, _ := strings.Cut(strings.TrimPrefix(text, "·"), "(SB), ")
			pc, _ := strconv.Atoi(m[1])
			kernels = append(kernels, armKernel{name: name, pc: pc, body: []string{size}})
			continue
		}
		k := &kernels[len(kernels)-1]
		k.body = append(k.body, decodeArmWord(stmt))
	}
	return kernels
}

// armJumps lists the jumps that kernels make after their gate, each to a Go function that does a part
// of the work. A jump that ends up in the Go loop of the kernel would hide that the kernel never runs,
// because the results are bit-identical. The test follows a jump to the reference only, so read the
// function before you add one.
var armJumps = []string{"xcorrI16 to xcorrRest", "xcorrI16 to xcorrLong"}

// TestArmKernelDispatchRequiresARMv6 asserts that every ARMv6 kernel runs only while
// cpu.ARM.ARMv6 is set, and that every kernel can run. The kernels are bit-identical to
// the Go loops, so no parity test fails when a call runs the Go loop in place of a kernel,
// or a kernel that SIMD_DISABLE turned off.
//
// A kernel is called without a Go dispatcher, so the gate is in the assembly: the first
// statement is GO_UNLESS_ARMV6. The package is parsed as linux/arm builds it, generic files
// included, because that is where the callers are. AGENTS.md gives the reasons for the other
// rules.
func TestArmKernelDispatchRequiresARMv6(t *testing.T) {
	for _, file := range findAsm(t, "_arm.s") {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		dir := filepath.ToSlash(filepath.Dir(file))
		for target, tags := range map[string][]string{"arm/6": {"arm.5", "arm.6"}, "arm/7": {"arm.5", "arm.6", "arm.7"}} {
			listing := runGo(t, target, "build", "-asmflags=-debug", "./"+dir)
			pf := parseBuildPackage(t, dir, "linux", "arm", tags...)
			for _, p := range armGateProblems(string(src), parseArmListing(listing, "github.com/tphakala/simd/"+dir), pf, armJumps) {
				t.Errorf("%s for %s: %s", file, target, p)
			}
		}
	}
}

// armGateProblems reports what is wrong with the gates of the kernels of the package pf, which src, one
// of its assembly files, declares.
func armGateProblems(src string, kernels []armKernel, pf *pkgFuncs, jumps []string) []string {
	var problems []string
	report := func(format string, args ...any) { problems = append(problems, fmt.Sprintf(format, args...)) }

	names := armKernelText.FindAllStringSubmatch(src, -1)
	if len(names) == 0 {
		report("no TEXT line found, so no gate could be checked")
	}
	for _, m := range names {
		if !slices.ContainsFunc(kernels, func(k armKernel) bool { return k.name == m[1] }) {
			report("%s: is not part of the build, so its gate could not be checked", m[1])
		}
	}
	if !positiveGate(ast.NewIdent("hasARMv6"), pf, armv6GateIdents) {
		report("hasARMv6 does not come from cpu.ARM.ARMv6")
	}

	exported := slices.DeleteFunc(sortedFuncNames(pf.funcs), func(name string) bool { return !ast.IsExported(name) })
	reached := reachableFrom(pf, exported...)
	for _, k := range kernels {
		if !reached[k.name] {
			report("%s: no exported function reaches it", k.name)
		}
		decl := pf.funcs[k.name]
		if decl == nil {
			report("%s: no Go declaration", k.name)
			continue
		}
		gate := armGate.FindStringSubmatch(strings.Join(k.body, "; "))
		if len(gate) < 4 || gate[2] != strconv.Itoa(k.pc+armGateLen) {
			report("%s: does not start with NOSPLIT and GO_UNLESS_ARMV6", k.name)
			continue
		}
		checkArmBody(k, gate[1] != "0", gate[3], decl, pf, jumps, report)
	}
	return problems
}

// checkArmBody reports what is wrong with the returns of a kernel, with its use of the argument
// slots and with the Go functions it jumps to. ref is the reference that its gate names.
func checkArmBody(k armKernel, framed bool, ref string, decl *ast.FuncDecl, pf *pkgFuncs, jumps []string, report func(format string, args ...any)) {
	targets := []string{ref}
	body := k.body[armGateLen:]
	for _, stmt := range body {
		store, leave := armStore.FindStringSubmatch(stmt), armLeave.FindStringSubmatch(stmt)
		if back := armBack.FindStringSubmatch(stmt); len(back) > 1 {
			if pc, _ := strconv.Atoi(back[1]); pc < k.pc+armGateLen {
				report("%s: %q goes back into the gate", k.name, stmt)
			}
		}
		switch {
		case stmt == "RET", stmt == "bx lr":
			if framed != (stmt == "RET") {
				report("%s: %q is not the return for its frame size", k.name, stmt)
			}
		case len(store) > 1:
			if !isResultSlot(store[1], decl) {
				report("%s: %q writes to an argument slot", k.name, stmt)
			}
		case len(leave) > 1:
			if !slices.Contains(jumps, k.name+" to "+leave[1]) {
				report("%s: jumps after the gate to %s, which armJumps does not list", k.name, leave[1])
			}
			targets = append(targets, leave[1])
		case armTouches.MatchString(stmt) && !armLoad.MatchString(stmt) && !armSpill.MatchString(stmt):
			report("%s: %q uses an argument, the stack, a symbol or the program counter in a way that this test does not know", k.name, stmt)
		case !framed && armR14.MatchString(stmt):
			report("%s: %q uses R14, which only a kernel with a frame saves", k.name, stmt)
		}
	}
	if slices.ContainsFunc(body, armR9.MatchString) && slices.ContainsFunc(body, armVariable.MatchString) {
		report("%s: uses R9 and a package variable, whose address a dynamically linked build loads through R9", k.name)
	}
	for i, name := range targets {
		switch target := pf.funcs[name]; {
		case target == nil || target.Body == nil:
			report("%s: %s is not a Go function of the package", k.name, name)
		case armSignature(target) != armSignature(decl):
			// The jump leaves the arguments where they are, so the target reads them
			// through its own signature.
			report("%s %s jumps to %s %s", k.name, armSignature(decl), name, armSignature(target))
		case i > 0 && reachableFrom(pf, name)[ref]:
			report("%s: the jump to %s after the gate leads to its reference %s", k.name, name, ref)
		}
	}
}

// decodeArmWord returns the instruction in a listed WORD, and any other statement as it is.
func decodeArmWord(stmt string) string {
	if hex, err := strconv.ParseUint(strings.TrimPrefix(stmt, "WORD $"), 10, 32); err == nil {
		if decoded, err := asmcheck.DecodeARM(uint32(hex)); err == nil {
			return decoded
		}
	}
	return stmt
}

// isResultSlot reports whether the name in name+24(FP) belongs to a result of fn, in the names
// that go vet asks for: a result without a name is ret, ret1 and so on, and one of several words
// has a slot for each, as in ret_lo and ret_hi.
func isResultSlot(name string, fn *ast.FuncDecl) bool {
	if fn.Type.Results == nil {
		return false
	}
	name, _, _ = strings.Cut(name, "_")
	return slices.ContainsFunc(fn.Type.Results.List, func(f *ast.Field) bool {
		if len(f.Names) == 0 {
			return strings.TrimRight(name, "0123456789") == "ret"
		}
		return slices.ContainsFunc(f.Names, func(id *ast.Ident) bool { return id.Name == name })
	})
}

// armSignature returns the types of the parameters and results of fn. Their names do not
// matter to a jump.
func armSignature(fn *ast.FuncDecl) string {
	list := func(fields *ast.FieldList) string {
		var all []string
		if fields != nil {
			for _, f := range fields.List {
				all = append(all, slices.Repeat([]string{types.ExprString(f.Type)}, max(1, len(f.Names)))...)
			}
		}
		return "(" + strings.Join(all, ", ") + ")"
	}
	return "func" + list(fn.Type.Params) + " " + list(fn.Type.Results)
}

// reachableFrom returns the given names and those of the functions that they refer to, directly
// or through other functions. A kernel has no body in Go, so what it jumps to does not count.
func reachableFrom(pf *pkgFuncs, names ...string) map[string]bool {
	reached := map[string]bool{}
	var visit func(name string)
	visit = func(name string) {
		fn := pf.funcs[name]
		if fn == nil || reached[name] {
			return
		}
		reached[name] = true
		ast.Inspect(fn, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok {
				visit(id.Name)
			}
			return true
		})
	}
	for _, name := range names {
		visit(name)
	}
	return reached
}

// TestArmGateProblems breaks a correct kernel in one way at a time. The statements that a kernel may
// and may not hold share two kernels, because every case starts the assembler: there a comment
// names the problem that the statement has to give.
func TestArmGateProblems(t *testing.T) {
	const (
		macro = `#define GO_UNLESS_ARMV6(ref) \
	MOVBU ·hasARMv6(SB), R12 \
	CMP   $0, R12            \
	BNE   2(PC)              \
	RET   ref
`
		text = "TEXT ·kernel(SB), 4, $0-28\n" // 4 is NOSPLIT
		gate = "\tGO_UNLESS_ARMV6(·kernelGo(SB))\n"
		rest = "\tMOVW $0, R3\n\tMOVW R3, ret+24(FP)\n\tWORD $0xE12FFF1E // BX LR\n"

		unframed = `#define DONE ADD R1, R2; RET
TEXT ·kernel(SB), 4, $0-36
	GO_UNLESS_ARMV6(·kernelGo(SB))
	MOVW    a_base+0(FP), R0
	MOVW.EQ b_base+12(FP), R12
	MOVW    $·table(SB), R4
	MOVH    ·table+2(SB), R4
	MOVW    R0, ret_hi+28(FP)
	MOVW    R0, ret1+32(FP)
	B       loop
loop:
	BNE     done
	BGT     loop
done:
	BIC     $3, R0
	RET     ·kernelRest(SB)
	WORD    $0xE12FFF1E       // BX LR
	RET                       // want frame size
	DONE                      // want frame size
	RET.EQ                    // want does not know
	RET     (R14)             // want does not know
	RET     ·kernelRest+4(SB) // want does not know
	B       ·kernelRest(SB)   // want does not know
	BL      ·kernelRest(SB)   // want does not know
	BL      loop              // want does not know
	BNE     2(PC)             // want does not know
	MOVW    a_base+0(FP), R14 // want uses R14
	WORD    $0xE1A0400E       // want "mov r4, lr" uses R14
	B       (R1)              // want does not know
	BX      (R1)              // want does not know
	MOVW    R1, R15           // want does not know
	MOVW    a_base+0(FP), R15 // want does not know
	MOVW    R0, 4(R13)        // want does not know
	MOVW    R0, ·table(SB)    // want does not know
	MOVW    $a_base+0(FP), R0 // want does not know
	MOVW.P  R0, ret+24(FP)    // want does not know
	MOVW    R0, a_base+0(FP)  // want argument slot
	WORD    $·table(SB)       // want does not know
	WORD    $0xFFFFFFFF       // want does not know
	WORD    $0xE58D0004       // want "str r0, [sp, #4]" uses
	WORD    $0xE1A0F00E       // want "mov pc, lr" uses an argument
	WORD    $0x0A000000       // want "beq .+0x4" uses
	WORD    $0xE12FFF11       // want "bx r1" uses
	WORD    $0xE12FFF31       // want "blx r1" uses
	WORD    $0xE92D4010       // want "push {r4, lr}" uses an argument
	WORD    $0xE49D4004       // want "pop {r4}" uses
GLOBL ·table(SB), 24, $4
`
		framed = `TEXT ·kernel(SB), 4, $8-32
	GO_UNLESS_ARMV6(·kernelGo(SB))
	MOVW R7, lag-4(SP)
	MOVW lag-4(SP), R14
	MOVW R0, lo+24(FP)
	MOVW R0, hi+28(FP)
	RET  ·kernelRest(SB)
	RET
	WORD $0xE12FFF1E          // want frame size
	WORD $0x012FFF1E          // want "bxeq lr" uses
	MOVW R0, a_base+0(FP)     // want argument slot
	RET.EQ ·kernelRest(SB)    // want does not know
	MOVM.IA (R0), [R14-R11]   // want does not know
	MOVW R0, a_base+12(SP)    // want does not know
	MOVW a_base+12(SP), R0    // want does not know
	MOVW $lag-4(SP), R0       // want does not know
`

		flag    = "var hasARMv6 = cpu.ARM.ARMv6\n"
		decl    = "func kernel(a, b []int16) int32\n"
		ref     = "func kernelGo(a, b []int16) int32 { return 0 }\n"
		restGo  = "func kernelRest(a, b []int16) int32 { return 0 }\n"
		caller  = "func Kernel(x, y []int16) int32 { return kernel(x, y) }\n"
		second  = "func second(a, b []int16) int32\n\nfunc Second(x, y []int16) int32 { return second(x, y) }\n"
		prelude = "package p\n\nvar cpu struct{ ARM struct{ ARMv6 bool } }\n"

		noGate = "does not start with NOSPLIT and GO_UNLESS_ARMV6"
	)
	const asm, src = macro + text + gate + rest, prelude + flag + decl + ref + caller
	results := func(list string) string { return strings.ReplaceAll(src+restGo, "16) int32", "16) "+list) }
	for _, tt := range []struct{ name, asm, src, want string }{
		{"correct", asm, src, ""},
		{"statements without a frame", macro + unframed, results("(int64, int32)"), ""},
		{"statements with a frame", macro + framed, results("(lo, hi int32)"), ""},

		{"no TEXT", macro, src, "no TEXT line"},
		{"kernel outside the build", asm + "#ifdef GOARM_7\nTEXT ·hidden(SB), 4, $0-28\n\tRET\n#endif\n", src, "hidden: is not part of the build"},
		{"second kernel without a gate", asm + strings.ReplaceAll(text+rest, "kernel", "second"), src + second, "second: " + noGate},
		{"gate after another statement", macro + text + "\tMOVW $0, R3\n" + gate + rest, src, noGate},
		{"stack check before the gate", strings.Replace(asm, "(SB), 4, $0", "(SB), 0, $8", 1), src, noGate},
		{"gate on another flag", strings.Replace(asm, "·hasARMv6", "·hasNEON", 1), src, noGate},
		{"inverted gate", strings.Replace(asm, "BNE", "BEQ", 1), src, noGate},
		{"gate that skips too much", strings.Replace(asm, "2(PC)", "3(PC)", 1), src, noGate},
		{"flag that is always set", asm, strings.Replace(src, flag, "var hasARMv6 = true\n", 1), "does not come from cpu.ARM.ARMv6"},
		{"called from dead code", asm, strings.Replace(src, "func Kernel(", "func unused(", 1), "no exported function"},
		{"kernel without a result", asm, strings.NewReplacer("16) int32\n", "16)\n", "16) int32 { return 0 }", "16) {}").Replace(src), "argument slot"},

		{"reference with other names", asm, strings.Replace(src, "kernelGo(a, b []int16) int32", "kernelGo(x []int16, y []int16) (sum int32)", 1), ""},
		{"reference with another parameter", asm, strings.Replace(src, "kernelGo(a, b []int16)", "kernelGo(a []int16, b []int32)", 1), "jumps to kernelGo func([]int16, []int32) (int32)"},
		{"reference in assembly", asm, strings.Replace(src, ref, "func kernelGo(a, b []int16) int32\n", 1), "not a Go function"},
		{"R9 and a package variable", asm + "\tMOVW R0, R9\n\tMOVBU ·hasARMv6(SB), R4\n", src, "through R9"},
		{"R9 in a WORD and a package variable", asm + "\tMOVW $·hasARMv6(SB), R4\n\tWORD $0xE1A09000 // MOV R9, R0\n", src, "through R9"},
		{"branch to a label in the gate", text + "\tMOVBU ·hasARMv6(SB), R12\n\tCMP $0, R12\n\tBNE 2(PC)\nref:\n\tRET ·kernelGo(SB)\n\tBGE ref // want into the gate\n\tB ref // want into the gate\n" + rest, src, ""},
		{"second jump to the reference", asm + "\tRET ·kernelGo(SB) // want armJumps does not list\n", src, "leads to its reference"},
		{"jump to the reference through two functions", asm + "\tRET ·kernelRest(SB)\n", src + strings.Replace(restGo, "return 0", "return wrap(a, b)", 1) + "func wrap(a, b []int16) int32 { return kernelGo(a, b) }\n", "leads to its reference"},
		{"jump to a rest with another result", asm + "\tRET ·kernelRest(SB)\n", src + strings.Replace(restGo, "int32 {", "int64 {", 1), "jumps to kernelRest"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			file := filepath.Join(t.TempDir(), "p_arm.s")
			if err := os.WriteFile(file, []byte(tt.asm), 0o600); err != nil {
				t.Fatal(err)
			}
			listing := runGo(t, "arm", "tool", "asm", "-debug", "-p", "p", "-o", file+".o", file)
			got := armGateProblems(tt.asm, parseArmListing(listing, "p"), parseDispatchSource(t, tt.src), []string{"kernel to kernelRest"})
			var want []string
			for _, m := range regexp.MustCompile(`// want (.+)`).FindAllStringSubmatch(tt.asm+"// want "+tt.want, -1) {
				want = append(want, m[1])
			}
			if !slices.EqualFunc(got, want, strings.Contains) {
				t.Errorf("got %q, want problems that contain %q", got, want)
			}
		})
	}
}
