package asmcheck

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// checkFiles runs CheckDispatch on a package that consists of the given files.
func checkFiles(t *testing.T, goos, goarch string, files map[string]string) ([]DispatchIssue, error) {
	t.Helper()
	dir := t.TempDir()
	for name, src := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(src), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return CheckDispatch(dir, goos, goarch)
}

// missing runs CheckDispatch on a package with one assembly and one Go file and returns the Feature
// of each finding, "" for one that is not about a feature.
func missing(t *testing.T, goarch, asm, src string) string {
	t.Helper()
	issues, err := checkFiles(t, "linux", goarch, map[string]string{"p.s": asm, "p.go": src})
	if err != nil {
		t.Fatal(err)
	}
	features := make([]string, 0, len(issues))
	for _, issue := range issues {
		if issue.Kernel != "kernel" || issue.Message == "" || !issue.Pos.IsValid() {
			t.Errorf("incomplete finding %+v", issue)
		}
		features = append(features, "["+issue.Feature+"]")
	}
	return strings.Join(features, "")
}

const (
	avxKernel = "TEXT ·kernel(SB), 4, $0\n\tVADDPS Y0, Y1, Y2\n\tRET\n"

	dispatchPrelude = `package p

import (
	"example.com/bar"
	"example.com/foo"
	"github.com/tphakala/simd/cpu"
	simdcpu "github.com/tphakala/simd/cpu"
	syscpu "golang.org/x/sys/cpu"
)

func kernel() bool

`
)

// TestCheckDispatchFeatures runs a kernel with one instruction behind one condition and pins which
// feature is then missing: what each instruction needs, and which flag proves what.
func TestCheckDispatchFeatures(t *testing.T) {
	for _, tt := range []struct{ goarch, instr, gate, want string }{
		{"amd64", "VMOVD AX, X0", "cpu.X86.SSE42", "[AVX]"},
		{"amd64", "VMOVD AX, X0", "cpu.X86.FMA", "[AVX]"},
		{"amd64", "VMOVD AX, X0", "cpu.X86.F16C", ""},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.AVX", "[AVX2]"},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.AVX2", ""},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.AVXVNNI", ""},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.AVX512F", ""},
		{"amd64", "VFMADD231PS Y0, Y1, Y2", "cpu.X86.AVX2", "[FMA]"},
		{"amd64", "VFMADD231PS Y0, Y1, Y2", "cpu.X86.AVX && cpu.X86.FMA", ""},
		{"amd64", "VFMADD231PS Z0, Z1, Z2", "cpu.X86.AVX2 && cpu.X86.FMA", "[AVX512F]"},
		{"amd64", "VFMADD231PS Z0, Z1, Z2", "cpu.X86.AVX512VL", ""},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.ARM64.AVX2", "[AVX2]"}, // never set on amd64
		{"amd64", "SHLXQ AX, BX, CX", "cpu.X86.AVX2", "[BMI2]"},
		{"amd64", "SHLXQ AX, BX, CX", "cpu.X86.BMI2", ""},
		{"amd64", "PEXTRQ $1, X0, AX", "true", ""}, // SSE4.1, not the BMI2 instruction PEXTQ
		{"arm64", "WORD $0x4E228420", "true", "[NEON]"},
		{"arm64", "WORD $0x4E228420", "cpu.ARM64.DOTPROD", ""},
	} {
		asm := "TEXT ·kernel(SB), 4, $0\n\t" + tt.instr + "\n\tRET\n"
		if got := missing(t, tt.goarch, asm, dispatchPrelude+"func D() { if "+tt.gate+" { kernel() } }\n"); got != tt.want {
			t.Errorf("%s behind %s: missing %q, want %q", tt.instr, tt.gate, got, tt.want)
		}
	}
	// The kernel needs AVX too, but a gate for AVX2 covers that, so there is one finding.
	asm := "#define ADD(a) VPADDD a, a, a\nTEXT ·kernel(SB), 4, $0\n\tVMOVD AX, X0\n\tADD(Y0)\n\tADD(Y1)\n\tRET\n"
	if got := missing(t, "amd64", asm, dispatchPrelude+"func D() { kernel() }\n"); got != "[AVX2]" {
		t.Errorf("instruction in a macro: missing %q, want [AVX2]", got)
	}
}

// TestCheckDispatchConditions pins how the check reads && and ||. A
// disjunction only gates when both sides do, since either side alone can make
// it true; under a negation the roles of && and || swap.
func TestCheckDispatchConditions(t *testing.T) {
	for _, tt := range []struct {
		cond     string
		positive bool // the then-branch of `if cond` requires the feature
		negative bool // code after `if cond { return }` requires the feature
	}{
		{cond: "cpu.X86.AVX", positive: true},
		{cond: "cpu.X86.AVX && n > 8", positive: true},
		{cond: "cpu.X86.AVX || n > 8"},
		{cond: "cpu.X86.AVX || cpu.X86.AVX2", positive: true},
		{cond: "!(!cpu.X86.AVX || n < 8)", positive: true},
		{cond: "!(!cpu.X86.AVX && n < 8)"},
		{cond: "!cpu.X86.AVX", negative: true},
		{cond: "!cpu.X86.AVX || n < 8", negative: true},
		{cond: "!cpu.X86.AVX && n < 8"},
		{cond: "!(cpu.X86.AVX && n > 8)", negative: true},
		{cond: "!(cpu.X86.AVX || n > 8)"},
		{cond: "!cpu.X86.AVX && !cpu.X86.AVX2", negative: true},
	} {
		if got := missing(t, "amd64", avxKernel, dispatchPrelude+"func D(n int) { if "+tt.cond+" { kernel() } }\n") == ""; got != tt.positive {
			t.Errorf("if %s { kernel() }: accepted = %v, want %v", tt.cond, got, tt.positive)
		}
		if got := missing(t, "amd64", avxKernel, dispatchPrelude+"func D(n int) { if "+tt.cond+" { return }; kernel() }\n") == ""; got != tt.negative {
			t.Errorf("if %s { return }; kernel(): accepted = %v, want %v", tt.cond, got, tt.negative)
		}
	}
}

// TestCheckDispatchShapes pins which shapes of Go code around a kernel that needs AVX the check
// accepts. Most of the refused ones run the kernel without the feature although a test of the flag
// is near. safe is a correct dispatcher, so that only the code beside it can be at fault.
func TestCheckDispatchShapes(t *testing.T) {
	const (
		safe    = "func Safe() { if cpu.X86.AVX { kernel() } }\n"
		ungated = "[AVX]"
	)
	for _, tt := range []struct{ name, src, want string }{
		// Predicates.
		{"a predicate whose every non-false return is a gate", `
func ok(n int) bool { if n < 4 { return false }; return cpu.X86.AVX }
func D(n int) { if ok(n) { kernel() } }`, ""},
		{"a predicate with an ungated return true", `
func leaky(n int) bool { if n < 4 { return true }; return cpu.X86.AVX }
func D(n int) { if leaky(n) { kernel() } }`, ungated},
		{"a negated predicate", `
func ok() bool { return cpu.X86.AVX }
func D() { if !ok() { kernel() } }`, ungated},
		{"a return inside a nested function literal does not count", `
func p(n int) bool { f := func() bool { return true }; _ = f; return cpu.X86.AVX }
func D(n int) { if p(n) { kernel() } }`, ""},
		{"a predicate that returns a constant with the name false", `
const false = true
func ok(n int) bool { if n < 4 { return false }; return cpu.X86.AVX }
func D(n int) { if ok(n) { kernel() } }`, ungated},
		{"mutually recursive predicates", `
func p(n int) bool { return q(n) }
func q(n int) bool { return p(n) }
func D(n int) { if p(n) { kernel() } }`, ungated},
		{"a predicate with named results", `
func ok(n int) (r bool) { if n < 2 { r = true; return }; return cpu.X86.AVX }
func D(n int) { if ok(n) { kernel() } }`, ungated},
		{"a gate behind two variables and two predicates", `
var hasAVX = cpu.X86.AVX
func inner() bool { return hasAVX }
func outer() bool { return inner() }
var ok = outer()
func D(n int) { if ok && n > 8 { kernel() } }`, ""},

		// Switches.
		{"a tagged switch", `
func D(v bool) { switch v { case cpu.X86.AVX: kernel() } }`, ungated},
		{"a case entered by fallthrough", `
func D(n int) { switch { case n > 8: goto next; next: fallthrough; case cpu.X86.AVX: kernel() } }`, ungated},
		{"a case list where every expression is a gate", `
func D(n int) { switch { case cpu.X86.AVX && n > 8, cpu.X86.AVX: kernel() } }`, ""},
		{"a case list with one ungated expression", `
func D(n int) { switch { case cpu.X86.AVX, n > 8: kernel() } }`, ungated},
		{"a use in a case list before the gate", `
func D() { switch { case kernel() && cpu.X86.AVX: } }`, ungated},
		{"the default clause next to a gated case", `
func D() { switch { case cpu.X86.AVX: default: kernel() } }`, ungated},

		// Order of evaluation.
		{"the right operand of && after a gate", `
func D(n int) { if cpu.X86.AVX && n > 8 && !kernel() {} }`, ""},
		{"the left operand of && before a gate", `
func D(n int) { if kernel() && cpu.X86.AVX && n > 8 {} }`, ungated},
		{"the right operand of || after a gate", `
func D() { if cpu.X86.AVX || kernel() {} }`, ungated},
		{"the right operand of || after a negated gate", `
func D() { if !cpu.X86.AVX || kernel() {} }`, ""},

		// Branches and early returns.
		{"the else branch of a gate", `
func D() { if cpu.X86.AVX { return } else { kernel() } }`, ungated},
		{"code after a negated gate that does not leave", `
func D(n int) { if !cpu.X86.AVX { n++ }; kernel() }`, ungated},
		{"code after a negated gate with an empty body", `
func D() { if !cpu.X86.AVX {}; kernel() }`, ungated},
		{"code after a negated gate that calls another function with the name panic", `
func panic(string) {}
func D() { if !cpu.X86.AVX { panic("no AVX") }; kernel() }`, ungated},
		{"code after an early return in the same case", `
func D(n int) { switch n { case 1: if !cpu.X86.AVX { return }; kernel() } }`, ""},
		{"code after an early return in the same select clause", `
func D(c chan int) { select { case <-c: if !cpu.X86.AVX { return }; kernel() } }`, ""},
		{"a use in a case list before an early return in the case", `
func D() { switch { case kernel(): if !cpu.X86.AVX { return } } }`, ungated},
		{"code before an early return", `
func D() { kernel(); if !cpu.X86.AVX { return } }`, ungated},
		{"code after a negated gate that panics", `
func D() { if !cpu.X86.AVX { panic("no AVX") }; kernel() }`, ""},
		{"a goto over an early return", `
func D(n int) { if n > 8 { goto run }; if !cpu.X86.AVX { return }; run: kernel() }`, ungated},

		{"the kernel as its own condition", `
func D() { if kernel() { kernel() } }`, ungated + ungated},

		// What a name stands for.
		{"package cpu under another name", `
var hasAVX = simdcpu.X86.AVX
func D() { if hasAVX { kernel() } }`, ""},
		{"another package with the name cpu", `
func D() { if syscpu.X86.AVX { kernel() } }`, ungated},
		{"a struct field with the name of the flag", `
func D(opts struct{ AVX bool }) { if opts.AVX { kernel() } }`, ungated},
		{"a copy of the flags", `
func D() { f := cpu.X86; f.AVX = true; if f.AVX { kernel() } }`, ungated},
		{"a variable with the name of the flag", `
var AVX = true
func D() { if AVX { kernel() } }`, ungated},
		{"a local variable that holds a gate", `
func D(n int) { ok := cpu.X86.AVX && n > 8; if ok { kernel() } }`, ""},
		{"a parameter that hides a package gate", `
var hasAVX = cpu.X86.AVX
func D(hasAVX bool) { if hasAVX { kernel() } }`, ungated},
		{"a local variable that hides a package gate", `
var hasAVX = cpu.X86.AVX
func D() { var hasAVX = true; if hasAVX { kernel() } }`, ungated},
		{"local variables that a call sets", `
var hasAVX = cpu.X86.AVX
func D(f func() (int, bool)) { _, ok := f(); var _, hasAVX = f(); if ok && hasAVX { kernel() } }`, ungated},

		// Flags that change.
		{"a package gate that init sets", `
var hasAVX = cpu.X86.AVX
func init() { hasAVX = true }
func D() { if hasAVX { kernel() } }`, ungated},
		{"a local gate that a short declaration sets again", `
func D() { ok := cpu.X86.AVX; n, ok := 1, true; if ok && n > 0 { kernel() } }`, ungated},
		{"a package gate that a range clause sets", `
var hasAVX = cpu.X86.AVX
func init() { for _, hasAVX = range []bool{true} {} }
func D() { if hasAVX { kernel() } }`, ungated},
		{"a package gate whose address is taken", `
var hasAVX = cpu.X86.AVX
func init() { p := &(hasAVX); *p = true }
func D() { if hasAVX { kernel() } }`, ungated},

		// Helpers.
		{"helpers that are used only behind a gate", `
func k() { kernel() }
func a() { k() }
func b() { k() }
func m() { a(); b() }
func D() { if cpu.X86.AVX { m() } }`, ""},
		{"a helper with one ungated use", `
func k() { kernel() }
func D() { if cpu.X86.AVX { k() } }
func E() { k() }`, ungated},
		{"a helper without a use", safe + `
func k() { kernel() }`, ungated},
		{"helpers that call each other", `
func j(n int) { if n > 0 { k(n - 1) } }
func k(n int) { kernel(); j(n) }
func D() { if cpu.X86.AVX { k(1) } }`, ungated},
		{"an exported helper", safe + `
func K() { kernel() }
func D() { if cpu.X86.AVX { K() } }`, ungated},
		{"a method", safe + `
type T struct{}
func (T) run() { kernel() }
func D() { if cpu.X86.AVX { T{}.run() } }`, ungated},
		{"a method that tests the flag", `
type T struct{}
func (T) run() { if cpu.X86.AVX { kernel() } }`, ""},
		{"an init function that tests the flag", `
func init() { if cpu.X86.AVX { kernel() } }`, ""},
		{"a main function that tests the flag", `
func main() { if cpu.X86.AVX { kernel() } }`, ""},

		// Uses that are not calls in a function.
		{"a package variable that is set by the kernel", safe + `
var ok = kernel()`, ungated},
		{"a value behind an imported key", safe + `
var runs = map[string]func() bool{foo.Name: kernel}`, ungated},
		{"a write to a gate behind an imported key", `
func D() { ok := cpu.X86.AVX; _ = map[string]*bool{foo.Name: &ok}; if ok { kernel() } }`, ungated},
		{"a use in a file that imports a path ending in the name of the helper", `
func bar() { kernel() }
func D() { if cpu.X86.AVX { bar() } }
func E() { bar() }`, ungated},
		{"a gate in a file that imports a path ending in the name of the gate", `
var bar = cpu.X86.AVX
func D() { if bar { kernel() } }`, ""},

		// Kernels that never run.
		{"a use in a function that nothing calls", `
func d() { if cpu.X86.AVX { kernel() } }`, "[]"},
		{"no use", "", "[]"},
		{"other things with the name of the kernel", `
type T struct { kernel func() bool }
func D(t T) { kernel := t.kernel; _ = T{kernel: kernel} }`, "[]"},
		{"a field with the name of the kernel in code that depends on an import", `
type T struct { kernel func() bool }
func D() { if cpu.X86.AVX { foo.New().(*T).kernel(); _ = map[string]T{foo.Name: {kernel: nil}} } }`, "[]"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := missing(t, "amd64", avxKernel, dispatchPrelude+tt.src+"\n"); got != tt.want {
				t.Errorf("missing %q, want %q", got, tt.want)
			}
		})
	}
	if got := missing(t, "amd64", strings.Replace(avxKernel, "(SB)", "+0 (SB)", 1), dispatchPrelude+safe); got != "" {
		t.Errorf("another spelling of the TEXT line: missing %q, want no finding", got)
	}
	issues, err := checkFiles(t, "linux", "amd64", map[string]string{
		"p.s":  strings.ReplaceAll(avxKernel, "kernel", "Kernel"),
		"p.go": strings.ReplaceAll(dispatchPrelude, "kernel", "Kernel"),
	})
	if err != nil || len(issues) != 1 || issues[0].Feature != featureAVX {
		t.Errorf("exported kernel: got %v, %v, want one finding about AVX", issues, err)
	}
}

// TestCheckDispatchReadsTheBuild pins that the check reads the files that go build selects for the
// target, which is not the host here: a use in a file without an architecture in its name counts,
// and a file for another target or behind a tag does not.
func TestCheckDispatchReadsTheBuild(t *testing.T) {
	const gated, ungated = "func D() { if cpu.X86.AVX || cpu.ARM64.NEON { kernel() } }\n", "func D() { kernel() }\n"
	for goarch, tag := range map[string]string{"amd64": "amd64.v1", "arm64": "arm64.v8.0"} {
		// Every Go release sets the regabiwrappers tag on the hosts that have these architectures.
		build := "plan9 && !cgo && !special && !goexperiment.regabiwrappers && " + tag
		files := map[string]string{
			"kernel_" + goarch + ".s": avxKernel,
			"kernel_riscv64.s":        "not read",
			"dispatch.go":             "//go:build " + build + "\n\n" + dispatchPrelude + ungated,
			"other.go":                "//go:build !(" + build + ")\n\n" + dispatchPrelude + gated,
			"dispatch_test.go":        "package p\n\nfunc init() { kernel() }\n",
		}
		issues, err := checkFiles(t, "plan9", goarch, files)
		if err != nil {
			t.Fatal(err)
		}
		if len(issues) != 1 || filepath.Base(issues[0].Pos.Filename) != "dispatch.go" || issues[0].Pos.Line != 15 {
			t.Errorf("%s: got %v, want one finding in line 15 of dispatch.go", goarch, issues)
		}
	}
}

// TestCheckDispatchUnreadable pins that code which the check cannot follow is an error or a finding.
func TestCheckDispatchUnreadable(t *testing.T) {
	const src = dispatchPrelude + "func D() { if cpu.X86.AVX || cpu.ARM64.NEON { kernel() } }\n"
	for _, tt := range []struct{ name, goarch, asm, src, want string }{
		{"static function", "amd64", avxKernel + "TEXT help<>(SB), 4, $0\n\tRET\n", src, "package qualifier"},
		{"static function with a middle dot", "amd64", avxKernel + "\tRET; TEXT ·help<>(SB), 4, $0\n\tRET\n", src, "static functions"},
		{"call", "amd64", "TEXT ·kernel(SB), 4, $0\n\tCALL ·other(SB)\n\tRET\n", src, "CALL"},
		{"jump to another function", "amd64", "TEXT ·kernel(SB), 4, $0\n\tJMP ·other(SB)\n", src, "not a label"},
		{"no assembly for the target", "amd64", "//go:build arm64\n\n" + avxKernel, src, "no assembly file"},
		{"syntax error", "amd64", avxKernel, src + "}", "p.go:"},
		{"another architecture", "riscv64", avxKernel, src, "riscv64"},
	} {
		_, err := checkFiles(t, "linux", tt.goarch, map[string]string{"p.s": tt.asm, "p.go": tt.src})
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: got error %v, want one that contains %q", tt.name, err, tt.want)
		}
	}
	if got := missing(t, "amd64", avxKernel, "package p\n"); got != "[]" {
		t.Errorf("kernel without a Go declaration: missing %q, want a finding without a feature", got)
	}
	// Only a kernel of the same file runs a static function, so the check leaves it out on arm64.
	static := "TEXT ·kernel(SB), 4, $0\n\tRET\nTEXT ·help<>(SB), 4, $0\n\tRET\n"
	if got := missing(t, "arm64", static, src); got != "[NEON]" {
		t.Errorf("static function on arm64: missing %q, want only [NEON] for the kernel beside it", got)
	}
	// The arm64 scan does not expand macros, so it does not see that this one makes a TEXT line.
	asm := "#define KERNEL(name) TEXT name(SB), 4, $0; RET\nKERNEL(·kernel)\n"
	if got := missing(t, "arm64", asm, src); got != "[]" {
		t.Errorf("TEXT line from a macro: missing %q, want a finding without a feature", got)
	}
}
