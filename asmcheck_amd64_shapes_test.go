package simd

// These tests pin the rules of the dispatch checks on small parsed sources. Each case is a shape
// the checks must either accept or refuse.

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"
)

// parseDispatchSource parses one Go source into the pkgFuncs the dispatch
// check works on.
func parseDispatchSource(t *testing.T, src string) *pkgFuncs {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), "src.go", src, parser.SkipObjectResolution)
	if err != nil {
		t.Fatalf("parse: %v\n%s", err, src)
	}
	pf := &pkgFuncs{funcs: map[string]*ast.FuncDecl{}, varInits: map[string]ast.Expr{}}
	for _, d := range f.Decls {
		switch decl := d.(type) {
		case *ast.FuncDecl:
			if decl.Recv == nil {
				pf.funcs[decl.Name.Name] = decl
			}
		case *ast.GenDecl:
			collectVarInits(decl, pf.varInits)
		}
	}
	return pf
}

// TestGatePolarityBooleanStructure pins how the shared gate walk reads && and
// ||. A disjunction only gates when both sides do, since either side alone can
// make it true; under a negation the roles of && and || swap. Before this rule
// was written down, `cpu.X86.AVX || x` counted as an AVX gate.
func TestGatePolarityBooleanStructure(t *testing.T) {
	idents := map[string]bool{"AVX": true, "AVX2": true}
	pf := &pkgFuncs{funcs: map[string]*ast.FuncDecl{}, varInits: map[string]ast.Expr{}}
	cases := []struct {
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
	}
	for _, c := range cases {
		e, err := parser.ParseExpr(c.cond)
		if err != nil {
			t.Fatalf("parse %q: %v", c.cond, err)
		}
		if got := positiveGate(e, pf, idents); got != c.positive {
			t.Errorf("positiveGate(%s) = %v, want %v", c.cond, got, c.positive)
		}
		if got := negativeGate(e, pf, idents); got != c.negative {
			t.Errorf("negativeGate(%s) = %v, want %v", c.cond, got, c.negative)
		}
	}
}

// TestGateShapesThatOnlySometimesRequireTheFeature pins shapes that read like a
// gate but let the kernel run without the feature, such as a predicate with an
// ungated `return true`, a case list where one expression is ungated (a case
// list is an implicit ||), and a predicate that calls itself, which must be
// refused rather than recursing without bound. Next to them it pins the shapes
// that do require it, among them a reference in the right operand of && or ||,
// which short-circuit evaluation reaches only after the gate held.
func TestGateShapesThatOnlySometimesRequireTheFeature(t *testing.T) {
	const prelude = "package p\n\nvar cpu struct{ X86 struct{ AVX bool } }\n\nfunc kernel() {}\n\n"
	cases := []struct {
		name        string
		body        string
		wantUngated int
	}{
		{
			name: "a predicate whose every non-false return is a gate is accepted",
			body: `
func ok(n int) bool { if n < 4 { return false }; return cpu.X86.AVX }
func d(n int) { if ok(n) { kernel() } }
`,
		},
		{
			name: "a predicate with an ungated return true is refused",
			body: `
func leaky(n int) bool { if n < 4 { return true }; return cpu.X86.AVX }
func d(n int) { if leaky(n) { kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "a return inside a nested function literal does not count",
			body: `
func p(n int) bool { f := func() bool { return true }; _ = f; return cpu.X86.AVX }
func d(n int) { if p(n) { kernel() } }
`,
		},
		{
			name: "a self-recursive predicate is refused",
			body: `
func p(n int) bool { return p(n) }
func d(n int) { if p(n) { kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "mutually recursive predicates are refused",
			body: `
func p(n int) bool { return q(n) }
func q(n int) bool { return p(n) }
func d(n int) { if p(n) { kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "a predicate with named results is refused",
			body: `
func ok3(n int) (r bool) { if n < 2 { r = true; return }; return cpu.X86.AVX }
func d(n int) { if ok3(n) { kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "a predicate returning a cached gate is accepted",
			body: `
var hasAVX = cpu.X86.AVX
func p(n int) bool { return hasAVX && n > 8 }
func d(n int) { if p(n) { kernel() } }
`,
		},
		{
			name: "a predicate calling a predicate is accepted",
			body: `
func inner() bool { return cpu.X86.AVX }
func outer(n int) bool { return n > 8 && inner() }
func d(n int) { if outer(n) { kernel() } }
`,
		},
		{
			name: "a cached var initialized from a predicate is accepted",
			body: `
func inner() bool { return cpu.X86.AVX }
var ok = inner()
func d() { if ok { kernel() } }
`,
		},
		{
			name: "a chain of predicates deeper than the walk bound is refused",
			body: `
func p1() bool { return p2() }
func p2() bool { return p3() }
func p3() bool { return p4() }
func p4() bool { return p5() }
func p5() bool { return cpu.X86.AVX }
func d() { if p1() { kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "a tagged switch case is refused",
			body: `
func d(v bool) { switch v { case cpu.X86.AVX: kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "a case entered by fallthrough is refused",
			body: `
func d(n int) { switch { case n > 8: fallthrough; case cpu.X86.AVX: kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "a case list where every expression is a gate is accepted",
			body: `
func d(n int) { switch { case cpu.X86.AVX && n > 8, cpu.X86.AVX: kernel() } }
`,
		},
		{
			name: "a case list with one ungated expression is refused",
			body: `
func d(n int) { switch { case cpu.X86.AVX, n > 8: kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "the right operand of && after a gate is accepted",
			body: `
func d(n int) { if cpu.X86.AVX && n > 8 && !kernel() {} }
`,
		},
		{
			name: "the left operand of && before a gate is refused",
			body: `
func d() { if kernel() && cpu.X86.AVX {} }
`,
			wantUngated: 1,
		},
		{
			name: "the right operand of || after a gate is refused",
			body: `
func d() { if cpu.X86.AVX || kernel() {} }
`,
			wantUngated: 1,
		},
		{
			name: "the right operand of || after a negated gate is accepted",
			body: `
func d() { if !cpu.X86.AVX || kernel() {} }
`,
		},
		{
			name: "the right operand of && after a negated gate is refused",
			body: `
func d() { if !cpu.X86.AVX && kernel() {} }
`,
			wantUngated: 1,
		},
		{
			name: "a gated && under a negation is accepted",
			body: `
func d() { if !(cpu.X86.AVX && kernel()) {} }
`,
		},
		{
			name: "the default clause next to a gated case is refused",
			body: `
func d() { switch { case cpu.X86.AVX: default: kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "the else branch of a gate is refused",
			body: `
func d() { if cpu.X86.AVX { return } else { kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "code after a return without the feature is accepted",
			body: `
func d() { if !cpu.X86.AVX { return }; kernel() }
`,
		},
		{
			name: "code after a negated gate that does not leave is refused",
			body: `
func d(n int) { if !cpu.X86.AVX { n++ }; kernel() }
`,
			wantUngated: 1,
		},
		{
			name: "a local variable holding a gate is accepted",
			body: `
func d(n int) { ok := cpu.X86.AVX && n > 8; if ok { kernel() } }
`,
		},
		{
			name: "a parameter that is assigned a gate after the test is refused",
			body: `
func d(ok bool) { if ok { kernel() }; ok = cpu.X86.AVX; _ = ok }
func e() { d(true) }
`,
			wantUngated: 1,
		},
		{
			name: "a parameter with the name of a package gate is refused",
			body: `
var hasAVX = cpu.X86.AVX
func d(hasAVX bool) { if hasAVX { kernel() } }
func e() { d(true) }
`,
			wantUngated: 1,
		},
		{
			name: "a local that hides a package gate with something else is refused",
			body: `
var hasAVX = cpu.X86.AVX
func d(f func() (int, bool)) { if _, hasAVX := f(); hasAVX { kernel() } }
`,
			wantUngated: 1,
		},
		{
			name: "a local that is assigned twice is refused",
			body: `
func d() { ok := true; if ok { kernel() }; ok = cpu.X86.AVX; _ = ok }
`,
			wantUngated: 1,
		},
		{
			name: "a helper called only from gated code is accepted",
			body: `
func k() { kernel() }
func d() { if cpu.X86.AVX { k() } }
`,
		},
		{
			name: "a helper with one ungated call is refused",
			body: `
func k() { kernel() }
func d() { if cpu.X86.AVX { k() } }
func e() { k() }
`,
			wantUngated: 1,
		},
		{
			name: "a reference in a gated case list before the gate is refused",
			body: `
func d() { switch { case kernel() && cpu.X86.AVX: } }
`,
			wantUngated: 1,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			pf := parseDispatchSource(t, prelude+c.body)
			ungated, refs := ungatedDispatches("kernel", pf, map[string]bool{"AVX": true})
			if refs == 0 {
				t.Fatal("no reference to kernel found; the fixture is broken")
			}
			if len(ungated) != c.wantUngated {
				t.Errorf("ungated references = %v, want %d", ungated, c.wantUngated)
			}
		})
	}
}
