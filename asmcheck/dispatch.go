package asmcheck

// This file checks the Go code that calls an assembly function (a kernel). A kernel that runs on a
// CPU without a feature it needs faults with SIGILL, and a kernel that never runs is not noticed at
// all, because the Go code beside it gives the same results.

import (
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// DispatchIssue is one finding of CheckDispatch.
type DispatchIssue struct {
	// Pos is the place in the Go code that names the kernel, or the declaration or the TEXT line of
	// the kernel if the finding is not about one place.
	Pos token.Position
	// Kernel is the name of the assembly function.
	Kernel string
	// Feature is the feature that the kernel needs and the Go code does not test, spelled like the
	// field of cpu.Features, for example AVX2, FMA or NEON. It is empty if the finding is not about
	// a feature.
	Feature string
	// Message explains the finding.
	Message string
}

// cpuPackage is the import path of the package whose flags count as gates.
const cpuPackage = "github.com/tphakala/simd/cpu"

// The features that a kernel can need, spelled like the fields of cpu.Features.
const (
	featureAVX    = "AVX"
	featureAVX2   = "AVX2"
	featureAVX512 = "AVX512F"
	featureFMA    = string(X86FeatureFMA)
	featureBMI2   = "BMI2"
	featureNEON   = "NEON"

	flagAVX512VL = "AVX512VL"
)

// establishedBy lists, for each feature, the flags of package cpu that prove it.
//
// Package cpu sets AVXVNNI only together with AVX2, and F16C only together with AVX. SIMD_DISABLE
// clears the AVX-512 flags with AVX2, AVX2 with AVX, and every arm64 flag with NEON. Every part
// with AVX-512 implements FMA3.
//
// FMA does not prove AVX, although package cpu sets it only together with AVX: a guard then names
// the vector tier that its kernel needs. AVX2 does not prove FMA, because they are two CPUID bits.
var establishedBy = map[string][]string{
	featureAVX:    {featureAVX, featureAVX2, "AVXVNNI", "F16C", featureAVX512, flagAVX512VL},
	featureAVX2:   {featureAVX2, "AVXVNNI", featureAVX512, flagAVX512VL},
	featureAVX512: {featureAVX512, flagAVX512VL},
	featureFMA:    {featureFMA, featureAVX512, flagAVX512VL},
	featureBMI2:   {featureBMI2},
	featureNEON:   {featureNEON, "FP16", "PMULL", "DOTPROD", "SVE", "SVE2"},
}

// dispatchTargets holds, for each GOARCH, the tag that the go command sets by default, the variable
// of package cpu with the flags, and the function that finds the kernels in a source.
var dispatchTargets = map[string]struct {
	tag   string
	flags string
	scan  func(src string) ([]dispatchKernel, error)
}{
	"amd64":     {"amd64.v1", "X86", scanAMD64Kernels},
	goarchARM64: {"arm64.v8.0", "ARM64", scanARM64Kernels},
}

// dispatchKernel is an assembly function and the features that it needs.
type dispatchKernel struct {
	name  string
	line  int
	needs []featureUse
}

// featureUse is the first instruction of a kernel that needs a feature.
type featureUse struct {
	feature string
	line    int
	text    string
}

// CheckDispatch reports where the Go code of the package in dir can run an assembly function (a
// kernel) on a CPU without a feature that the kernel needs, and which kernels it never runs. It
// reads the files that go build selects for goos and goarch, without cgo, build tags and
// goexperiment tags.
//
// The features of an amd64 kernel come from its instructions, after macro expansion: AVX, AVX2,
// AVX512F, FMA and BMI2, each spelled like the field of cpu.Features in
// github.com/tphakala/simd/cpu. The level of an instruction is the one that ScanX86Source gives it,
// so a hand-encoded one counts as AVX2, and an AVX-512 instruction without a Z register, a mask
// register or a suffix such as .Z counts as AVX or AVX2. An arm64 kernel always needs NEON, and a
// TEXT line in a block comment counts as one. CheckDispatch does not report other features, such as
// the SSE levels, F16C, AVXVNNI, AVX512VL, DOTPROD and FP16.
//
// A use of a kernel has to be behind a test of a cpu.X86 field of that package, or of a cpu.ARM64
// field on arm64. The test can be in the condition of an if, for its body but not for an else, in a
// case of a switch without a tag, to the left of && or ||, or in an earlier if that returns or
// panics, in a block or clause around the use that has no goto. It can read the field itself, a
// variable that is set only where it is declared, or a function of the package with an unnamed
// result whose every return is false or such a test, up to four of these deep. A use without a test
// is fine in a function that is not exported and not a method, if every use of that function is
// behind a test.
//
// A parameter, a struct field, a variable that is assigned later and a function of package cpu such
// as HasAVX2 prove nothing, whatever their value. Some code that depends on another package is not
// resolved, such as the value behind a key from that package in a map literal: a test there proves
// nothing, and a name there counts as the function or variable of the package in dir that is spelled
// like it. So a local variable there with the name of a kernel can hide that the kernel never runs.
//
// A kernel is never run if no exported function, method, init or main function or package variable
// leads to it. A function without a Go body whose TEXT line is not found is reported as well.
//
// CheckDispatch trusts the flags in package cpu. It does not see what other packages do, a function
// that go:linkname gives to one of them, or a kernel that assembly runs. It returns an error if the
// package has no assembly for the target, if a file does not parse, for a goarch other than amd64
// and arm64, for amd64 assembly that ScanX86UpperState cannot read, such as a CALL or a jump to
// another function, and for a static amd64 function (TEXT name<>).
func CheckDispatch(dir, goos, goarch string) ([]DispatchIssue, error) {
	target, ok := dispatchTargets[goarch]
	if !ok {
		return nil, fmt.Errorf("asmcheck: no dispatch rules for goarch %q", goarch)
	}
	ctx := build.Default
	ctx.GOOS, ctx.GOARCH, ctx.CgoEnabled = goos, goarch, false
	ctx.BuildTags, ctx.ToolTags = nil, []string{target.tag}
	files, err := ctx.ImportDir(dir, 0)
	if err != nil {
		return nil, fmt.Errorf("asmcheck: %w", err)
	}
	if len(files.SFiles) == 0 {
		return nil, fmt.Errorf("asmcheck: no assembly file in %s builds for %s/%s", dir, goos, goarch)
	}
	p, err := parseDispatch(dir, files.GoFiles, target.flags)
	if err != nil {
		return nil, err
	}
	var issues []DispatchIssue
	assembled := map[string]bool{}
	for _, name := range files.SFiles {
		file := filepath.Join(dir, name)
		src, err := os.ReadFile(file)
		if err != nil {
			return nil, fmt.Errorf("asmcheck: %w", err)
		}
		kernels, err := target.scan(string(src))
		if err != nil {
			return nil, fmt.Errorf("asmcheck: %s: %w", file, err)
		}
		for _, k := range kernels {
			assembled[k.name] = true
			issues = append(issues, p.check(file, k)...)
		}
	}
	for _, fn := range p.bodyless {
		if !assembled[fn.Name] {
			issues = append(issues, DispatchIssue{Pos: p.fset.Position(fn.Pos()), Kernel: fn.Name,
				Message: fmt.Sprintf("%s has no Go body, and its TEXT line was not found, so its dispatch is not checked", fn.Name)})
		}
	}
	return issues, nil
}

// staticTextRe matches the TEXT statement of a static function, which Go code cannot call.
var staticTextRe = regexp.MustCompile(`^TEXT\s+·\w+\s*<\s*>`)

// scanAMD64Kernels returns the kernels in an AMD64 assembly source, with macros expanded.
func scanAMD64Kernels(src string) ([]dispatchKernel, error) {
	texts, err := parseX86Texts(src)
	if err != nil {
		return nil, err
	}
	kernels := make([]dispatchKernel, 0, len(texts))
	for _, t := range texts {
		if staticTextRe.MatchString(t.stmt) {
			return nil, fmt.Errorf("line %d: %s: static functions are not modeled", t.kernel.Line, t.stmt)
		}
		k := dispatchKernel{name: t.kernel.Name, line: t.kernel.Line}
		for _, n := range t.nodes {
			for _, feature := range x86Features(n.text) {
				if !slices.ContainsFunc(k.needs, func(u featureUse) bool { return u.feature == feature }) {
					k.needs = append(k.needs, featureUse{feature, n.line, n.text})
				}
			}
		}
		// A gate for AVX2 is a gate for AVX too, so a kernel that needs both needs AVX2.
		all := slices.Clone(k.needs)
		k.needs = slices.DeleteFunc(k.needs, func(u featureUse) bool {
			return slices.ContainsFunc(all, func(other featureUse) bool {
				return other.feature != u.feature && slices.Contains(establishedBy[u.feature], other.feature)
			})
		})
		kernels = append(kernels, k)
	}
	return kernels, nil
}

// bmi2Re matches the BMI2 instructions, which are VEX-encoded but need no AVX.
var bmi2Re = regexp.MustCompile(`^(?:BZHI|MULX|PDEP|PEXT|RORX|SARX|SHLX|SHRX)[LQ]\b`)

// x86Features returns the features that one AMD64 instruction needs.
func x86Features(instr string) []string {
	var features []string
	level, _ := x86InstrLevel(instr)
	avx, _ := x86InstrNeedsAVX(instr)
	switch {
	case level == X86LevelAVX512:
		features = append(features, featureAVX512)
	case level == X86LevelAVX2:
		features = append(features, featureAVX2)
	case avx:
		features = append(features, featureAVX)
	}
	if feature, _ := x86InstrFeature(instr); feature != "" {
		features = append(features, string(feature))
	}
	if bmi2Re.MatchString(instr) {
		features = append(features, featureBMI2)
	}
	return features
}

// arm64TextRe matches the TEXT line of a function that Go code can call, and captures its name.
var arm64TextRe = regexp.MustCompile(`^TEXT\s+·(\w+)\(SB\)`)

// scanARM64Kernels returns the kernels in an ARM64 assembly source. Every one counts as a NEON
// kernel. It leaves out a static function (TEXT name<>), which only a kernel of the same file runs.
func scanARM64Kernels(src string) ([]dispatchKernel, error) {
	var kernels []dispatchKernel
	for i, line := range strings.Split(src, "\n") {
		line = stripAsmComment(line)
		if m := arm64TextRe.FindStringSubmatch(line); m != nil {
			kernels = append(kernels, dispatchKernel{m[1], i + 1, []featureUse{{featureNEON, i + 1, line}}})
		}
	}
	return kernels, nil
}

// dispatchPackage is the Go code of a package for one target. Identifiers are resolved to objects,
// so a parameter with the name of a flag is not that flag.
type dispatchPackage struct {
	flags    string // the variable of package cpu that has the flags of the target
	fset     *token.FileSet
	info     *types.Info
	scope    *types.Scope
	refs     map[types.Object][]codePath    // where the code names a function of the package
	values   map[types.Object]ast.Expr      // what a variable is defined with
	written  map[types.Object]bool          // variables that are assigned, or whose address is taken
	lost     map[string]bool                // the same, by name, in code that the type checker leaves out
	funcs    map[types.Object]*ast.FuncDecl // the functions of the package
	bodyless []*ast.Ident                   // the names of the functions without a Go body
}

// codePath is a place in the code: the nodes from the top-level declaration down to an identifier.
type codePath []ast.Node

// parseDispatch parses the named files in dir and resolves their identifiers.
//
// The type checker gets no importer. It then reports an error for every import, which does not
// matter here, and continues with a package that has only the import path. So the check needs no
// dependencies, and it works for any target.
func parseDispatch(dir string, names []string, flags string) (*dispatchPackage, error) {
	p := &dispatchPackage{
		flags:   flags,
		fset:    token.NewFileSet(),
		info:    &types.Info{Defs: map[*ast.Ident]types.Object{}, Uses: map[*ast.Ident]types.Object{}},
		refs:    map[types.Object][]codePath{},
		values:  map[types.Object]ast.Expr{},
		written: map[types.Object]bool{},
		lost:    map[string]bool{},
		funcs:   map[types.Object]*ast.FuncDecl{},
	}
	files := make([]*ast.File, 0, len(names))
	for _, name := range names {
		f, err := parser.ParseFile(p.fset, filepath.Join(dir, name), nil, parser.SkipObjectResolution)
		if err != nil {
			return nil, fmt.Errorf("asmcheck: %w", err)
		}
		files = append(files, f)
	}
	conf := types.Config{Error: func(error) {}}
	pkg, _ := conf.Check(dir, p.fset, files, p.info) // the error is the first one of the many
	p.scope = pkg.Scope()
	// The name of an import is then a guess from its path. Go does not allow one that the package
	// declares too, so the guess is wrong there, and the name stands for that declaration.
	for id, obj := range p.info.Uses {
		if _, ok := obj.(*types.PkgName); ok && p.scope.Lookup(id.Name) != nil {
			p.info.Uses[id] = p.scope.Lookup(id.Name)
		}
	}
	for _, f := range files {
		for _, d := range f.Decls {
			if fn, ok := d.(*ast.FuncDecl); ok {
				p.funcs[p.info.Defs[fn.Name]] = fn
				if fn.Body == nil {
					p.bodyless = append(p.bodyless, fn.Name)
				}
			}
			ast.PreorderStack(d, nil, func(n ast.Node, stack []ast.Node) bool {
				p.visit(n, stack)
				return true
			})
		}
	}
	return p, nil
}

// visit records what the node n, below the nodes in stack, says about functions and variables.
func (p *dispatchPackage) visit(n ast.Node, stack []ast.Node) {
	switch x := n.(type) {
	case *ast.Ident:
		obj := p.info.Uses[x]
		if p.leftOut(x) && !isMember(x, stack[len(stack)-1]) {
			obj = p.scope.Lookup(x.Name)
		}
		if fn, ok := obj.(*types.Func); ok {
			p.refs[fn] = append(p.refs[fn], append(slices.Clone(stack), n))
		}
	case *ast.ValueSpec:
		for i, id := range x.Names {
			if len(x.Names) == len(x.Values) {
				p.values[p.info.Defs[id]] = x.Values[i]
			}
		}
	case *ast.AssignStmt:
		for i, lhs := range x.Lhs {
			if id, ok := lhs.(*ast.Ident); ok && p.info.Defs[id] != nil && len(x.Lhs) == len(x.Rhs) {
				p.values[p.info.Defs[id]] = x.Rhs[i]
			} else {
				p.write(lhs)
			}
		}
	case *ast.RangeStmt:
		p.write(x.Key)
		p.write(x.Value)
	case *ast.UnaryExpr:
		if x.Op == token.AND {
			p.write(x.X)
		}
	}
}

// isMember reports whether id is the name behind the dot of a selector or the key in a composite
// literal. Neither can name a function of the package.
func isMember(id *ast.Ident, parent ast.Node) bool {
	switch x := parent.(type) {
	case *ast.SelectorExpr:
		return x.Sel == id
	case *ast.KeyValueExpr:
		return x.Key == id
	}
	return false
}

// write records that the code changes the variable e, if e is one.
func (p *dispatchPackage) write(e ast.Expr) {
	id, ok := ast.Unparen(e).(*ast.Ident)
	switch {
	case !ok:
	case p.leftOut(id):
		p.lost[id.Name] = true
	default:
		p.written[p.info.Uses[id]] = true
	}
}

// leftOut reports whether the type checker did not look at id. It skips some code that depends on
// an import, such as the value behind an imported key in a map literal. There a name stands for the
// function of the package, and for every variable that is spelled like it, so that no use of a
// kernel and no write to a flag is lost. A condition in such code proves nothing.
func (p *dispatchPackage) leftOut(id *ast.Ident) bool {
	_, declares := p.info.Defs[id]
	return !declares && p.info.Uses[id] == nil
}

// check reports what is wrong with the dispatch of one kernel in the assembly file.
func (p *dispatchPackage) check(file string, k dispatchKernel) []DispatchIssue {
	var issues []DispatchIssue
	report := func(pos token.Position, feature, format string, args ...any) {
		issues = append(issues, DispatchIssue{pos, k.name, feature, "kernel " + k.name + " " + fmt.Sprintf(format, args...)})
	}
	text := token.Position{Filename: file, Line: k.line}
	fn, ok := p.scope.Lookup(k.name).(*types.Func)
	if !ok {
		report(text, "", "has no Go declaration in the files of the build")
		return issues
	}
	if !p.reached(fn, map[types.Object]bool{}) {
		report(text, "", "is never run: no exported function, method, init or main function or package variable leads to it")
	}
	for _, need := range k.needs {
		needs := fmt.Sprintf("needs %s (%s:%d: %s)", need.feature, filepath.Base(file), need.line, need.text)
		if fn.Exported() {
			report(p.fset.Position(fn.Pos()), need.feature, "%s, but it is exported, so another package can call it without a test", needs)
		}
		done := map[types.Object]bool{}
		for _, ref := range p.refs[fn] {
			if p.gated(ref, establishedBy[need.feature], done) {
				continue
			}
			callers := ""
			if holder := p.holder(ref); holder != nil {
				callers = ", and neither is every use of " + holder.Name()
			}
			report(p.fset.Position(ref[len(ref)-1].Pos()), need.feature, "%s, but this use is not behind a test of it%s", needs, callers)
		}
	}
	return issues
}

// holder returns the function that a place in the code belongs to, or nil for a place that code
// outside the package can run without calling another function first: an exported function, a method,
// which an interface can hide, an init or main function, and the initializer of a variable.
func (p *dispatchPackage) holder(ref codePath) types.Object {
	fn, ok := ref[0].(*ast.FuncDecl)
	if !ok || fn.Recv != nil || fn.Name.IsExported() || fn.Name.Name == "init" || fn.Name.Name == "main" {
		return nil
	}
	return p.info.Defs[fn.Name]
}

// reached reports whether code outside the package can get to fn.
func (p *dispatchPackage) reached(fn types.Object, seen map[types.Object]bool) bool {
	if seen[fn] {
		return false
	}
	seen[fn] = true
	return fn.Exported() || slices.ContainsFunc(p.refs[fn], func(ref codePath) bool {
		holder := p.holder(ref)
		return holder == nil || p.reached(holder, seen)
	})
}

// gated reports whether the place ref runs only if one of the flags is set: either a condition
// around it makes sure of that, or one around every use of the function that holds it. A function
// without a use is not gated: a use that this check does not see could be the reason. done has the
// result for the functions seen so far, and a function that is still being looked at counts as not
// gated, so one that calls itself is refused.
func (p *dispatchPackage) gated(ref codePath, flags []string, done map[types.Object]bool) bool {
	if p.dominated(ref, flags) {
		return true
	}
	fn := p.holder(ref)
	if fn == nil {
		return false
	}
	if result, ok := done[fn]; ok {
		return result
	}
	done[fn] = false
	uses := p.refs[fn]
	done[fn] = len(uses) > 0 && !slices.ContainsFunc(uses, func(use codePath) bool { return !p.gated(use, flags, done) })
	return done[fn]
}

// dominated reports whether a condition around the end of path, or an earlier return in a block
// around it, makes sure that one of the flags is set there.
func (p *dispatchPackage) dominated(path codePath, flags []string) bool {
	for i, n := range path[:len(path)-1] {
		next := path[i+1]
		switch node := n.(type) {
		case *ast.IfStmt:
			if next == node.Body && p.implies(node.Cond, true, flags, 0) {
				return true
			}
		case *ast.CaseClause:
			// Any one expression of the list selects the case, so each has to require the flag. A
			// switch with a tag compares them with the tag, and a fallthrough skips them.
			sw, ok := path[i-2].(*ast.SwitchStmt)
			inBody := next.Pos() > node.Colon
			if ok && sw.Tag == nil && len(node.List) > 0 && inBody && !fallsIntoClause(sw.Body, node) &&
				!slices.ContainsFunc(node.List, func(e ast.Expr) bool { return !p.implies(e, true, flags, 0) }) {
				return true
			}
			if p.earlyOutGuardBefore(node.Body, next, flags) {
				return true
			}
		case *ast.CommClause:
			if p.earlyOutGuardBefore(node.Body, next, flags) {
				return true
			}
		case *ast.BlockStmt:
			if p.earlyOutGuardBefore(node.List, next, flags) {
				return true
			}
		case *ast.BinaryExpr:
			// The right operand of && runs only if the left one is true, that of || only if it is false.
			if next == node.Y &&
				(node.Op == token.LAND && p.implies(node.X, true, flags, 0) ||
					node.Op == token.LOR && p.implies(node.X, false, flags, 0)) {
				return true
			}
		}
	}
	return false
}

// earlyOutGuardBefore reports whether list contains, before stmt, an
// `if !<gate> { ... return ... }` guard. A goto could jump over the guard, so a
// list that contains one has none. A stmt that is not in the list is in the head
// of the clause, which runs before the list.
func (p *dispatchPackage) earlyOutGuardBefore(list []ast.Stmt, stmt ast.Node, flags []string) bool {
	before := slices.IndexFunc(list, func(s ast.Stmt) bool { return s == stmt })
	guarded := slices.ContainsFunc(list[:max(before, 0)], func(s ast.Stmt) bool {
		ifStmt, ok := s.(*ast.IfStmt)
		return ok && p.implies(ifStmt.Cond, false, flags, 0) && p.blockExits(ifStmt.Body)
	})
	return guarded && !slices.ContainsFunc(list, func(s ast.Stmt) bool { return hasBranch(s, token.GOTO) })
}

// hasBranch reports whether n contains a goto or a fallthrough statement, whichever tok is.
func hasBranch(n ast.Node, tok token.Token) bool {
	found := false
	ast.Inspect(n, func(n ast.Node) bool {
		br, ok := n.(*ast.BranchStmt)
		found = found || ok && br.Tok == tok
		return !found
	})
	return found
}

// blockExits reports whether every path through the block leaves the function.
// It knows two shapes: a trailing return, and a trailing panic.
func (p *dispatchPackage) blockExits(b *ast.BlockStmt) bool {
	if len(b.List) == 0 {
		return false
	}
	switch last := b.List[len(b.List)-1].(type) {
	case *ast.ReturnStmt:
		return true
	case *ast.ExprStmt:
		if call, ok := last.X.(*ast.CallExpr); ok {
			id, _ := call.Fun.(*ast.Ident)
			return p.info.Uses[id] == types.Universe.Lookup("panic")
		}
	}
	return false
}

// fallsIntoClause reports whether the clause before cc in the switch body has a
// fallthrough.
func fallsIntoClause(body *ast.BlockStmt, cc *ast.CaseClause) bool {
	i := slices.Index(body.List, ast.Stmt(cc))
	return i > 0 && hasBranch(body.List[i-1], token.FALLTHROUGH)
}

// gateDepth bounds the recursion of implies through variables and predicate functions, so that
// predicates that call each other end.
const gateDepth = 4

// implies reports whether one of the flags is set whenever cond has the value holds. So a kernel is
// gated in the body of `if cond` when cond implies a flag with holds true, and after
// `if cond { return }` when it does with holds false.
func (p *dispatchPackage) implies(cond ast.Expr, holds bool, flags []string, depth int) bool {
	if depth > gateDepth {
		return false
	}
	switch x := cond.(type) {
	case *ast.ParenExpr:
		return p.implies(x.X, holds, flags, depth)
	case *ast.UnaryExpr:
		return x.Op == token.NOT && p.implies(x.X, !holds, flags, depth)
	case *ast.BinaryExpr:
		// Both sides of a true && are true, so either one can prove the flag. Only one side of a
		// true || has to be, so both have to prove it. For false the two swap.
		switch {
		case x.Op == token.LAND && holds, x.Op == token.LOR && !holds:
			return p.implies(x.X, holds, flags, depth) || p.implies(x.Y, holds, flags, depth)
		case x.Op == token.LOR && holds, x.Op == token.LAND && !holds:
			return p.implies(x.X, holds, flags, depth) && p.implies(x.Y, holds, flags, depth)
		}
	case *ast.SelectorExpr:
		return holds && p.isFlag(x, flags)
	case *ast.Ident:
		// A variable stands for the expression that defines it, never for its name: hasAVX2
		// defined as cpu.X86.AVX must fail the check.
		obj := p.info.Uses[x]
		value := p.values[obj]
		return value != nil && !p.written[obj] && !p.lost[x.Name] && p.implies(value, holds, flags, depth+1)
	case *ast.CallExpr:
		id, ok := x.Fun.(*ast.Ident)
		return ok && holds && p.predicateGates(p.info.Uses[id], flags, depth+1)
	}
	return false
}

// isFlag reports whether x is one of the flags of the target, such as cpu.X86.AVX2 on amd64, where
// cpu is the package of this module and not something else with that name.
func (p *dispatchPackage) isFlag(x *ast.SelectorExpr, flags []string) bool {
	features, ok := x.X.(*ast.SelectorExpr)
	if !ok || features.Sel.Name != p.flags || !slices.Contains(flags, x.Sel.Name) {
		return false
	}
	id, _ := features.X.(*ast.Ident)
	pkg, ok := p.info.Uses[id].(*types.PkgName)
	return ok && pkg.Imported().Path() == cpuPackage
}

// hasNamedResults reports whether fn names its results. A bare return, or a
// deferred closure, can then set the result without a return expression the
// walk could check, so such a function is never accepted as a predicate gate.
func hasNamedResults(fn *ast.FuncDecl) bool {
	return fn.Type.Results != nil && slices.ContainsFunc(fn.Type.Results.List, func(f *ast.Field) bool { return len(f.Names) > 0 })
}

// predicateGates reports whether a function of the package only returns true when
// one of the flags is set.
// Every return must be a gate, except a literal false, which never makes the
// caller's condition hold; a single ungated `return true` would let the kernel
// run without the feature. Returns inside nested function literals belong to
// those literals and are skipped.
func (p *dispatchPackage) predicateGates(obj types.Object, flags []string, depth int) bool {
	fn := p.funcs[obj]
	if fn == nil || fn.Body == nil || hasNamedResults(fn) {
		return false
	}
	gated, ungated := false, false
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.FuncLit:
			return false
		case *ast.ReturnStmt:
			for _, r := range x.Results {
				if id, ok := r.(*ast.Ident); ok && p.info.Uses[id] == types.Universe.Lookup("false") {
					continue
				}
				if p.implies(r, true, flags, depth) {
					gated = true
				} else {
					ungated = true
				}
			}
		}
		return true
	})
	return gated && !ungated
}
