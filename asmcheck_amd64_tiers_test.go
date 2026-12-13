package simd

import (
	"go/ast"
	"go/token"
	"maps"
	"slices"
	"testing"
)

// TestAmd64InitTiersAssignSameState asserts that every init-time tier of a
// package assigns the same set of package vars.
//
// Tests that force a tier restore dispatch by re-running the host's tier
// (bindHostTier), not by restoring a hand-kept snapshot. That rebind is only
// complete if the host's tier overwrites everything any other tier wrote, so a
// var only some tiers set survives a forced-tier test. In production the same
// gap is worse: a function pointer a tier forgets stays nil on every host that
// lands on that tier.
//
// Tier bodies must be straight-line `=` assignments, so that "assigns" is
// decided by reading them: a conditional or nested assignment, or a local
// declaration that would read as state, is reported instead of guessed at.
func TestAmd64InitTiersAssignSameState(t *testing.T) {
	tiered := 0
	for _, pkgDir := range amd64PackageDirs(t) {
		pf := parseAmd64Package(t, pkgDir)

		var tiers []string
		assigns := map[string][]string{}
		assigned := map[string]bool{}
		for _, name := range sortedFuncNames(pf.funcs) {
			if !isInitTier(name) {
				continue
			}
			tiers = append(tiers, name)
			assigns[name] = tierAssignedVars(t, pkgDir, name, pf.funcs[name])
			for _, v := range assigns[name] {
				assigned[v] = true
			}
		}
		if len(tiers) >= 2 {
			tiered++
		}
		all := slices.Sorted(maps.Keys(assigned))

		for _, name := range tiers {
			vars := assigns[name]
			for _, v := range all {
				if slices.Contains(vars, v) {
					continue
				}
				t.Errorf("%s: %s does not assign %s, which another tier of the package assigns.\n"+
					"Tests restore dispatch by re-running the host's tier, so a var only "+
					"some tiers set survives a forced-tier test; a function pointer a tier "+
					"forgets is nil on every host that lands on that tier. Assign it in "+
					"every tier.", pkgDir, name, v)
			}
		}
	}
	if tiered == 0 {
		t.Fatal("no package has two or more init tiers; the check would pass vacuously. " +
			"Has the tier naming or the package layout changed?")
	}
}

// tierAssignedVars returns the sorted package vars a tier assigns, reporting any
// top-level statement that is not a plain `=` assignment to identifiers.
func tierAssignedVars(t *testing.T, pkgDir, name string, fn *ast.FuncDecl) []string {
	t.Helper()
	var vars []string
	if fn.Body == nil {
		return vars
	}
	for _, stmt := range fn.Body.List {
		as, ok := stmt.(*ast.AssignStmt)
		if !ok || as.Tok != token.ASSIGN {
			t.Errorf("%s: %s has a %T statement, not a plain `=` assignment. Keep "+
				"tier bodies straight-line assignments so the set of vars each tier "+
				"assigns can be checked.", pkgDir, name, stmt)
			continue
		}
		for _, lhs := range as.Lhs {
			id, ok := lhs.(*ast.Ident)
			if !ok {
				t.Errorf("%s: %s assigns to a %T, not an identifier. Tier bodies "+
					"may assign package vars only.", pkgDir, name, lhs)
				continue
			}
			if !slices.Contains(vars, id.Name) {
				vars = append(vars, id.Name)
			}
		}
	}
	slices.Sort(vars)
	return vars
}
