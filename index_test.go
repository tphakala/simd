package simd

import (
	"go/ast"
	"os"
	"regexp"
	"strings"
	"testing"
)

// TestOperationIndex asserts that the index in doc.go and the README name every exported function
// of the packages that have a line of their own in the index. Both lists are kept by hand. Only an
// entry of the list or a row of a table counts, because the text around them names functions too.
func TestOperationIndex(t *testing.T) {
	read := func(name string) string {
		t.Helper()
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		return string(src)
	}
	doc, readme := read("doc.go"), read("README.md")
	for pkg, label := range map[string]string{
		"c64": "c64/c128", "c128": "c64/c128", "cint": "cint", "crc": "crc", "i8": "i8", "i16": "i16", "i32": "i32",
	} {
		_, index, _ := strings.Cut(doc, " ("+label+"): ")
		index, _, _ = strings.Cut(index, "\n")
		_, tables, _ := strings.Cut(readme, "\n### `"+pkg+"` - ")
		tables, _, _ = strings.Cut(tables, "\n### ")
		found := 0
		for name := range parseBuildPackage(t, pkg, "linux", "amd64").funcs {
			if !ast.IsExported(name) {
				continue
			}
			found++
			if !regexp.MustCompile(`(^|, )` + name + `\b`).MatchString(index) {
				t.Errorf("the index in doc.go has no %s.%s", pkg, name)
			}
			if !regexp.MustCompile("(?m)^\\|.*`" + name + `\(`).MatchString(tables) {
				t.Errorf("the README tables of %s have no %s", pkg, name)
			}
		}
		if found == 0 {
			t.Errorf("no exported function in %s", pkg)
		}
	}
}
