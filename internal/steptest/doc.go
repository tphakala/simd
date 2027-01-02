// Package steptest checks which kernel a call runs. Kernels and the Go code beside them give the same
// results, so no other test notices a dispatcher that sends a call to the slower one.
//
// A second process runs the call in single steps with ptrace and lists the instructions. Nothing in the
// packages under test takes part in that. It works in tests without the race detector on linux/amd64 and
// linux/arm64. Elsewhere Check skips the test.
package steptest
