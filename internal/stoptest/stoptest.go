// Package stoptest checks that the runtime can stop a goroutine in the middle of a long call.
package stoptest

import (
	"os"
	"os/exec"
	"runtime"
	"testing"
	"time"
)

// Run runs check, which calls [Halfway], in a process of its own. Stopping the world, as the garbage
// collector does, has to wait until a goroutine reaches a stack check, or until a signal finds it in
// Go code. A signal can do so between two kernels by chance, so that process has these signals turned
// off.
func Run(t *testing.T, check func()) {
	t.Helper()
	const (
		godebug = "asyncpreemptoff=1" // the runtime reads it only when a process starts
		procs   = 2                   // one for the call and one for the goroutine of the test
	)
	if os.Getenv("GODEBUG") == godebug {
		runtime.GOMAXPROCS(procs)
		check()
		return
	}
	if os.Getenv("SIMD_TEST_EMULATED") == "1" && runtime.GOARCH == "amd64" {
		t.Skip("a process can hang when it exits under Intel SDE, and the split comes before the choice of a tier")
	}
	cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^"+t.Name()+"$", "-test.timeout=2m")
	// SIMD_DISABLE must not turn off the kernels, which the test is about. A process built with
	// -race sleeps for a second when it ends unless GORACE says otherwise.
	cmd.Env = append(os.Environ(), "GODEBUG="+godebug, "SIMD_DISABLE=", "GORACE=atexit_sleep_ms=0")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
}

// Halfway fails unless the world stops in the middle of call. The call has to set the n elements of
// dst to 0, in parts that run from the first element to the last. If there is no stack check between
// the parts, all elements are 0 when the world stops. It looks only at the first and the last one,
// because a search of dst can take longer than the call. On a busy machine a call can end before this
// goroutine runs again, so it tries for ten seconds.
func Halfway[T int32 | float32 | float64](t *testing.T, n int, call func(dst []T)) {
	t.Helper()
	const untouched = 1
	dst := make([]T, n)
	for start := time.Now(); time.Since(start) < 10*time.Second; {
		for i := range dst {
			dst[i] = untouched
		}
		done := make(chan struct{})
		go func() {
			defer close(done)
			call(dst)
		}()
		for peek(dst, 0) == untouched { // until the call has started
			runtime.Gosched()
		}
		var stats runtime.MemStats
		runtime.ReadMemStats(&stats) // stops the world
		stopped := peek(dst, n-1) == untouched
		<-done
		if stopped {
			return
		}
	}
	t.Errorf("the world never stopped during a call for %d results", n)
}

// peek returns s[i] while the call may write it. The race detector does not see that when a kernel
// writes, but a CPU without a kernel for the operation runs Go code.
//
//go:norace
func peek[T any](s []T, i int) T { return s[i] }
