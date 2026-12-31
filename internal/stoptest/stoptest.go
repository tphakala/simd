// Package stoptest checks that the runtime can stop a goroutine in the middle of a long call.
package stoptest

import (
	"os"
	"os/exec"
	"runtime"
	"slices"
	"testing"
	"time"
)

// Run runs check, which calls [Halfway] or [HalfwayMaxAbs], in a process of its own. Stopping the
// world, as the garbage collector does, has to wait until a goroutine reaches a stack check, or until
// a signal finds it in Go code. A signal can do so between two kernels by chance, so that process has
// these signals turned off.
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
	// SIMD_DISABLE must not turn off the kernels, which the test is about. Only AVX-512 is off:
	// ConvolveValidMaxAbs calls a Go function for each output there, so it can be stopped without the
	// parts that the other kernels need. A process built with -race sleeps for a second when it ends
	// unless GORACE says otherwise.
	cmd.Env = append(os.Environ(), "GODEBUG="+godebug, "SIMD_DISABLE=avx512", "GORACE=atexit_sleep_ms=0")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
}

// Halfway fails unless the world stops in the middle of call. dst has n elements, all 1. The call has to
// set the first one to 0 in its first part, and the last one has to stay 1 until the last part sets it
// to 0. If there is no stack check between the parts, both are 0 when the world stops. It looks only at
// these two, because a search of dst can take longer than the call.
func Halfway[T int32 | float32 | float64](t *testing.T, n int, call func(dst []T)) {
	t.Helper()
	const untouched = 1
	dst := make([]T, n)
	retry(t, n, func() bool {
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
		return stopped
	})
}

// HalfwayMaxAbs is [Halfway] for the largest absolute output of a valid convolution, which has no
// dst. It needs at least two outputs. The kernel is all ones, and signal is 0 until this goroutine changes
// it during the call. The first output is 2 if the call has not started by then. The last one is 1 if the
// call has not ended when the world runs again. So the result is 1 only if the world stopped in the middle.
func HalfwayMaxAbs[T float32 | float64](t *testing.T, outputs, taps int, maxAbs func(signal, kernel []T) T) {
	t.Helper()
	const notStarted, stopped = 2, 1
	signal, kernel := make([]T, outputs+taps-1), slices.Repeat([]T{1}, taps)
	retry(t, outputs, func() bool {
		signal[0], signal[len(signal)-1] = 0, 0
		result := make(chan T)
		go func() { result <- maxAbs(signal, kernel) }()
		runtime.Gosched() // to the call
		poke(signal, 0, notStarted)
		var stats runtime.MemStats
		runtime.ReadMemStats(&stats) // stops the world
		poke(signal, len(signal)-1, stopped)
		return <-result == stopped
	})
}

// retry fails unless the world stops in the middle of a call for n results, which stopped reports for
// one call. On a busy machine a call can end before the goroutine of the test runs again, so it tries
// for ten seconds.
func retry(t *testing.T, n int, stopped func() bool) {
	t.Helper()
	for start := time.Now(); time.Since(start) < 10*time.Second; {
		if stopped() {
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

// poke sets s[i] while the call may read it, see peek.
//
//go:norace
func poke[T any](s []T, i int, v T) { s[i] = v }
