//go:build amd64 || arm64 || (linux && arm.6)

package i16

import (
	"os"
	"os/exec"
	"runtime"
	"slices"
	"testing"
	"time"
)

// TestXCorr_LongCallCanBeStopped stops the world while a long call runs, as the garbage collector
// does. That has to wait until the goroutine reaches a stack check, or until a signal finds it in Go
// code. A signal can do so between two kernels by chance, so the test runs in a process of its own
// that has these signals turned off. If the kernels of a call have no stack check between them,
// every lag is written by the time the world stops.
func TestXCorr_LongCallCanBeStopped(t *testing.T) {
	const godebug = "asyncpreemptoff=1" // the runtime reads it only when a process starts
	if os.Getenv("GODEBUG") != godebug {
		if os.Getenv("SIMD_TEST_EMULATED") == "1" && runtime.GOARCH == "amd64" {
			t.Skip("a process can hang when it exits under Intel SDE, and the split comes before the choice of a tier")
		}
		cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^"+t.Name()+"$", "-test.timeout=2m")
		// SIMD_DISABLE must not turn off the kernels, which this test is about. A process built
		// with -race sleeps for a second when it ends unless GORACE says otherwise.
		cmd.Env = append(os.Environ(), "GODEBUG="+godebug, "SIMD_DISABLE=", "GORACE=atexit_sleep_ms=0")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		return
	}
	runtime.GOMAXPROCS(2) // the call and this goroutine at once
	// Many lags and a long x, each with work for eight parts.
	for _, c := range []struct{ lags, n int }{{1 << 9, 1 << 12}, {1 << 5, 1 << 16}} {
		if !stopsHalfway(c.lags, c.n) {
			t.Errorf("the world never stopped during a call for %d lags of %d elements", c.lags, c.n)
		}
	}
}

// stopsHalfway reports whether the world stops during a call. On a busy machine a call can end
// before this goroutine runs again, so it tries for ten seconds.
func stopsHalfway(lags, n int) bool {
	const untouched = 1
	// y is 0, and so is every result.
	x, y, dst := genI16(n, 147), make([]int16, lags+n-1), make([]int32, lags)
	for start := time.Now(); time.Since(start) < 10*time.Second; {
		for i := range dst {
			dst[i] = untouched
		}
		done := make(chan struct{})
		go func() {
			defer close(done)
			XCorr(dst, x, y)
		}()
		for !slices.Contains(dst, 0) { // until the call has started
			runtime.Gosched()
		}
		var stats runtime.MemStats
		runtime.ReadMemStats(&stats) // stops the world
		stopped := slices.Contains(dst, untouched)
		<-done
		if stopped {
			return true
		}
	}
	return false
}
