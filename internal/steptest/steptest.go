//go:build linux && (amd64 || arm64) && !race

// Package steptest checks which kernel a call runs. Kernels and the Go code beside them give the same
// results, so no other test notices a dispatcher that sends a call to the slower one.
//
// A second process runs the call in single steps with ptrace and lists the instructions. Nothing in the
// packages under test takes part in that. It works in tests without the race detector on linux/amd64 and
// linux/arm64. Elsewhere Check skips the test.
package steptest

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"reflect"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"unsafe"

	"github.com/tphakala/simd/internal/aliastest"
	"golang.org/x/sys/unix"
)

const (
	// tracerEnv makes the test binary run as the tracer of another one.
	tracerEnv = "SIMD_STEPTEST_TRACER"

	// maxSteps ends a trace. The start of a long call shows its route.
	maxSteps = 10000

	// attachedFD is the first of the extra files of a process.
	attachedFD = 3
)

// begin and end mark the traced call.
//
//go:noinline
func begin() {}

//go:noinline
func end() {}

func pcOf(f func()) uint64 { return uint64(reflect.ValueOf(f).Pointer()) }

// request asks the tracer for the instructions that thread TID runs between two addresses.
type request struct{ TID, Begin, End uint64 }

func init() {
	if os.Getenv(tracerEnv) == "" {
		return
	}
	runtime.LockOSThread()
	if err := serve(os.Stdin, os.Stdout, os.NewFile(attachedFD, "attached")); !errors.Is(err, io.EOF) {
		fmt.Fprintln(os.Stderr, "steptest tracer:", err)
		os.Exit(1)
	}
	os.Exit(0)
}

// serve answers the requests from in. For each it writes a byte to attached when the thread is stopped, and
// then the number of addresses and the addresses to stdout.
func serve(in io.Reader, stdout, attached io.Writer) error {
	for {
		var req request
		if err := binary.Read(in, binary.LittleEndian, &req); err != nil {
			return err
		}
		pcs, err := trace(req, attached)
		if err != nil {
			return err
		}
		reply := append([]uint64{uint64(len(pcs))}, pcs...)
		if err := binary.Write(stdout, binary.LittleEndian, reply); err != nil {
			return err
		}
	}
}

// trace returns the addresses of the instructions in the order of their first use.
func trace(req request, attached io.Writer) ([]uint64, error) {
	tid := int(req.TID)
	if err := unix.PtraceSeize(tid); err != nil {
		return nil, fmt.Errorf("attach: %w", err)
	}
	if err := unix.PtraceInterrupt(tid); err != nil {
		return nil, fmt.Errorf("interrupt: %w", err)
	}
	var status syscall.WaitStatus
	if _, err := syscall.Wait4(tid, &status, syscall.WALL, nil); err != nil {
		return nil, fmt.Errorf("wait: %w", err)
	}
	if _, err := attached.Write([]byte{1}); err != nil {
		return nil, err
	}
	var pcs []uint64
	seen := map[uint64]bool{}
	running := false
	for range maxSteps {
		if err := syscall.PtraceSingleStep(tid); err != nil {
			return nil, fmt.Errorf("step: %w", err)
		}
		if _, err := syscall.Wait4(tid, &status, syscall.WALL, nil); err != nil {
			return nil, fmt.Errorf("wait: %w", err)
		}
		if !status.Stopped() || status.StopSignal() != syscall.SIGTRAP {
			return nil, fmt.Errorf("the traced thread has status %#x", status)
		}
		var regs syscall.PtraceRegs
		if err := syscall.PtraceGetRegs(tid, &regs); err != nil {
			return nil, fmt.Errorf("registers: %w", err)
		}
		pc := regs.PC()
		if pc == req.End {
			break
		}
		running = running || pc == req.Begin
		if running && !seen[pc] {
			seen[pc] = true
			pcs = append(pcs, pc)
		}
	}
	if err := syscall.PtraceDetach(tid); err != nil {
		return nil, fmt.Errorf("detach: %w", err)
	}
	if !running { // an empty trace would pass where no kernel may run
		return nil, errors.New("the traced thread did not get to the call")
	}
	return pcs, nil
}

// tracer holds the pipes to the process that serves the requests.
type tracer struct {
	requests, attached int
	replies            io.Reader
}

var start = sync.OnceValues(func() (*tracer, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	var req, att [2]int
	if err := errors.Join(unix.Pipe2(req[:], unix.O_CLOEXEC), unix.Pipe2(att[:], unix.O_CLOEXEC)); err != nil {
		return nil, err
	}
	cmd := exec.Command(exe)
	cmd.Env = append(os.Environ(), tracerEnv+"=1")
	cmd.Stderr = os.Stderr
	stdin, ready := os.NewFile(uintptr(req[0]), "requests"), os.NewFile(uintptr(att[1]), "attached")
	cmd.Stdin, cmd.ExtraFiles = stdin, []*os.File{ready}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	// The Yama module lets a process trace only its children, unless the other one agrees. A kernel without
	// it returns an error.
	_ = unix.Prctl(unix.PR_SET_PTRACER, uintptr(cmd.Process.Pid), 0, 0, 0)
	if err := errors.Join(stdin.Close(), ready.Close()); err != nil { // the ends of the tracer
		return nil, err
	}
	return &tracer{req[1], att[0], out}, nil
})

// procPin keeps the scheduler from taking the goroutine off its thread, which would happen at the first
// stack check after 10 ms.
//
//go:linkname procPin runtime.procPin
func procPin() int

//go:linkname procUnpin runtime.procUnpin
func procUnpin()

// run returns the addresses of the instructions that call runs, in the order of their first use.
func run(t *testing.T, call func()) []uint64 {
	t.Helper()
	tr, err := start()
	if err != nil {
		t.Fatal(err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	req := request{uint64(unix.Gettid()), pcOf(begin), pcOf(end)}
	var b [1]byte
	call() // grows the stack
	procPin()
	// A signal handler would run in single steps too.
	var all, old unix.Sigset_t
	for i := range all.Val {
		all.Val[i] = ^all.Val[i]
	}
	if err := unix.PthreadSigmask(unix.SIG_SETMASK, &all, &old); err != nil {
		procUnpin()
		t.Fatal(err)
	}
	// Raw system calls: the tracer can stop the thread from the first one on, and an atomic operation of
	// the runtime never ends in single steps on an arm64 CPU without LSE.
	_, _, _ = syscall.RawSyscall(syscall.SYS_WRITE, uintptr(tr.requests), uintptr(unsafe.Pointer(&req)), unsafe.Sizeof(req))
	_, _, _ = syscall.RawSyscall(syscall.SYS_READ, uintptr(tr.attached), uintptr(unsafe.Pointer(&b[0])), 1)
	begin()
	call()
	end()
	err = unix.PthreadSigmask(unix.SIG_SETMASK, &old, nil)
	procUnpin()
	if err != nil {
		t.Fatal(err)
	}
	var n uint64
	if err := binary.Read(tr.replies, binary.LittleEndian, &n); err != nil {
		t.Fatalf("the tracer ended: %v. Set SIMD_TEST_EMULATED=1 to skip this test where ptrace is not allowed", err)
	}
	pcs := make([]uint64, n)
	if err := binary.Read(tr.replies, binary.LittleEndian, pcs); err != nil {
		t.Fatal(err)
	}
	return pcs
}

// Check fails unless call(n) runs the kernels that a spec names for size n on the current tier of
// aliastest.ForTiers. amd64 and arm64 are the specs for these targets, each a list of entries "tier size
// kernels...", separated by commas. As in a dispatcher, the first entry counts whose tier is there and whose
// size is at most n. Without one no kernel may run. call runs with the size of each entry whose tier is
// there, one below and one above, or with the size of the first entry if no tier is. An empty spec means that
// the row is for the other target.
//
// An entry with the kernels of the size below it stands for another loop in them, so its size has to run an
// instruction of them that no smaller size ran. A spec can name Go functions too, and the tier Go is always
// there.
//
// call must not allocate, except the first time it gets a size. No other goroutine may allocate meanwhile: it
// could start a collection, which keeps the trace from getting to the kernel.
func Check(t *testing.T, name, amd64, arm64 string, call func(n int)) {
	t.Helper()
	_ = os.Getenv("SIMD_DISABLE") // so that go test does not take the result of a masked run from its cache
	if set, _ := aliastest.Has("AVX512"); set {
		t.Skip("no host of the project has AVX-512, so nobody could check the specs for it")
	}
	if aliastest.Gap() {
		t.Skip("a tier below this one is missing, and the specs take it for granted")
	}
	for _, p := range problems(t, map[string]string{"amd64": amd64, "arm64": arm64}[runtime.GOARCH], call) {
		t.Errorf("%s: %s", name, p)
	}
}

// problems returns what Check reports for the spec of this target.
func problems(t *testing.T, spec string, call func(n int)) []string {
	t.Helper()
	if os.Getenv("SIMD_TEST_EMULATED") == "1" {
		t.Skip("an emulator cannot run a process in single steps")
	}
	// While a collection wants to stop or scan the goroutine, it asks again faster than single steps get past
	// a stack check.
	defer debug.SetGCPercent(debug.SetGCPercent(-1))
	var stats runtime.MemStats
	runtime.ReadMemStats(&stats) // waits for the end of a collection

	entries := parse(t, spec)
	sizes := make([]int, 0, 3*len(entries)) //nolint:mnd // three sizes for each entry
	named := map[string]bool{}
	for _, e := range entries {
		if e.set {
			sizes = append(sizes, max(e.size-1, 1), e.size, e.size+1)
		}
		for _, k := range e.kernels {
			named[k] = true
		}
	}
	if len(sizes) == 0 && len(entries) > 0 {
		sizes = append(sizes, entries[0].size) // no kernel may run
	}
	match := func(n int) entry {
		for _, e := range entries {
			if e.set && n >= e.size {
				return e
			}
		}
		return entry{}
	}
	slices.Sort(sizes)
	var found []string
	seen := map[uint64]bool{}
	for _, n := range slices.Compact(sizes) {
		var ran []string
		newLoop := false
		for _, pc := range run(t, func() { call(n) }) {
			if f, kernel := funcAt(uintptr(pc)); kernel || named[f] {
				ran = append(ran, f)
				newLoop = newLoop || !seen[pc]
				seen[pc] = true
			}
		}
		slices.Sort(ran)
		ran = slices.Compact(ran)
		switch want := match(n); {
		case !slices.Equal(ran, want.kernels):
			found = append(found, fmt.Sprintf("size %d ran %v in its first %d instructions, want %v", n, ran, maxSteps, want.kernels))
		case want.size == n && !newLoop && slices.Equal(want.kernels, match(n-1).kernels):
			found = append(found, fmt.Sprintf("size %d runs no loop of %v that smaller sizes do not run", n, want.kernels))
		}
	}
	return found
}

// entry is a part of a spec.
type entry struct {
	set     bool // whether the tier is there
	size    int
	kernels []string
}

// parse returns the entries of a spec.
func parse(t *testing.T, spec string) []entry {
	t.Helper()
	if spec == "" {
		return nil
	}
	var entries []entry
	for text := range strings.SplitSeq(spec, ",") {
		var tier string
		var e entry
		_, err := fmt.Sscan(text, &tier, &e.size)
		if err == nil {
			e.kernels = strings.Fields(text)[2:]
		}
		if e.size < 1 || len(e.kernels) == 0 {
			t.Fatalf("%q is not \"tier size kernels...\"", text)
		}
		slices.Sort(e.kernels)
		var known bool
		if e.set, known = aliastest.Has(tier); !known && tier != "Go" {
			t.Fatalf("%q names a tier that forTiers does not have", text)
		}
		e.set = e.set || tier == "Go"
		entries = append(entries, e)
	}
	return entries
}

// funcAt returns the name of the function with the instruction at pc, and whether it is a kernel.
func funcAt(pc uintptr) (string, bool) {
	// CallersFrames takes return addresses, and the last byte of a function has none behind it.
	if runtime.FuncForPC(pc+1) == runtime.FuncForPC(pc) {
		pc++
	}
	frame, _ := runtime.CallersFrames([]uintptr{pc}).Next()
	_, name, _ := strings.Cut(frame.Function[strings.LastIndex(frame.Function, "/")+1:], ".")
	return strings.TrimSuffix(name, ".abi0"), strings.HasSuffix(frame.File, ".s") && strings.HasPrefix(frame.Function, "github.com/tphakala/simd/")
}
