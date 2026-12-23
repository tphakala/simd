//go:build amd64

package cpu

import (
	"os"
	"runtime"

	"golang.org/x/sys/cpu"
)

func init() {
	X86 = x86Features(runtime.GOOS, os.Getenv("SIMD_DISABLE"))
}

// x86Features returns the detected features, minus those unsafe on goos and
// those masked by disable (the value of SIMD_DISABLE).
func x86Features(goos, disable string) Features {
	f := detectX86()

	// NetBSD kernels without the July 2026 fix for PR 60426 lose the upper halves
	// of the YMM registers when a signal arrives (golang/go#80285), and the Go
	// runtime signals itself for preemption, so a VEX kernel could return wrong
	// numbers. Go's internal/cpu turns AVX off there for the same reason. x/sys
	// has an override in cpu_netbsd_amd64.go too, but as of v0.51.0 nothing calls
	// it on amd64. It clears AVX, AVX2, AVXVNNI and the AVX-512 flags and leaves
	// FMA and F16C, which detectX86 derives from AVX, so once x/sys applies it
	// this block can go.
	if goos == "netbsd" {
		clearAVX(&f)
	}

	// Honor SIMD_DISABLE last, so the env var can mask any detected feature
	// (including F16C and AVXVNNI via the "all" token).
	applyDisable(&f, disable)
	return f
}

// detectX86 maps the x/sys feature flags to Features, before x86Features clears
// any of them.
func detectX86() Features {
	var f Features
	f.SSE = true // SSE is baseline for amd64
	f.SSE2 = cpu.X86.HasSSE2
	f.SSE3 = cpu.X86.HasSSE3
	f.SSSE3 = cpu.X86.HasSSSE3
	f.SSE41 = cpu.X86.HasSSE41
	f.SSE42 = cpu.X86.HasSSE42
	f.AVX = cpu.X86.HasAVX
	f.AVX2 = cpu.X86.HasAVX2
	f.AVX512F = cpu.X86.HasAVX512F
	f.AVX512VL = cpu.X86.HasAVX512VL
	f.BMI1 = cpu.X86.HasBMI1
	f.BMI2 = cpu.X86.HasBMI2
	f.LZCNT = cpu.X86.HasLZCNT
	f.POPCNT = cpu.X86.HasPOPCNT
	f.PCLMULQDQ = cpu.X86.HasPCLMULQDQ

	// x/sys sets HasF16C and HasFMA from their CPUID bits alone. Gate both on
	// AVX, whose flag includes the OSXSAVE/XGETBV OS-support check they need
	// because they operate on VEX/YMM state.
	f.F16C = f.AVX && cpu.X86.HasF16C
	f.FMA = f.AVX && cpu.X86.HasFMA

	// x/sys gates HasAVXVNNI on AVX only. The kernels that consume the flag are
	// AVX2 kernels, so require AVX2 as well.
	f.AVXVNNI = f.AVX2 && cpu.X86.HasAVXVNNI
	return f
}

func cpuInfo() string {
	switch {
	case X86.AVX512F && X86.AVX512VL:
		return "AMD64 AVX-512"
	case X86.AVX && X86.FMA:
		return "AMD64 AVX+FMA"
	case X86.AVX:
		return "AMD64 AVX"
	case X86.SSE2:
		return "AMD64 SSE2"
	default:
		return "AMD64 (scalar)"
	}
}
