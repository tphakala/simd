//go:build amd64

package cpu

import (
	"os"

	"golang.org/x/sys/cpu"
)

func init() {
	X86 = detectX86()

	// Honor SIMD_DISABLE last, so the env var can mask any detected feature
	// (including F16C and AVXVNNI via the "all" token).
	applyDisable(&X86, os.Getenv("SIMD_DISABLE"))
}

// detectX86 maps the x/sys feature flags to Features, before SIMD_DISABLE masks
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
	f.FMA = cpu.X86.HasFMA
	f.BMI1 = cpu.X86.HasBMI1
	f.BMI2 = cpu.X86.HasBMI2
	f.POPCNT = cpu.X86.HasPOPCNT
	f.PCLMULQDQ = cpu.X86.HasPCLMULQDQ

	// x/sys sets HasF16C from the CPUID bit alone. Gate it on AVX, whose flag
	// includes the OSXSAVE/XGETBV OS-support check that F16C needs because it
	// operates on VEX/YMM state.
	f.F16C = f.AVX && cpu.X86.HasF16C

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
