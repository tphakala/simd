package cpu

import (
	"testing"

	"golang.org/x/sys/cpu"
)

// TestDetectX86_GatesVEXFeatures pins the conditions detectX86 adds to three
// x/sys flags. x/sys reports F16C and FMA from their CPUID bits alone and AVX-VNNI
// without checking AVX2, while the code behind them runs VEX instructions on YMM
// registers, which faults when the CPU or the OS does not support it.
//
// It must not call t.Parallel(): it sets x/sys's package-level flags.
func TestDetectX86_GatesVEXFeatures(t *testing.T) {
	saved := cpu.X86
	t.Cleanup(func() { cpu.X86 = saved })

	tests := []struct {
		name                        string
		avx, avx2                   bool
		f16cBit, fmaBit, vnniBit    bool
		wantF16C, wantFMA, wantVNNI bool
	}{
		{name: "no usable AVX", f16cBit: true, fmaBit: true, vnniBit: true},
		{name: "AVX without AVX2", avx: true, f16cBit: true, fmaBit: true, vnniBit: true, wantF16C: true, wantFMA: true},
		{name: "AVX2", avx: true, avx2: true, f16cBit: true, fmaBit: true, vnniBit: true, wantF16C: true, wantFMA: true, wantVNNI: true},
		{name: "AVX with only the F16C bit", avx: true, f16cBit: true, wantF16C: true},
		{name: "AVX with only the FMA bit", avx: true, fmaBit: true, wantFMA: true},
		{name: "AVX2 with only the F16C bit", avx: true, avx2: true, f16cBit: true, wantF16C: true},
		{name: "AVX2 with only the FMA bit", avx: true, avx2: true, fmaBit: true, wantFMA: true},
		{name: "AVX2 with only the VNNI bit", avx: true, avx2: true, vnniBit: true, wantVNNI: true},
		{name: "AVX2 without any of the bits", avx: true, avx2: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cpu.X86.HasAVX, cpu.X86.HasAVX2 = tt.avx, tt.avx2
			cpu.X86.HasF16C, cpu.X86.HasFMA, cpu.X86.HasAVXVNNI = tt.f16cBit, tt.fmaBit, tt.vnniBit

			f := detectX86()
			if f.F16C != tt.wantF16C {
				t.Errorf("F16C = %v, want %v", f.F16C, tt.wantF16C)
			}
			if f.FMA != tt.wantFMA {
				t.Errorf("FMA = %v, want %v", f.FMA, tt.wantFMA)
			}
			if f.AVXVNNI != tt.wantVNNI {
				t.Errorf("AVXVNNI = %v, want %v", f.AVXVNNI, tt.wantVNNI)
			}
		})
	}
}

// TestDetectX86_LZCNT pins the flag to its own x/sys bit. Without LZCNT the encoding runs as BSR
// instead of faulting, so a flag wired to another bit gives wrong results and nothing else.
//
// It must not call t.Parallel(): it sets x/sys's package-level flags.
func TestDetectX86_LZCNT(t *testing.T) {
	saved := cpu.X86
	t.Cleanup(func() { cpu.X86 = saved })
	for _, want := range []bool{false, true} {
		cpu.X86.HasLZCNT = want
		cpu.X86.HasBMI1, cpu.X86.HasBMI2, cpu.X86.HasPOPCNT = !want, !want, !want
		if got := detectX86().LZCNT; got != want {
			t.Errorf("LZCNT = %v, want %v", got, want)
		}
	}
}

// TestX86Features_NetBSDMasksAVX pins the NetBSD override: with every AVX-family
// flag reported by x/sys, netbsd gets the features clearAVX leaves, linux keeps
// them all, and SIMD_DISABLE still applies on netbsd.
//
// It must not call t.Parallel(): it sets x/sys's package-level flags.
func TestX86Features_NetBSDMasksAVX(t *testing.T) {
	saved := cpu.X86
	t.Cleanup(func() { cpu.X86 = saved })
	cpu.X86.HasAVX, cpu.X86.HasAVX2, cpu.X86.HasFMA = true, true, true
	cpu.X86.HasF16C, cpu.X86.HasAVXVNNI = true, true
	cpu.X86.HasAVX512F, cpu.X86.HasAVX512VL = true, true

	detected := detectX86()
	if got := x86Features("linux", ""); got != detected {
		t.Errorf("linux: features = %+v, want %+v", got, detected)
	}
	want := detected
	clearAVX(&want)
	if got := x86Features("netbsd", ""); got != want {
		t.Errorf("netbsd: features = %+v, want %+v", got, want)
	}
	if got := x86Features("netbsd", "all"); got != (Features{}) {
		t.Errorf("netbsd, SIMD_DISABLE=all: features = %+v, want none", got)
	}
}
