package cpu

import (
	"testing"

	"golang.org/x/sys/cpu"
)

// TestDetectX86_GatesVEXFeatures pins the conditions detectX86 adds to two x/sys
// flags. x/sys reports F16C from the CPUID bit alone and AVX-VNNI without
// checking AVX2, while the kernels behind them run VEX code on YMM registers,
// which faults when the CPU or the OS does not support it.
//
// It must not call t.Parallel(): it sets x/sys's package-level flags.
func TestDetectX86_GatesVEXFeatures(t *testing.T) {
	saved := cpu.X86
	t.Cleanup(func() { cpu.X86 = saved })

	tests := []struct {
		name               string
		avx, avx2          bool
		f16cBit, vnniBit   bool
		wantF16C, wantVNNI bool
	}{
		{name: "no usable AVX", f16cBit: true, vnniBit: true},
		{name: "AVX without AVX2", avx: true, f16cBit: true, vnniBit: true, wantF16C: true},
		{name: "AVX2", avx: true, avx2: true, f16cBit: true, vnniBit: true, wantF16C: true, wantVNNI: true},
		{name: "AVX2 without either bit", avx: true, avx2: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cpu.X86.HasAVX, cpu.X86.HasAVX2 = tt.avx, tt.avx2
			cpu.X86.HasF16C, cpu.X86.HasAVXVNNI = tt.f16cBit, tt.vnniBit

			f := detectX86()
			if f.F16C != tt.wantF16C {
				t.Errorf("F16C = %v, want %v", f.F16C, tt.wantF16C)
			}
			if f.AVXVNNI != tt.wantVNNI {
				t.Errorf("AVXVNNI = %v, want %v", f.AVXVNNI, tt.wantVNNI)
			}
		})
	}
}
