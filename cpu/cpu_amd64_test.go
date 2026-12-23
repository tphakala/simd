package cpu

import (
	"reflect"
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

// TestDetectX86_MapsPlainFlags pins every flag that detectX86 copies to the x/sys bit of the same
// name. LZCNT is the one where a mix-up would be silent: without it the encoding runs as BSR
// instead of faulting, and gives another result.
//
// It must not call t.Parallel(): it sets x/sys's package-level flags.
func TestDetectX86_MapsPlainFlags(t *testing.T) {
	saved := cpu.X86
	t.Cleanup(func() { cpu.X86 = saved })
	for _, name := range []string{
		"SSE2", "SSE3", "SSSE3", "SSE41", "SSE42", "AVX", "AVX2", "AVX512F", "AVX512VL",
		"BMI1", "BMI2", "LZCNT", "POPCNT", "PCLMULQDQ",
	} {
		bits := reflect.ValueOf(&cpu.X86).Elem()
		bits.SetZero()
		bits.FieldByName("Has" + name).SetBool(true)
		want := Features{SSE: true}
		reflect.ValueOf(&want).Elem().FieldByName(name).SetBool(true)
		if got := detectX86(); got != want {
			t.Errorf("only Has%s set: got %+v, want %+v", name, got, want)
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
