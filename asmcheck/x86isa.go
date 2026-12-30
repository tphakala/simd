package asmcheck

// This file adds a static ISA-level check for the AMD64 assembly. For every TEXT
// symbol it reports the instructions that need more than AVX1, so a test can
// assert that a kernel's body never outruns the CPU feature its dispatch guard
// requires. It also records the first instruction that needs AVX at all (any VEX
// or EVEX encoding), so a test can assert the same of a kernel that stays within
// AVX1 but is dispatched without an AVX guard.
//
// The bug class it exists to catch is real and has shipped twice (#196, #197): a
// kernel named ...AVX, selected behind a plain cpu.X86.AVX guard, whose body in
// fact contains AVX2-only encodings. Such a kernel faults with #UD (SIGILL) on
// an AVX1-only CPU (Intel Sandy/Ivy Bridge, AMD Bulldozer) or on an
// AVX+FMA3-without-AVX2 CPU (AMD Piledriver, Steamroller). The trap is that the
// offending instruction
// often looks innocuous: VBROADCASTSS/VBROADCASTSD accept a register source only
// under AVX2, and every 256-bit integer operation is AVX2 because AVX1's YMM
// support is float-only.
//
// The check is pure source analysis: it needs no x86 hardware, no assembler and
// no build, so it runs everywhere the test suite does.

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// X86Level is the minimum x86 SIMD feature level an instruction requires.
type X86Level int

const (
	// X86LevelAVX covers AVX1 and everything below it (SSE, scalar, and any
	// non-SIMD instruction). It is the zero value, so an unclassified
	// instruction never inflates a kernel's level.
	X86LevelAVX X86Level = iota
	// X86LevelAVX2 means the instruction was introduced by AVX2.
	X86LevelAVX2
	// X86LevelAVX512 means the instruction needs an AVX-512 extension.
	X86LevelAVX512
)

// String names the feature level as it appears in this repo's kernel suffixes.
func (l X86Level) String() string {
	switch l {
	case X86LevelAVX2:
		return "AVX2"
	case X86LevelAVX512:
		return "AVX512"
	default:
		return "AVX"
	}
}

// X86Feature names a CPUID feature bit that is ORTHOGONAL to the AVX level
// ladder, so it cannot be expressed as an X86Level. A CPU can have AVX1 with or
// without it, which is why it needs its own axis rather than a rung.
type X86Feature string

// X86FeatureFMA is FMA3, CPUID.01H:ECX.FMA[bit 12], reported by Go as
// cpu.X86.HasFMA. It is a separate bit from AVX: Sandy Bridge and Ivy Bridge
// have AVX and no FMA3, and f64 and c128 have a dispatch case for exactly
// those parts. A VFMADD-family instruction reaching such a CPU faults
// with #UD (SIGILL), the same failure #196 and #197 were about on the AVX2 axis.
const X86FeatureFMA X86Feature = "FMA"

// X86Use is one instruction that requires a feature level above AVX1, or a
// feature off the level ladder, or both.
type X86Use struct {
	Line    int        // 1-based line number in the scanned source
	Text    string     // the instruction as written, without comments, with "" for a string and its value for a character
	Level   X86Level   // the level the instruction needs
	Feature X86Feature // an off-ladder feature it needs, or "" for none
	Reason  string     // why it needs that level or feature
}

// X86Kernel is one TEXT symbol together with the instructions in it that need
// more than plain AVX1.
//
// Off-ladder features are derived from Uses rather than stored alongside Level,
// so there is one place a feature can be recorded and no second field to keep in
// step with it.
type X86Kernel struct {
	Name  string   // symbol name, without the leading interpunct
	Line  int      // 1-based line of the TEXT directive
	Level X86Level // the highest level any instruction in the body needs
	Uses  []X86Use // qualifying instructions, in source order; nil when clean

	// AVX is the first instruction in the body that needs AVX state: a
	// V-prefixed mnemonic (VEX or EVEX, whatever the vector width), a YMM or ZMM
	// operand, or anything above AVX1 (including opaque hand-encoded
	// directives). It is nil when the body has none. It is recorded separately
	// from Uses, which lists only what exceeds AVX1, so a plain AVX1 kernel still
	// has no Uses. It is a pointer so that X86Kernel stays cheap to pass by value.
	AVX *X86Use
}

// NeedsAVX reports whether the kernel's body contains an instruction that
// faults on a CPU, or an OS configuration, without AVX.
func (k X86Kernel) NeedsAVX() bool { return k.AVX != nil }

// Needs reports whether the kernel's body uses an instruction requiring f.
func (k X86Kernel) Needs(f X86Feature) bool {
	return slices.ContainsFunc(k.Uses, func(u X86Use) bool { return u.Feature == f })
}

// FeatureUses returns the instructions in the kernel that require f, in source
// order.
func (k X86Kernel) FeatureUses(f X86Feature) []X86Use {
	out := make([]X86Use, 0, len(k.Uses))
	for _, u := range k.Uses {
		if u.Feature == f {
			out = append(out, u)
		}
	}
	return out
}

// avx2Mnemonics are AVX2-only in every VEX form, whatever their operands.
var avx2Mnemonics = map[string]bool{
	// Cross-lane permutes with an integer or full-width element selector.
	"VPERMPD": true, "VPERMQ": true, "VPERMD": true, "VPERMPS": true,
	"VPERM2I128": true, "VINSERTI128": true, "VEXTRACTI128": true,
	"VBROADCASTI128": true,
	// Integer broadcasts.
	"VPBROADCASTB": true, "VPBROADCASTW": true,
	"VPBROADCASTD": true, "VPBROADCASTQ": true,
	// Per-element variable shifts, integer blend, masked move.
	"VPSLLVD": true, "VPSLLVQ": true, "VPSRLVD": true, "VPSRLVQ": true,
	"VPSRAVD": true, "VPBLENDD": true, "VPMASKMOVD": true, "VPMASKMOVQ": true,
	// Gathers.
	"VPGATHERDD": true, "VPGATHERDQ": true, "VPGATHERQD": true, "VPGATHERQQ": true,
	"VGATHERDPS": true, "VGATHERDPD": true, "VGATHERQPS": true, "VGATHERQPD": true,
	// AVX2 256-bit integer ops whose mnemonic does not start with VP, so the
	// VP-on-YMM rule below cannot catch them. Both have a 128-bit SSE4.1 form.
	"VMPSADBW": true, "VMOVNTDQA": true,
}

// opaqueDirectives emit instruction bytes the assembler never sees as a
// mnemonic. This repo hand-encodes on amd64 deliberately: go1.26 assembles
// VPDPWSSD to the EVEX (AVX-512) form, which faults on Alder Lake, so i16's
// AVX-VNNI kernel spells it as BYTE directives instead (#169). Such bytes are
// opaque to source analysis, so treating them as AVX1-legal would let the
// repo's own documented workaround smuggle an arbitrarily high instruction into
// a kernel named for a lower tier. They report AVX2 instead: not because the
// bytes are known to be AVX2, but because a hand encoding always needs an
// explicit tier claim above plain AVX1.
var opaqueDirectives = map[string]bool{
	"BYTE": true, "WORD": true, "LONG": true, "QUAD": true,
}

// avx1YmmVPMnemonics are the only VP-prefixed instructions AVX1 defines on a YMM
// operand. AVX1's 256-bit support is float-only, so every other VP... form on a
// YMM register was introduced by AVX2. Keeping this as a closed whitelist (the
// AVX1 instruction set is frozen) makes the VP rule fail safe: a 256-bit integer
// operation nobody thought to enumerate is still reported. That safety is
// specific to the VP rule; see the scope note on X86LevelAVX for what the
// classifier as a whole does not model.
var avx1YmmVPMnemonics = map[string]bool{
	"VPERM2F128": true, // float lane permute
	"VPERMILPS":  true, // in-lane float permute
	"VPERMILPD":  true,
	"VPTEST":     true, // 256-bit form is AVX1
}

// evexMnemonics are the V-prefixed mnemonics that Go's assembler encodes only with EVEX, so they
// need AVX-512 whatever their operands. Some, such as VPDPWSSD, have a VEX form in a newer extension,
// which the assembler does not know. TestEVEXMnemonics compares the list with its opcode table.
var evexMnemonics = mnemonicSet(`
	V4FMADDPS V4FMADDSS V4FNMADDPS V4FNMADDSS VALIGND VALIGNQ VBLENDMPD VBLENDMPS VBROADCASTF32X2
	VBROADCASTF32X4 VBROADCASTF32X8 VBROADCASTF64X2 VBROADCASTF64X4 VBROADCASTI32X2 VBROADCASTI32X4
	VBROADCASTI32X8 VBROADCASTI64X2 VBROADCASTI64X4 VCOMPRESSPD VCOMPRESSPS VCVTPD2DQ VCVTPD2PS
	VCVTPD2QQ VCVTPD2UDQ VCVTPD2UDQX VCVTPD2UDQY VCVTPD2UQQ VCVTPS2QQ VCVTPS2UDQ VCVTPS2UQQ
	VCVTQQ2PD VCVTQQ2PS VCVTQQ2PSX VCVTQQ2PSY VCVTSD2USIL VCVTSD2USIQ VCVTSS2USIL VCVTSS2USIQ
	VCVTTPD2DQ VCVTTPD2QQ VCVTTPD2UDQ VCVTTPD2UDQX VCVTTPD2UDQY VCVTTPD2UQQ VCVTTPS2QQ VCVTTPS2UDQ
	VCVTTPS2UQQ VCVTTSD2USIL VCVTTSD2USIQ VCVTTSS2USIL VCVTTSS2USIQ VCVTUDQ2PD VCVTUDQ2PS
	VCVTUQQ2PD VCVTUQQ2PS VCVTUQQ2PSX VCVTUQQ2PSY VCVTUSI2SDL VCVTUSI2SDQ VCVTUSI2SSL VCVTUSI2SSQ
	VDBPSADBW VEXP2PD VEXP2PS VEXPANDPD VEXPANDPS VEXTRACTF32X4 VEXTRACTF32X8 VEXTRACTF64X2
	VEXTRACTF64X4 VEXTRACTI32X4 VEXTRACTI32X8 VEXTRACTI64X2 VEXTRACTI64X4 VFIXUPIMMPD VFIXUPIMMPS
	VFIXUPIMMSD VFIXUPIMMSS VFPCLASSPDX VFPCLASSPDY VFPCLASSPDZ VFPCLASSPSX VFPCLASSPSY VFPCLASSPSZ
	VFPCLASSSD VFPCLASSSS VGATHERPF0DPD VGATHERPF0DPS VGATHERPF0QPD VGATHERPF0QPS VGATHERPF1DPD
	VGATHERPF1DPS VGATHERPF1QPD VGATHERPF1QPS VGETEXPPD VGETEXPPS VGETEXPSD VGETEXPSS VGETMANTPD
	VGETMANTPS VGETMANTSD VGETMANTSS VINSERTF32X4 VINSERTF32X8 VINSERTF64X2 VINSERTF64X4
	VINSERTI32X4 VINSERTI32X8 VINSERTI64X2 VINSERTI64X4 VMOVDQA32 VMOVDQA64 VMOVDQU16 VMOVDQU32
	VMOVDQU64 VMOVDQU8 VP4DPWSSD VP4DPWSSDS VPABSQ VPANDD VPANDND VPANDNQ VPANDQ VPBLENDMB
	VPBLENDMD VPBLENDMQ VPBLENDMW VPBROADCASTMB2Q VPBROADCASTMW2D VPCMPB VPCMPD VPCMPQ VPCMPUB
	VPCMPUD VPCMPUQ VPCMPUW VPCMPW VPCOMPRESSB VPCOMPRESSD VPCOMPRESSQ VPCOMPRESSW VPCONFLICTD
	VPCONFLICTQ VPDPBUSD VPDPBUSDS VPDPWSSD VPDPWSSDS VPERMB VPERMI2B VPERMI2D VPERMI2PD VPERMI2PS
	VPERMI2Q VPERMI2W VPERMT2B VPERMT2D VPERMT2PD VPERMT2PS VPERMT2Q VPERMT2W VPERMW VPEXPANDB
	VPEXPANDD VPEXPANDQ VPEXPANDW VPLZCNTD VPLZCNTQ VPMADD52HUQ VPMADD52LUQ VPMAXSQ VPMAXUQ VPMINSQ
	VPMINUQ VPMOVB2M VPMOVD2M VPMOVDB VPMOVDW VPMOVM2B VPMOVM2D VPMOVM2Q VPMOVM2W VPMOVQ2M VPMOVQB
	VPMOVQD VPMOVQW VPMOVSDB VPMOVSDW VPMOVSQB VPMOVSQD VPMOVSQW VPMOVSWB VPMOVUSDB VPMOVUSDW
	VPMOVUSQB VPMOVUSQD VPMOVUSQW VPMOVUSWB VPMOVW2M VPMOVWB VPMULLQ VPMULTISHIFTQB VPOPCNTB
	VPOPCNTD VPOPCNTQ VPOPCNTW VPORD VPORQ VPROLD VPROLQ VPROLVD VPROLVQ VPRORD VPRORQ VPRORVD
	VPRORVQ VPSCATTERDD VPSCATTERDQ VPSCATTERQD VPSCATTERQQ VPSHLDD VPSHLDQ VPSHLDVD VPSHLDVQ
	VPSHLDVW VPSHLDW VPSHRDD VPSHRDQ VPSHRDVD VPSHRDVQ VPSHRDVW VPSHRDW VPSHUFBITQMB VPSLLVW VPSRAQ
	VPSRAVQ VPSRAVW VPSRLVW VPTERNLOGD VPTERNLOGQ VPTESTMB VPTESTMD VPTESTMQ VPTESTMW VPTESTNMB
	VPTESTNMD VPTESTNMQ VPTESTNMW VPXORD VPXORQ VRANGEPD VRANGEPS VRANGESD VRANGESS VRCP14PD
	VRCP14PS VRCP14SD VRCP14SS VRCP28PD VRCP28PS VRCP28SD VRCP28SS VREDUCEPD VREDUCEPS VREDUCESD
	VREDUCESS VRNDSCALEPD VRNDSCALEPS VRNDSCALESD VRNDSCALESS VRSQRT14PD VRSQRT14PS VRSQRT14SD
	VRSQRT14SS VRSQRT28PD VRSQRT28PS VRSQRT28SD VRSQRT28SS VSCALEFPD VSCALEFPS VSCALEFSD VSCALEFSS
	VSCATTERDPD VSCATTERDPS VSCATTERPF0DPD VSCATTERPF0DPS VSCATTERPF0QPD VSCATTERPF0QPS
	VSCATTERPF1DPD VSCATTERPF1DPS VSCATTERPF1QPD VSCATTERPF1QPS VSCATTERQPD VSCATTERQPS VSHUFF32X4
	VSHUFF64X2 VSHUFI32X4 VSHUFI64X2
`)

// fixedLengthMnemonics are the V-prefixed mnemonics whose EVEX forms never need AVX512VL, because they
// have one vector length: the scalar instructions, those on a part of an X register, such as VMOVD, and
// those that are always 512 bits wide, some without a Z register, such as VCVTPD2PS (SI), Y0.
// TestEVEXMnemonics compares the list with the opcode table of Go's assembler.
var fixedLengthMnemonics = mnemonicSet(`
	V4FMADDPS V4FMADDSS V4FNMADDPS V4FNMADDSS VADDSD VADDSS VBROADCASTF32X8 VBROADCASTF64X4
	VBROADCASTI32X8 VBROADCASTI64X4 VCMPSD VCMPSS VCOMISD VCOMISS VCVTPD2DQ VCVTPD2PS VCVTPD2UDQ
	VCVTQQ2PS VCVTSD2SI VCVTSD2SIQ VCVTSD2SS VCVTSD2USIL VCVTSD2USIQ VCVTSI2SDL VCVTSI2SDQ
	VCVTSI2SSL VCVTSI2SSQ VCVTSS2SD VCVTSS2SI VCVTSS2SIQ VCVTSS2USIL VCVTSS2USIQ VCVTTPD2DQ
	VCVTTPD2UDQ VCVTTSD2SI VCVTTSD2SIQ VCVTTSD2USIL VCVTTSD2USIQ VCVTTSS2SI VCVTTSS2SIQ VCVTTSS2USIL
	VCVTTSS2USIQ VCVTUQQ2PS VCVTUSI2SDL VCVTUSI2SDQ VCVTUSI2SSL VCVTUSI2SSQ VDIVSD VDIVSS VEXP2PD
	VEXP2PS VEXTRACTF32X8 VEXTRACTF64X4 VEXTRACTI32X8 VEXTRACTI64X4 VEXTRACTPS VFIXUPIMMSD
	VFIXUPIMMSS VFMADD132SD VFMADD132SS VFMADD213SD VFMADD213SS VFMADD231SD VFMADD231SS VFMSUB132SD
	VFMSUB132SS VFMSUB213SD VFMSUB213SS VFMSUB231SD VFMSUB231SS VFNMADD132SD VFNMADD132SS
	VFNMADD213SD VFNMADD213SS VFNMADD231SD VFNMADD231SS VFNMSUB132SD VFNMSUB132SS VFNMSUB213SD
	VFNMSUB213SS VFNMSUB231SD VFNMSUB231SS VFPCLASSPDZ VFPCLASSPSZ VFPCLASSSD VFPCLASSSS
	VGATHERPF0DPD VGATHERPF0DPS VGATHERPF0QPD VGATHERPF0QPS VGATHERPF1DPD VGATHERPF1DPS
	VGATHERPF1QPD VGATHERPF1QPS VGETEXPSD VGETEXPSS VGETMANTSD VGETMANTSS VINSERTF32X8 VINSERTF64X4
	VINSERTI32X8 VINSERTI64X4 VINSERTPS VMAXSD VMAXSS VMINSD VMINSS VMOVD VMOVHLPS VMOVHPD VMOVHPS
	VMOVLHPS VMOVLPD VMOVLPS VMOVQ VMOVSD VMOVSS VMULSD VMULSS VP4DPWSSD VP4DPWSSDS VPEXTRB VPEXTRD
	VPEXTRQ VPEXTRW VPINSRB VPINSRD VPINSRQ VPINSRW VRANGESD VRANGESS VRCP14SD VRCP14SS VRCP28PD
	VRCP28PS VRCP28SD VRCP28SS VREDUCESD VREDUCESS VRNDSCALESD VRNDSCALESS VRSQRT14SD VRSQRT14SS
	VRSQRT28PD VRSQRT28PS VRSQRT28SD VRSQRT28SS VSCALEFSD VSCALEFSS VSCATTERPF0DPD VSCATTERPF0DPS
	VSCATTERPF0QPD VSCATTERPF0QPS VSCATTERPF1DPD VSCATTERPF1DPS VSCATTERPF1QPD VSCATTERPF1QPS
	VSQRTSD VSQRTSS VSUBSD VSUBSS VUCOMISD VUCOMISS
`)

// mnemonicSet returns the names in a list with blanks between them as a set.
func mnemonicSet(names string) map[string]bool {
	set := map[string]bool{}
	for name := range strings.FieldsSeq(names) {
		set[name] = true
	}
	return set
}

// immShiftMnemonics are the packed shifts that take an immediate count. The VEX form of that takes
// its source from a register only.
var immShiftMnemonics = mnemonicSet(`
	VPSLLW VPSLLD VPSLLQ VPSLLDQ VPSRLW VPSRLD VPSRLQ VPSRLDQ VPSRAW VPSRAD
`)

var (
	// textRe matches a TEXT directive and captures the symbol name. Go asm
	// spells the package qualifier with an interpunct; a bare "." is accepted
	// too so a hand-written or transformed source still parses.
	textRe = regexp.MustCompile(`^TEXT\s+[·.]([A-Za-z_]\w*)`)
	// instrRe captures an instruction mnemonic, any EVEX decorator suffix, and
	// the operand text; splitX86Instr puts these into one spelling. Go's assembler
	// spells AVX-512 masking, broadcast and embedded rounding as a dotted suffix
	// (VADDPD.RN_SAE, VMOVUPS.Z), also with blanks around the dot, so the
	// suffix has to be part of the pattern; without it those lines match nothing
	// and are skipped as though they were not instructions at all. An operand that
	// starts with a sign or a parenthesis needs no blank in front, as in VPSRLD$1, Y1, Y2
	// and VPADDD((1+1)*8)(DI), Y1, Y2. The pattern takes one pair of parentheses inside another.
	// NAME(...) with nothing behind it is left out, because it is how a macro is called.
	instrRe = regexp.MustCompile(`^([A-Z][A-Z0-9]*)((?:\s*\.\s*[A-Z0-9_]+)*)(\s.*|[$*~+-].*|\((?:[^()]|\([^()]*\))*\)\s*[,:(*/%&|^<>+-].*)?$`)
	// colonPairRe matches two operands with a colon between them. That is an old
	// spelling with the operands in reverse: MOVQ X1: X0 is MOVQ X0, X1.
	colonPairRe = regexp.MustCompile(`([^,:]+):([^,:]+)`)
	// ymmRe matches a YMM register operand.
	ymmRe = regexp.MustCompile(`\bY\d+\b`)
	// zmmRe matches a ZMM register, but not a symbol such as ·Z0 or Z32, because an EVEX instruction
	// without a ZMM register can need AVX512VL.
	zmmRe = regexp.MustCompile(`(?:^|[^\p{L}\p{Nd}_·∕])Z(?:[12]?\d|3[01])(?:$|[^\p{L}\p{Nd}_·∕])`)
	// maskOperandRe matches an operand that is exactly an AVX-512 opmask
	// register. It is applied per operand, not to the whole operand string, so
	// a symbol that merely happens to be named K1 cannot look like a mask.
	maskOperandRe = regexp.MustCompile(`^K[0-7]$`)
	// xmmOperandRe matches an operand that is exactly an XMM register.
	xmmOperandRe = regexp.MustCompile(`^X\d+$`)
	// highOperandRe matches an operand that is exactly one of the XMM and YMM registers
	// that only EVEX can encode.
	highOperandRe = regexp.MustCompile(`^[XY](?:1[6-9]|2\d|3[01])$`)
	// gpOperandRe matches an operand that is exactly a general-purpose register. Go takes g
	// for R14.
	gpOperandRe = regexp.MustCompile(`^(?:[A-D]X|[SD]I|[SB]P|R\d+|g)$`)
	// addressRe matches the start of an operand that is a number without $. That is an address.
	addressRe = regexp.MustCompile(`^[-+~\s]*\d`)
	// fmaRe matches the FMA3 multiply-add family. The set is closed and regular:
	// an optional N for the negated forms, ADD or SUB, an optional second ADD or
	// SUB for the alternating VFMADDSUB/VFMSUBADD pair, one of the three operand
	// orders, then packed or scalar and single or double. Every member is FMA3,
	// in both its 128-bit and 256-bit form, so no operand inspection is needed:
	// unlike VBROADCASTSS, there is no FMA mnemonic with an AVX1-legal form.
	fmaRe = regexp.MustCompile(`^VF(N)?M(ADD|SUB)(ADD|SUB)?(132|213|231)[PS][SD]$`)
)

// noFeatureMnemonics are directives and instructions that carry no SIMD feature
// level, so they are classified without inspecting their operands.
var noFeatureMnemonics = map[string]bool{
	"TEXT": true, "DATA": true, "GLOBL": true, "FUNCDATA": true,
	"PCDATA": true, "RET": true, "NOP": true,
}

// nonVEXVMnemonics are V-prefixed mnemonics that are not VEX-encoded: VERR and
// VERW test segment readability and writability.
var nonVEXVMnemonics = map[string]bool{"VERR": true, "VERW": true}

// isVEXMnemonic applies the V-prefix rule: it reports whether a mnemonic starts
// with V and is not VERR or VERW, which names a VEX- or EVEX-encoded instruction.
// VEX-encoded mnemonics without the prefix, such as SHLXQ and KMOVW, return false.
func isVEXMnemonic(mnem string) bool {
	return strings.HasPrefix(mnem, "V") && !nonVEXVMnemonics[mnem]
}

// hasWideOperand reports whether an operand string names a YMM or ZMM register.
func hasWideOperand(operands string) bool {
	return ymmRe.MatchString(operands) || zmmRe.MatchString(operands)
}

// stripAsmComment removes a trailing // comment and surrounding whitespace from
// one line of Go assembly.
func stripAsmComment(line string) string {
	if i := strings.Index(line, "//"); i >= 0 {
		line = line[:i]
	}
	return strings.TrimSpace(line)
}

// cleanX86Line removes from a line of AMD64 assembly the comments, except a block comment that does
// not end on the line, and the text in quotes, which can hold a comma, a semicolon, a // or the name of
// a macro. A character is a number, so its value takes its place, with blanks to keep it apart.
func cleanX86Line(line string) string {
	return strings.TrimSpace(x86NoiseRe.ReplaceAllStringFunc(line, func(s string) string {
		switch s[0] {
		case '"':
			return `""`
		case '\'':
			r, _, _, _ := strconv.UnquoteChar(s[1:], '\'')
			return " " + strconv.Itoa(int(r)) + " "
		}
		return " "
	}))
}

// hasOperand reports whether re matches any single operand.
func hasOperand(operands string, re *regexp.Regexp) bool {
	for op := range strings.SplitSeq(operands, ",") {
		if re.MatchString(strings.TrimSpace(op)) {
			return true
		}
	}
	return false
}

// isEVEXForm reports whether a mnemonic that has VEX forms gets EVEX because of its operands. These
// are all such forms in Go's assembler besides the ones with a Z register, a mask, a suffix or a
// register above 15.
func isEVEXForm(mnem, operands string) bool {
	first, rest, _ := strings.Cut(operands, ",")
	first = strings.TrimSpace(first)
	switch {
	case immShiftMnemonics[mnem]:
		// The source is in memory. A count in memory is the first operand. With a second comma in
		// rest, the number can be an argument of a macro that stands for the count.
		second, dst, _ := strings.Cut(rest, ",")
		return strings.Contains(second, "(") || addressRe.MatchString(second) && !strings.Contains(dst, ",")
	case mnem == "VPERMQ" || mnem == "VPERMPD":
		// With the indices in a register, the first operand is the source, in a register or in
		// memory. In the VEX form it is an immediate, which can have parentheses too.
		return !strings.HasPrefix(first, "$") &&
			(ymmRe.MatchString(first) || strings.Contains(first, "(") || addressRe.MatchString(first))
	case strings.HasPrefix(mnem, "VPBROADCAST"):
		return gpOperandRe.MatchString(first)
	}
	return false
}

// splitX86Instr splits one AMD64 instruction into its mnemonic, its suffix without blanks, and its
// operands with commas between them. The mnemonic is empty for a statement that is not an
// instruction.
func splitX86Instr(instr string) (mnem, suffix, operands string) {
	m := instrRe.FindStringSubmatch(instr)
	if m == nil {
		return "", "", ""
	}
	operands = m[3]
	if strings.Contains(operands, ":") { // rare, and the replacement is slow
		operands = colonPairRe.ReplaceAllString(operands, "$2,$1")
	}
	return m[1], strings.Join(strings.Fields(m[2]), ""), strings.TrimSpace(operands)
}

// x86InstrLevel classifies one AMD64 instruction, returning the feature level it
// needs and a short reason. Anything AVX1-legal, and anything that is not an
// instruction at all, reports X86LevelAVX with an empty reason.
func x86InstrLevel(instr string) (level X86Level, reason string) {
	mnem, decorator, operands := splitX86Instr(instr)
	if noFeatureMnemonics[mnem] {
		return X86LevelAVX, ""
	}
	if opaqueDirectives[mnem] {
		return X86LevelAVX2, "hand-encoded " + mnem + " directive (opaque to source analysis)"
	}
	if decorator != "" {
		return X86LevelAVX512, "EVEX decorator " + decorator
	}
	if zmmRe.MatchString(operands) {
		return X86LevelAVX512, "ZMM operand"
	}
	if hasOperand(operands, maskOperandRe) {
		return X86LevelAVX512, "opmask operand"
	}
	if hasOperand(operands, highOperandRe) {
		return X86LevelAVX512, "register above 15 (VEX encodes only 0 to 15)"
	}
	if evexMnemonics[mnem] {
		return X86LevelAVX512, "AVX-512-only mnemonic"
	}
	if isEVEXForm(mnem, operands) {
		return X86LevelAVX512, "operands that " + mnem + " takes only in its AVX-512 form"
	}
	if avx2Mnemonics[mnem] {
		return X86LevelAVX2, "AVX2-only mnemonic"
	}
	if strings.HasPrefix(mnem, "VP") && ymmRe.MatchString(operands) && !avx1YmmVPMnemonics[mnem] {
		return X86LevelAVX2, "256-bit integer operation (AVX1 YMM support is float-only)"
	}
	// VBROADCASTSS/VBROADCASTSD take an m32/m64 source under AVX1; the
	// register-source form was added by AVX2. Go assembly puts the source first.
	if mnem == "VBROADCASTSS" || mnem == "VBROADCASTSD" {
		if src, _, ok := strings.Cut(operands, ","); ok && xmmOperandRe.MatchString(strings.TrimSpace(src)) {
			return X86LevelAVX2, "register-source " + mnem + " (AVX1 defines only the memory-source form)"
		}
	}
	return X86LevelAVX, ""
}

// x86InstrNeedsAVX reports whether one AMD64 instruction needs AVX state, with a
// short reason. That is every instruction x86InstrLevel puts above AVX1, every
// V-prefixed mnemonic except VERR and VERW (a 128-bit VEX form such as VMOVD
// faults without AVX just as a YMM one does), and any YMM or ZMM operand.
func x86InstrNeedsAVX(instr string) (needs bool, reason string) {
	if level, lreason := x86InstrLevel(instr); level > X86LevelAVX {
		return true, lreason
	}
	mnem, _, operands := splitX86Instr(instr)
	if isVEXMnemonic(mnem) {
		return true, "VEX-encoded " + mnem
	}
	if hasWideOperand(operands) {
		return true, "YMM or ZMM operand"
	}
	return false, ""
}

// x86InstrFeature reports the off-ladder CPUID feature one AMD64 instruction
// needs, or "" if it needs none. It is deliberately independent of
// x86InstrLevel: an FMA3 instruction is AVX1-legal as far as the level ladder is
// concerned, and an AVX-512 kernel's EVEX-encoded FMA needs no separate claim
// because every AVX-512 part implements FMA3. What this catches is the middle
// case the ladder cannot express, an AVX1 CPU without FMA3.
func x86InstrFeature(instr string) (feature X86Feature, reason string) {
	if mnem, _, _ := splitX86Instr(instr); fmaRe.MatchString(mnem) {
		return X86FeatureFMA, "FMA3 multiply-add (a CPUID bit separate from AVX)"
	}
	return "", ""
}

// ScanX86Source parses every TEXT symbol in an AMD64 assembly source and reports
// each one's required feature level together with the instructions that set it.
// Kernels are returned in source order. Content before the first TEXT directive
// (constant pools, includes) is ignored.
//
// Macros are not expanded. A statement of the form NAME(...) is taken for a macro
// call and skipped, so write a blank in front of an operand that starts with a
// parenthesis, as in VLDMXCSR (AX). A macro that is a part of a statement is read as
// it is written, which can give a wrong rating: VPERMQ SHUF(3, 1, 2, 0), Y1, Y2 counts
// as AVX-512, because SHUF(...) looks like an address. ScanX86UpperState and
// CheckDispatch return an error for it.
//
// A block comment has to end on its line. If not, its text is read as code, and code
// behind its end can be missed.
func ScanX86Source(src string) []X86Kernel {
	var out []X86Kernel
	cur := -1
	for i, raw := range strings.Split(src, "\n") {
		// Go assembly allows several statements on one line separated by ";",
		// which the hand-encoded byte runs in i16 use, and labels in front of each.
		// Classifying the raw line would see only the first statement and treat the
		// rest as operands. The backslash behind a line of a macro body is not part of it.
		for stmt := range strings.SplitSeq(strings.TrimSuffix(cleanX86Line(raw), `\`), ";") {
			stmt = strings.TrimSpace(stmt)
			for label := upperLabelRe.FindString(stmt); label != ""; label = upperLabelRe.FindString(stmt) {
				stmt = strings.TrimSpace(stmt[len(label):])
			}
			if m := textRe.FindStringSubmatch(stmt); m != nil {
				out = append(out, X86Kernel{Name: m[1], Line: i + 1})
				cur = len(out) - 1
				continue
			}
			if cur < 0 || stmt == "" {
				continue
			}
			level, reason := x86InstrLevel(stmt)
			feature, freason := x86InstrFeature(stmt)
			// Recorded before the AVX1 skip below, so Uses keeps listing only
			// what exceeds AVX1.
			if k := &out[cur]; k.AVX == nil {
				if needs, areason := x86InstrNeedsAVX(stmt); needs {
					k.AVX = &X86Use{Line: i + 1, Text: stmt, Level: level, Reason: areason}
				}
			}
			if level == X86LevelAVX && feature == "" {
				continue
			}
			if reason == "" {
				reason = freason
			}
			k := &out[cur]
			k.Uses = append(k.Uses, X86Use{
				Line: i + 1, Text: stmt, Level: level, Feature: feature, Reason: reason,
			})
			if level > k.Level {
				k.Level = level
			}
		}
	}
	return out
}

// DeclaredX86Level reports the feature level a kernel's name claims, from its
// suffix. Names ending in AVX512 claim AVX-512 and names ending in AVX2 claim
// AVX2. AVXVNNI also claims AVX2: AVX-VNNI is the VEX-encoded form of the
// dot-product instructions and every part that implements it also implements
// AVX2. Everything else (an ...AVX, ...SSE2 or unsuffixed kernel) claims no more
// than AVX1.
func DeclaredX86Level(name string) X86Level {
	switch {
	case strings.HasSuffix(name, "AVX512"):
		return X86LevelAVX512
	case strings.HasSuffix(name, "AVX2"), strings.HasSuffix(name, "AVXVNNI"):
		return X86LevelAVX2
	default:
		return X86LevelAVX
	}
}
