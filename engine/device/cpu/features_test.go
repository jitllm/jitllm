//go:build amd64 && linux

package cpu

import (
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestFeaturesAgreeWithTheKernel checks the JIT's CPUID probe against an
// independent source: /proc/cpuinfo, which the kernel filled from its own CPUID
// walk, so a bit read from the wrong leaf, register or position disagrees. On
// any host some flags are true and some false, so a probe stuck at either value
// fails.
func TestFeaturesAgreeWithTheKernel(t *testing.T) {
	b, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		t.Skipf("no /proc/cpuinfo: %v", err) // visible, and the rest still runs
	}
	var flags string
	for _, ln := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(ln, "flags") {
			flags = " " + strings.TrimSpace(strings.SplitN(ln, ":", 2)[1]) + " "
			break
		}
	}
	if flags == "" {
		t.Fatal("no flags line in /proc/cpuinfo: this gate proved nothing")
	}
	has := func(f string) bool { return strings.Contains(flags, " "+f+" ") }

	f := Probe()
	for _, c := range []struct {
		name string
		got  bool
		want bool
	}{
		// The SSE tier's floor and its two neighbours. "pni" is the kernel's
		// name for SSE3 (Prescott New Instructions), not a typo.
		{"sse2", f.SSE2, has("sse2")},
		{"pni", f.SSE3, has("pni")},
		{"ssse3", f.SSSE3, has("ssse3")},
		{"sse4_1", f.SSE41, has("sse4_1")},
		{"sse4_2", f.SSE42, has("sse4_2")},
		{"popcnt", f.POPCNT, has("popcnt")},
		{"avx2", f.AVX2, has("avx2")},
		{"fma", f.FMA, has("fma")},
		{"f16c", f.F16C, has("f16c")},
		{"avx_vnni", f.AVXVNNI, has("avx_vnni")},
		{"avx512_vnni", f.AVX512VNNI, has("avx512_vnni")},
		{"avx512f", f.AVX512F, has("avx512f")},
		{"avx512bw", f.AVX512BW, has("avx512bw")},
		{"avx512dq", f.AVX512DQ, has("avx512dq")},
		{"avx512vl", f.AVX512VL, has("avx512vl")},
	} {
		if c.got != c.want {
			t.Errorf("%s: probe says %v, /proc/cpuinfo says %v", c.name, c.got, c.want)
		}
	}

	// The OS half has no flag to compare against, so it is checked as an
	// implication: the kernel does not advertise avx2 where it refused to save
	// YMM state, so usable must follow from present. The converse is not
	// asserted.
	if f.AVX2 && !f.UsableAVX2() {
		t.Errorf("avx2 present but UsableAVX2 false: XCR0 said %v/%v", f.OSAVX, f.OSAVX512)
	}
	// The AVX-512 bits reach the hardware report through Unused and nothing
	// else, so the report is what holds them: each subset the kernel
	// advertises, named, and the OS half beside them.
	var unused []string
	for _, n := range [...]struct{ flag, name string }{
		{"avx512f", "avx512f"}, {"avx512dq", "avx512dq"}, {"avx512bw", "avx512bw"},
		{"avx512vl", "avx512vl"}, {"avx512_vnni", "avx512-vnni"},
	} {
		if has(n.flag) {
			unused = append(unused, n.name)
		}
	}
	if len(unused) > 0 && !f.OSAVX512 {
		unused = append(unused, "no os state")
	}
	if got := f.Unused(); !slices.Equal(got, unused) {
		t.Errorf("Unused() = %v, /proc/cpuinfo says %v", got, unused)
	}
	// The tier follows from the flags, checked against the same independent
	// source.
	wantTier := TierNone
	switch {
	case has("avx2") && has("fma") && has("f16c"):
		wantTier = TierAVX2
	case has("sse2") && has("pni") && has("ssse3") && has("sse4_1"):
		wantTier = TierSSE
	}
	if got := New().Tier(); got != wantTier {
		t.Errorf("New().Tier() = %v, /proc/cpuinfo says %v", got, wantTier)
	}
	t.Logf("tier=%v isa=[%v] sse2=%v sse3=%v ssse3=%v sse4.1=%v sse4.2=%v popcnt=%v",
		New().Tier(), f.ISA(), f.SSE2, f.SSE3, f.SSSE3, f.SSE41, f.SSE42, f.POPCNT)
	t.Logf("avx2=%v fma=%v f16c=%v | avx-vnni=%v avx512-vnni=%v | avx512 f=%v bw=%v dq=%v vl=%v | os avx=%v avx512=%v | usable avx2=%v | unused %v",
		f.AVX2, f.FMA, f.F16C, f.AVXVNNI, f.AVX512VNNI,
		f.AVX512F, f.AVX512BW, f.AVX512DQ, f.AVX512VL,
		f.OSAVX, f.OSAVX512, f.UsableAVX2(), f.Unused())
}

// TestThreadCodeAgreesWithTheKernel holds the CPUID read of the level-1
// instruction cache to the kernel's own (/sys/devices/system/cpu/cpu0/cache):
// a whole share of the size it states, among at most four threads.
func TestThreadCodeAgreesWithTheKernel(t *testing.T) {
	size := 0
	for i := 0; ; i++ {
		dir := "/sys/devices/system/cpu/cpu0/cache/index" + strconv.Itoa(i) + "/"
		typ, err := os.ReadFile(dir + "type")
		if err != nil {
			break
		}
		level, err := os.ReadFile(dir + "level")
		if err != nil || strings.TrimSpace(string(typ)) != "Instruction" || strings.TrimSpace(string(level)) != "1" {
			continue
		}
		b, err := os.ReadFile(dir + "size")
		if err != nil {
			t.Fatal(err)
		}
		kb, err := strconv.Atoi(strings.TrimSuffix(strings.TrimSpace(string(b)), "K"))
		if err != nil {
			t.Fatalf("the cache's size %q: %v", b, err)
		}
		size = kb << 10
	}
	if size == 0 {
		t.Skip("the kernel states no level-1 instruction cache") // visible, and the rest still runs
	}
	got := New().ThreadCode()
	if got <= 0 || size%got != 0 || size/got > 4 {
		t.Fatalf("a thread's instruction cache read %d bytes; the kernel states %d for the core", got, size)
	}
	t.Logf("%d bytes of the core's %d", got, size)
}

// TestDataCacheAgreesWithTheKernel holds the CPUID read of the level-1 data
// cache to the kernel's own (/sys/devices/system/cpu/cpu0/cache): its size
// over its ways, and its ways.
func TestDataCacheAgreesWithTheKernel(t *testing.T) {
	size, ways := 0, 0
	for i := 0; ; i++ {
		dir := "/sys/devices/system/cpu/cpu0/cache/index" + strconv.Itoa(i) + "/"
		typ, err := os.ReadFile(dir + "type")
		if err != nil {
			break
		}
		level, err := os.ReadFile(dir + "level")
		if err != nil || strings.TrimSpace(string(typ)) != "Data" || strings.TrimSpace(string(level)) != "1" {
			continue
		}
		b, err := os.ReadFile(dir + "size")
		if err != nil {
			t.Fatal(err)
		}
		kb, err := strconv.Atoi(strings.TrimSuffix(strings.TrimSpace(string(b)), "K"))
		if err != nil {
			t.Fatalf("the cache's size %q: %v", b, err)
		}
		w, err := os.ReadFile(dir + "ways_of_associativity")
		if err != nil {
			t.Fatal(err)
		}
		if ways, err = strconv.Atoi(strings.TrimSpace(string(w))); err != nil {
			t.Fatalf("the cache's ways %q: %v", w, err)
		}
		size = kb << 10
	}
	if size == 0 || ways == 0 {
		t.Skip("the kernel states no level-1 data cache") // visible, and the rest still runs
	}
	got := New().DataCache()
	if got.Ways != ways || got.Set != size/ways {
		t.Fatalf("the data cache read %+v; the kernel states %d bytes in %d ways", got, size, ways)
	}
	t.Logf("sets repeat every %d bytes, %d ways", got.Set, got.Ways)
}
