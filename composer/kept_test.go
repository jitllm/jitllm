package composer

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/kcache"
	"github.com/jitllm/jitllm/graph"
)

// keptRequests are a card's request and, where the composer lowers code for
// this host, the CPU's: IR on one, machine code on the other.
func keptRequests() []Request {
	reqs := []Request{keyRequest()}
	if isa := uint64(cpu.Probe().ISA()); LowersCPU(isa) {
		reqs = append(reqs, Request{
			Graph:   graph.MatVec(jlm.RoleOutput, 64, 256),
			Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jlm.TypeQ4},
			Step:    Step{Rows: 4, Page: 64, Keys: 1},
			Device:  Device{Kind: DeviceCPU, Slots: 1, Lanes: 8, ISA: isa, ExactDiv: true},
		})
	}
	return reqs
}

// TestFormsReadBackFromTheKernelCache: a registry that misses a form reads
// it from the kernel cache another registry kept it in, formed by no one,
// equal to what was formed; another device's name, another build's, or a
// registry whose CallWork differs reads nothing. Every form's codes read
// back from their encoding as they were.
func TestFormsReadBackFromTheKernelCache(t *testing.T) {
	dir := t.TempDir()
	open := func(build string) *kcache.Cache {
		c, err := kcache.Open(dir, kcache.WithBuild(build))
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	kc := open("a build")
	first := Default()
	first.SetKernelCache(kc, "a device")
	var want [][]Code
	for _, req := range keptRequests() {
		_, codes, err := first.Form(req)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, codes)
	}
	if first.Formed() != int64(len(want)) || first.Loaded() != 0 || first.Unkept() != 0 {
		t.Fatalf("the first registry formed %d, read %d and could not keep %d of %d", first.Formed(), first.Loaded(), first.Unkept(), len(want))
	}
	if st := kc.Stats(); st.Written != int64(len(want)) {
		t.Fatalf("%d forms kept of %d: %+v", st.Written, len(want), st)
	}
	second := Default()
	second.SetKernelCache(open("a build"), "a device")
	for i, req := range keptRequests() {
		_, codes, err := second.Form(req)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(codes, want[i]) {
			t.Fatalf("request %d read back other codes than were formed", i)
		}
	}
	if second.Formed() != 0 || second.Loaded() != int64(len(want)) {
		t.Fatalf("the second registry formed %d and read %d of %d", second.Formed(), second.Loaded(), len(want))
	}
	others := map[string]func() *Registry{
		"another device": func() *Registry { r := Default(); r.SetKernelCache(open("a build"), "another device"); return r },
		"another build":  func() *Registry { r := Default(); r.SetKernelCache(open("another build"), "a device"); return r },
		"another CallWork": func() *Registry {
			r := Default()
			r.CallWork = func(*Kernel, Step, Device) int64 { return 1 }
			r.SetKernelCache(open("a build"), "a device")
			return r
		},
	}
	for what, mk := range others {
		r := mk()
		for _, req := range keptRequests() {
			if _, _, err := r.Form(req); err != nil {
				t.Fatal(err)
			}
		}
		if r.Loaded() != 0 || r.Formed() != int64(len(want)) {
			t.Errorf("%s: read %d and formed %d of %d", what, r.Loaded(), r.Formed(), len(want))
		}
	}
}

// TestASpoiledFormIsFormedAgain: an entry whose bytes do not read back as
// codes -- whole and of its name, but its payload not gob's -- is formed
// again rather than trusted.
func TestASpoiledFormIsFormedAgain(t *testing.T) {
	dir := t.TempDir()
	kc, err := kcache.Open(dir, kcache.WithBuild("a build"))
	if err != nil {
		t.Fatal(err)
	}
	r := Default()
	r.SetKernelCache(kc, "a device")
	key, words, err := r.keyOf(keyRequest())
	if err != nil {
		t.Fatal(err)
	}
	if err := kc.Put(kc.Name(r.keptDevice(), words), []byte("not codes")); err != nil {
		t.Fatal(err)
	}
	k, codes, err := r.Form(keyRequest())
	if err != nil {
		t.Fatal(err)
	}
	if k != key || len(codes) == 0 || r.Loaded() != 0 || r.Formed() != 1 || kc.Stats().Refused != 1 {
		t.Fatalf("a spoiled entry: read %d, formed %d, %d codes, the cache %+v", r.Loaded(), r.Formed(), len(codes), kc.Stats())
	}
	des, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, de := range des {
		b, err := os.ReadFile(filepath.Join(dir, de.Name()))
		if err != nil {
			t.Fatal(err)
		}
		if len(b) > 0 && string(b[len(b)-len("not codes"):]) == "not codes" {
			t.Fatal("the spoiled entry was kept rather than replaced by the form formed again")
		}
	}
}
