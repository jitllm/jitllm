package composer

import (
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

func keyRequest() Request {
	return Request{
		Graph:   graph.MatVec(jlm.RoleOutput, 64, 256),
		Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jlm.TypeQ4},
		Step:    Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32},
		Device:  Device{Kind: DeviceGPU, GroupShared: 48 << 10, Slots: 32, Lanes: 32},
	}
}

// TestRequestsFormSideBySide holds the cache to one formation per Key when
// requests are asked from many goroutines at once: each Key is formed once,
// every asker of it gets that formation, and its codes are those a registry
// asked one request at a time forms.
func TestRequestsFormSideBySide(t *testing.T) {
	var reqs []Request
	for _, w := range []int{64, 128, 192, 256} {
		for _, rows := range []int{1, 4} {
			req := keyRequest()
			req.Graph = graph.MatVec(jlm.RoleOutput, w, 256)
			req.Step.Rows = rows
			reqs = append(reqs, req)
		}
	}
	alone := Default()
	want := make([][]Code, len(reqs))
	for i, req := range reqs {
		_, codes, err := alone.Form(req)
		if err != nil {
			t.Fatal(err)
		}
		want[i] = codes
	}
	r := Default()
	const askers = 8
	got := make([][][]Code, askers)
	var wg sync.WaitGroup
	for a := range askers {
		got[a] = make([][]Code, len(reqs))
		wg.Go(func() {
			for j := range reqs {
				i := (j + a) % len(reqs)
				_, codes, err := r.Form(reqs[i])
				if err != nil {
					t.Error(err)
					return
				}
				got[a][i] = codes
			}
		})
	}
	wg.Wait()
	if n := r.Formed(); n != int64(len(reqs)) {
		t.Fatalf("%d askers of %d requests formed %d times, want each Key once", askers, len(reqs), n)
	}
	for a := range askers {
		for i := range reqs {
			if len(got[a][i]) == 0 || &got[a][i][0] != &got[0][i][0] {
				t.Fatalf("asker %d of request %d holds codes of its own, not the one formation", a, i)
			}
			if !reflect.DeepEqual(got[a][i], want[i]) {
				t.Fatalf("request %d formed side by side differs from the request formed alone", i)
			}
		}
	}
}

// TestFormIsCachedByKey holds the composer's one cache: a request formed
// twice is formed once and keyed alike, a change to anything it is formed
// from moves its Key, and a hit whose words differ is an error.
func TestFormIsCachedByKey(t *testing.T) {
	r := Default()
	k1, c1, err := r.Form(keyRequest())
	if err != nil {
		t.Fatal(err)
	}
	k2, c2, err := r.Form(keyRequest())
	if err != nil {
		t.Fatal(err)
	}
	if k1 != k2 || len(c1) == 0 || &c1[0] != &c2[0] {
		t.Fatalf("one request formed twice: keys %#x %#x, the second not the cached codes", k1, k2)
	}
	if n := len(r.cache.m); n != 1 {
		t.Fatalf("%d cache entries after one request twice", n)
	}

	moved := map[string]func(*Request, *Registry){
		"a step field": func(q *Request, _ *Registry) { q.Step.ActWindow = 64 },
		"a format":     func(q *Request, _ *Registry) { q.Formats[jlm.RoleOutput] = jlm.TypeQ8 },
		"an attribute": func(q *Request, _ *Registry) { q.Graph.Ops[0].Attr.Eps = 1e-6 },
		"the device":   func(q *Request, _ *Registry) { q.Device.Lanes = 64 },
		"the int8 form": func(_ *Request, x *Registry) {
			p := x.Profile(DeviceGPU)
			p.Int8 = nil
			x.SetProfile(DeviceGPU, p)
		},
		"the lowering": func(_ *Request, x *Registry) { x.SetLowering(DeviceGPU, gpuLowering{Poison: true}) },
		"a decomposition": func(_ *Request, x *Registry) {
			x.SetDecomposition(graph.OpMatVec, func(o graph.Op, c *Context) ([]Prim, error) { return nil, nil })
		},
	}
	for what, change := range moved {
		q, x := keyRequest(), Default()
		change(&q, x)
		k, _, err := x.keyOf(q)
		if err != nil {
			t.Fatalf("%s: %v", what, err)
		}
		if k == k1 {
			t.Errorf("changing %s left the key at %#x", what, k)
		}
	}

	// A forged entry under the request's key with other words.
	f := r.cache.m[k1]
	f.words = append([]uint64{1}, f.words...)
	r.cache.m[k1] = f
	if _, _, err := r.Form(keyRequest()); err == nil || !strings.Contains(err.Error(), "share the key") {
		t.Fatalf("a hit with other words gave %v, want the collision refused", err)
	}

	// A request that does not form is remembered: the second answer is the
	// cached error, with nothing formed again.
	bad := keyRequest()
	bad.Graph.Ops[0].Kind = graph.OpInvalid
	r2 := Default()
	_, _, e1 := r2.Form(bad)
	_, _, e2 := r2.Form(bad)
	if e1 == nil || e2 != e1 {
		t.Fatalf("an unformable request: %v, then %v; want one error, remembered", e1, e2)
	}

	// A registry with no cache forms every request afresh.
	plain := *Default()
	plain.cache = nil
	_, a, err := plain.Form(keyRequest())
	if err != nil {
		t.Fatal(err)
	}
	_, b, _ := plain.Form(keyRequest())
	if &a[0] == &b[0] {
		t.Fatal("a registry with no cache returned the same codes twice")
	}
}

// TestAnEditMovesTheKey holds every path that edits a registry's keyed
// state to dropping the suffix walked before it: each edit, made on a copy
// sharing the original's cached suffix, moves the copy's Key, leaves the
// original's where it was, and keys the copy as a fresh walk of it does.
func TestAnEditMovesTheKey(t *testing.T) {
	split := func(x *Registry) *Registry {
		p := x.Profile(DeviceGPU)
		p.Passes = append(p.Passes, Split{})
		x.SetProfile(DeviceGPU, p)
		return x
	}
	paths := []struct {
		name string
		kind DeviceKind
		prep func(*Registry) *Registry
		edit func(*Registry) *Registry
	}{
		{"SetProfile", DeviceGPU, nil, func(x *Registry) *Registry {
			p := x.Profile(DeviceGPU)
			p.Int8 = nil
			x.SetProfile(DeviceGPU, p)
			return x
		}},
		{"SetLowering", DeviceGPU, nil, func(x *Registry) *Registry {
			x.SetLowering(DeviceGPU, gpuLowering{Poison: true})
			return x
		}},
		{"SetDecomposition", DeviceGPU, nil, func(x *Registry) *Registry {
			x.SetDecomposition(graph.OpMatVec, func(o graph.Op, c *Context) ([]Prim, error) { return nil, nil })
			return x
		}},
		{"DropSegments", DeviceGPU, split, func(x *Registry) *Registry {
			x.DropSegments(DeviceGPU)
			return x
		}},
		{"PoisonWorkgroupMemory", DeviceGPU, nil, func(x *Registry) *Registry {
			x.PoisonWorkgroupMemory()
			return x
		}},
		{"WithoutInt8", DeviceGPU, nil, func(x *Registry) *Registry { return x.WithoutInt8(DeviceGPU) }},
		{"WithoutHalves", DeviceCPU, nil, func(x *Registry) *Registry { return x.WithoutHalves(DeviceCPU) }},
		{"WithoutSplits", DeviceGPU, nil, func(x *Registry) *Registry { return x.WithoutSplits(DeviceGPU) }},
		{"WithRemainders", DeviceGPU, nil, func(x *Registry) *Registry { return x.WithRemainders(DeviceGPU) }},
		{"ForPasses", DeviceGPU, nil, func(x *Registry) *Registry { return x.ForPasses(DeviceGPU) }},
	}
	for _, p := range paths {
		t.Run(p.name, func(t *testing.T) {
			req := keyRequest()
			req.Device.Kind = p.kind
			r := Default()
			if p.prep != nil {
				r = p.prep(r)
			}
			k0, _, err := r.keyOf(req)
			if err != nil {
				t.Fatal(err)
			}
			if _, ok := r.suffix.kinds[p.kind]; !ok {
				t.Fatal("keying a request cached no suffix")
			}
			x := *r
			e := p.edit(&x)
			k1, _, err := e.keyOf(req)
			if err != nil {
				t.Fatal(err)
			}
			if k1 == k0 {
				t.Fatalf("%s left the key at %#x", p.name, k1)
			}
			if k, _, err := r.keyOf(req); err != nil || k != k0 {
				t.Fatalf("%s on a copy moved the original's key %#x to %#x (%v)", p.name, k0, k, err)
			}
			fresh := *e
			fresh.suffix = nil
			if k, _, err := fresh.keyOf(req); err != nil || k != k1 {
				t.Fatalf("%s keyed %#x from its cached suffix, %#x walked afresh (%v)", p.name, k1, k, err)
			}
		})
	}
}

// TestTheSuffixIsWalkedOncePerKind holds keyOf to walking a device kind's
// profile, lowering and decompositions once until an edit, and reports the
// words a Form walks.
func TestTheSuffixIsWalkedOncePerKind(t *testing.T) {
	r := Default()
	gpu, cpu := keyRequest(), keyRequest()
	cpu.Device.Kind = DeviceCPU
	for range 5 {
		for _, req := range []Request{gpu, cpu} {
			if _, _, err := r.keyOf(req); err != nil {
				t.Fatal(err)
			}
		}
	}
	if n := r.suffix.walks; n != 2 {
		t.Fatalf("ten requests of two kinds walked the suffix %d times, want 2", n)
	}
	p := r.Profile(DeviceGPU)
	p.Int8 = nil
	r.SetProfile(DeviceGPU, p)
	for range 3 {
		if _, _, err := r.keyOf(gpu); err != nil {
			t.Fatal(err)
		}
	}
	if n := r.suffix.walks; n != 1 {
		t.Fatalf("three requests after an edit walked the suffix %d times, want 1", n)
	}
	for _, req := range []Request{gpu, cpu} {
		s, err := r.suffixOf(req.Device.Kind)
		if err != nil {
			t.Fatal(err)
		}
		_, w, err := r.keyOf(req)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("kind %d: %d words a Form walked before, %d now (the request's); the suffix's %d cached", req.Device.Kind, len(w), len(w)-len(s.words), len(s.words))
	}
}

// TestOnlyTheSettersWriteTheKeyedState holds every write of the registry's
// keyed maps to its setters, which drop the cached suffix: a write anywhere
// else in the package would form a stale Key. A planted write is found
// first, so the scan is known to fire.
func TestOnlyTheSettersWriteTheKeyedState(t *testing.T) {
	k := "func (r *Registry) Edit() {\n\tr."
	planted := k + "lowerings[DeviceGPU] = nil\n" +
		"\tr." + "profiles[DeviceGPU].Passes[0] = nil\n" +
		"\tm := r." + "decomps\n" +
		"\tclear(r." + "profiles)\n" +
		"\tmaps.Copy(r." + "lowerings, nil)\n" +
		"\tdelete(r." + "decomps, 0)\n" +
		"\tp := r." + "profiles[DeviceGPU]\n" +
		"\tif r." + "profiles[DeviceGPU].Int8 == nil {\n\t}\n}\n" +
		"func (r *Registry) SetLowering(kind DeviceKind, l Lowering) {\n\tr." + "lowerings[kind] = l\n}\n"
	if got := keyedWrites(planted); !slices.Equal(got, []int{2, 3, 4, 5, 6, 7}) {
		t.Fatalf("the scan found lines %v of planted writes at lines 2-7", got)
	}
	testmodels.SourceTree(t)
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatal("no source beside the package to scan")
	}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range keyedWrites(string(b)) {
			t.Errorf("%s:%d writes the registry's keyed state outside its setters", f, l)
		}
	}
}

// keyedWrites is the lines of src writing a registry's keyed maps outside
// its setters: an assignment through one, an element of one included, a
// clear, delete or copy into one, or the map itself taken whole into a
// variable, through which it could be written unseen.
func keyedWrites(src string) []int {
	const keyed = `\.(profiles|lowerings|decomps)\b`
	write := regexp.MustCompile(keyed + `[^=]*[^=!<>:]=[^=]|` +
		`(clear|delete|maps\.Copy|maps\.DeleteFunc)\(\w+` + keyed + `|` +
		`=\s*\w+` + keyed + `\s*$`)
	setter := regexp.MustCompile(`^func \(r \*Registry\) Set(Profile|Lowering|Decomposition)\(`)
	var lines []int
	in := false
	for i, ln := range strings.Split(src, "\n") {
		if strings.HasPrefix(ln, "func ") {
			in = setter.MatchString(ln)
		}
		if write.MatchString(ln) && !in {
			lines = append(lines, i+1)
		}
	}
	return lines
}

// TestViewsShareTheCache holds a registry's views to its one cache: a form
// one view formed is found by another, which counts none of it as its own,
// and a request a stated field moves (the launch cost) misses and is formed.
func TestViewsShareTheCache(t *testing.T) {
	r := Default()
	a, b := r.View(), r.View()
	if _, _, err := a.Form(keyRequest()); err != nil {
		t.Fatal(err)
	}
	if _, _, err := b.Form(keyRequest()); err != nil {
		t.Fatal(err)
	}
	if a.FormedHere() != 1 || b.FormedHere() != 0 || r.Formed() != 1 {
		t.Fatalf("one request through two views: formed %d and %d, %d in all; want 1, 0, 1", a.FormedHere(), b.FormedHere(), r.Formed())
	}
	q := keyRequest()
	q.Device.Launch++
	if _, _, err := b.Form(q); err != nil {
		t.Fatal(err)
	}
	if b.FormedHere() != 1 || r.Formed() != 2 {
		t.Fatalf("a request of another launch cost was found, not formed: %d here, %d in all", b.FormedHere(), r.Formed())
	}
}
