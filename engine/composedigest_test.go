package engine

import (
	"bufio"
	"cmp"
	"errors"
	"fmt"
	"hash/fnv"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/convert"
	jcost "github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestComposedCodesDigest hashes every code the composer forms for each
// audited model, on the CPU with every block there and on the card the
// test's devices select with every block there, and for every card the
// hardware table describes (engine/cost), one hash a form: written to
// JITLLM_DIGEST_OUT, and held to JITLLM_DIGEST_BASE, such a file another
// build wrote on this box, where it names one. A change to how the composer
// walks its passes, rather than to what a pass does, leaves every hash as it
// was. JITLLM_DIGEST_MODELS picks models by substrings, comma-separated.
func TestComposedCodesDigest(t *testing.T) {
	out, base := os.Getenv("JITLLM_DIGEST_OUT"), os.Getenv("JITLLM_DIGEST_BASE")
	if out == "" && base == "" {
		t.Skip("JITLLM_DIGEST_OUT or JITLLM_DIGEST_BASE names the digests' file")
	}
	var picks []string
	if v := os.Getenv("JITLLM_DIGEST_MODELS"); v != "" {
		picks = strings.Split(v, ",")
	}
	g, gerr := openGPU(t)
	if gerr != nil {
		t.Logf("no card, the CPU's forms alone: %v", gerr)
	}
	if g != nil {
		defer g.Close()
	}
	got, keys := map[string][]uint64{}, map[string][]string{}
	ran, hit := 0, map[string]bool{}
	for _, src := range auditList(t, false, picks != nil || os.Getenv("JITLLM_AUDIT_MODEL") != "") {
		if picks != nil && !slices.ContainsFunc(picks, func(p string) bool { return strings.Contains(src.path, p) }) {
			continue
		}
		if picks == nil && src.size > 2<<30 && os.Getenv("JITLLM_SLOW") == "" {
			continue
		}
		t.Run(src.name, func(t *testing.T) {
			path := src.path
			if src.hf {
				path = jlmOfSafetensors(t, src.path)
			} else {
				p, err := convertPair(src.path, src.mmproj)
				if errors.Is(err, convert.ErrNotImplemented) || errors.Is(err, convert.ErrPart) || errors.Is(err, convert.ErrBadInput) {
					t.Skipf("not converted: %v", err)
				}
				if err != nil {
					t.Fatalf("convert: %v", err)
				}
				path = p
			}
			got[src.name+"\tcpu"], keys[src.name+"\tcpu"] = digestOn(t, path, nil)
			if g != nil {
				got[src.name+"\tcard"], keys[src.name+"\tcard"] = digestOn(t, path, g)
			}
			for _, p := range jcost.Hardware() {
				if p.Device.Kind == composer.DeviceGPU {
					k := src.name + "\t" + p.API + " " + p.Name
					got[k], keys[k] = describedDigests(t, path, p.Device.Device)
				}
			}
			ran++
			for _, p := range picks {
				if strings.Contains(src.path, p) {
					hit[p] = true
				}
			}
		})
	}
	if ran == 0 {
		t.Fatal("no model was composed: this gate proved nothing")
	}
	for _, p := range picks {
		if !hit[p] {
			t.Errorf("JITLLM_DIGEST_MODELS picks %q, and no model it names was composed on this box", p)
		}
	}
	if out != "" {
		f, err := os.Create(out)
		if err != nil {
			t.Fatal(err)
		}
		w := bufio.NewWriter(f)
		for _, k := range slices.Sorted(func(yield func(string) bool) {
			for k := range got {
				if !yield(k) {
					return
				}
			}
		}) {
			for i, d := range got[k] {
				fmt.Fprintf(w, "%s\t%016x\t%s\n", k, d, keys[k][i])
			}
		}
		if err := w.Flush(); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if base == "" {
		return
	}
	want, err := readDigests(base)
	if err != nil {
		t.Fatal(err)
	}
	for k, ds := range got {
		ws, ok := want[k]
		switch {
		case !ok:
			t.Errorf("%s: not in %s", k, base)
		case !slices.Equal(ds, ws):
			t.Errorf("%s: %d forms, %d of them not among the base's %d", k, len(ds), notIn(ds, ws), len(ws))
		}
	}
}

// digestOn is the sorted hashes of every form the composer made for the model
// at path, on the CPU where g is nil, else on g's card, and each one's Key.
func digestOn(t *testing.T, path string, g *gpu.GPU) ([]uint64, []string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var ds map[composer.Key]uint64
	if g == nil {
		s := digestInstance(t, m)
		defer s.Close()
		for _, d := range s.devices() {
			if e, ok := d.(*cpudev.Exec); ok && e.Composer() != nil {
				if w, want := e.Workers(), min(digestWidth, len(sched.DecodeCores())); w != want {
					t.Fatalf("the CPU device has %d workers, want %d: the digest would compare widths", w, want)
				}
				if ds, err = e.Composer().Digests(); err != nil {
					t.Fatal(err)
				}
				rp, wk := e.Composer().Replays()
				t.Logf("%d kernels replayed, %d walked", rp, wk)
			}
		}
	} else {
		s := cardInstance(t, m, g)
		defer s.Close()
		dev := s.WhereIs(s.lo)
		var ok bool
		if ds, ok, err = g.DigestsOn(dev); err != nil {
			t.Fatal(err)
		}
		if !ok {
			t.Fatalf("the blocks are on %s, which the tier does not name", dev)
		}
	}
	if len(ds) == 0 {
		t.Fatal("the composer formed nothing for the model")
	}
	return sortedDigests(ds)
}

// describedDigests is digestOn for a card the hardware table describes,
// every part of the model composed for it at a decode step and a prompt's:
// a hash of each code's name, passes and lowered kernel, and of why a
// composition was refused.
func describedDigests(t *testing.T, path string, d composer.Device) ([]uint64, []string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ds := map[composer.Key]uint64{}
	for _, s := range []composer.Step{{Rows: 1, Page: 64, Keys: 9}, {Rows: 16, Page: 64, Keys: 16}} {
		plan, err := composer.Default().Compose(m.Composing(), s, func(composer.Part) composer.Device { return d })
		h := fnv.New64a()
		if err != nil {
			fmt.Fprintf(h, "refused: %v", err)
			ds[composer.Key(len(ds))] = h.Sum64()
		}
		if plan == nil {
			continue
		}
		for _, pp := range plan.Parts {
			for _, c := range pp.Codes {
				h := fnv.New64a()
				fmt.Fprintf(h, "%d %s %q %d %d", s.Rows, c.Name, c.Passes, c.Groups, len(c.CPU))
				if c.GPU != nil {
					k, err := composer.KernelKey(c.GPU)
					if err != nil {
						t.Fatal(err)
					}
					fmt.Fprintf(h, " %x", k)
				}
				ds[composer.Key(len(ds))] = h.Sum64()
			}
		}
	}
	if len(ds) == 0 {
		t.Fatal("the composer formed nothing for the model")
	}
	return sortedDigests(ds)
}

// sortedDigests is ds' hashes in order, each with its Key.
func sortedDigests(ds map[composer.Key]uint64) ([]uint64, []string) {
	byDigest := make([][2]uint64, 0, len(ds))
	for k, d := range ds {
		byDigest = append(byDigest, [2]uint64{d, uint64(k)})
	}
	slices.SortFunc(byDigest, func(a, b [2]uint64) int {
		if a[0] != b[0] {
			return cmp.Compare(a[0], b[0])
		}
		return cmp.Compare(a[1], b[1])
	})
	out, ks := make([]uint64, len(byDigest)), make([]string, len(byDigest))
	for i, d := range byDigest {
		out[i], ks[i] = d[0], fmt.Sprintf("%016x", d[1])
	}
	return out, ks
}

// digestInstance is the instance a model runs through on the CPU: its
// tagger's or embedder's where it tags or embeds.
func digestInstance(t *testing.T, m *model.Model) *Instance {
	width := WithPool(cpu.WithSched(sched.WithCores(digestWidth)))
	switch {
	case len(m.Cfg.Labels) != 0 && m.Cfg.Head == nil:
		tg, err := NewTagger(m, width)
		if err != nil {
			t.Fatal(err)
		}
		return tg.st
	case m.IsEmbedding():
		e, err := NewEmbedder(m, width)
		if err != nil {
			t.Fatal(err)
		}
		return e.st
	}
	return testInstance(t, m, 16, width)
}

// digestWidth is the CPU workers every digest's instance takes: a CPU form
// follows the engine's width, so two digests taken at the widths two
// processes started with compare two configurations. A host with fewer
// CPUs takes them all, the same in both arms on that host.
const digestWidth = 8

func readDigests(path string) (map[string][]uint64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	out := map[string][]uint64{}
	for line := range strings.Lines(string(b)) {
		f := strings.Split(strings.TrimSpace(line), "\t")
		if len(f) < 3 {
			continue
		}
		var d uint64
		if _, err := fmt.Sscanf(f[2], "%x", &d); err != nil {
			return nil, err
		}
		k := f[0] + "\t" + f[1]
		out[k] = append(out[k], d)
	}
	return out, nil
}

// notIn is how many of ds are not in ws, both sorted, counted with
// multiplicity.
func notIn(ds, ws []uint64) int {
	n, j := 0, 0
	for _, d := range ds {
		for j < len(ws) && ws[j] < d {
			j++
		}
		if j < len(ws) && ws[j] == d {
			j++
			continue
		}
		n++
	}
	return n
}
