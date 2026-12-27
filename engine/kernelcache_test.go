package engine

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/composer/kcache"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// testBuild is the test binary as the kernel cache names its build: its own
// bytes, since a test binary states no revision (kcache.Build).
var testBuild = sync.OnceValues(func() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	f, err := os.Open(exe)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return "test " + hex.EncodeToString(h.Sum(nil)), nil
})

// openKernelCache is a kernel cache in dir under the test binary's build.
func openKernelCache(tb testing.TB, dir string) *kcache.Cache {
	tb.Helper()
	b, err := testBuild()
	if err != nil {
		tb.Fatal(err)
	}
	c, err := kcache.Open(dir, kcache.WithBuild(b))
	if err != nil {
		tb.Fatal(err)
	}
	return c
}

// envKernelCache is the kernel cache JITLLM_TEST_KERNEL_CACHE names, which
// every instance testInstance opens, every CPU device sharedCPU opens and
// every tier openGPU opens reads and keeps forms in: a gate run twice on one
// directory runs warm the second time. Nil where it names none.
var envKernelCache = sync.OnceValues(func() (*kcache.Cache, error) {
	dir := os.Getenv("JITLLM_TEST_KERNEL_CACHE")
	if dir == "" {
		return nil, nil
	}
	b, err := testBuild()
	if err != nil {
		return nil, err
	}
	return kcache.Open(dir, kcache.WithBuild(b))
})

// withEnvKernelCache is envKernelCache as an instance's option.
func withEnvKernelCache(tb testing.TB) Option {
	c, err := envKernelCache()
	if err != nil {
		tb.Fatalf("JITLLM_TEST_KERNEL_CACHE: %v", err)
	}
	return WithKernelCache(c)
}

// withEnvTierKernelCache is envKernelCache as a tier's option.
func withEnvTierKernelCache(tb testing.TB) gpu.Option {
	c, err := envKernelCache()
	if err != nil {
		tb.Fatalf("JITLLM_TEST_KERNEL_CACHE: %v", err)
	}
	return gpu.WithKernelCache(c)
}

// logEnvKernelCache logs what envKernelCache did over the test, and fails
// it where JITLLM_TEST_KERNEL_CACHE_WARM is set and the cache served
// nothing: a warm run that read no form ran cold.
func logEnvKernelCache(t *testing.T) {
	c, err := envKernelCache()
	if err != nil || c == nil {
		return
	}
	t.Cleanup(func() {
		st := c.Stats()
		t.Logf("kernel cache %s: %+v", c.Dir(), st)
		if os.Getenv("JITLLM_TEST_KERNEL_CACHE_WARM") != "" && st.Hits == 0 {
			t.Errorf("JITLLM_TEST_KERNEL_CACHE_WARM is set and the kernel cache served no form: %+v", st)
		}
	})
}

// kernelRun is what one load of a model did and answered: the forms its
// devices formed and read from the kernel cache, each form's digest, and
// its greedy tokens and last logits. Skip is why the arm did not run.
type kernelRun struct {
	Skip           string
	Asks           int64
	Formed, Loaded int64
	// CardFormed and CardLoaded are the card's part of Formed and Loaded.
	CardFormed, CardLoaded int64
	Digests                map[string]uint64
	Tokens                 []int32
	Logits                 []float32
	Stats                  kcache.Stats
}

// kernelPrompt is what every kernel-cache gate's load answers.
const kernelPrompt = "The capital of France is"

// loadWithKernels loads model m on arm -- "cpu", a CPU tier ("cpu:sse"), or
// a card's spec with every block on it -- on a CPU device and a tier of its
// own, so nothing of an earlier load in the process is found, both keeping
// forms in kc, and answers the prompt greedily.
func loadWithKernels(t *testing.T, m *model.Model, kc *kcache.Cache, arm string) kernelRun {
	t.Helper()
	before := kc.Stats()
	cpuOpts := []Option{WithKernelCache(kc)}
	if strings.HasPrefix(arm, "cpu:") {
		cpuOpts = append(cpuOpts, WithDevices(arm))
	}
	cd, err := OpenCPU(cpuOpts...)
	if err != nil {
		t.Fatal(err)
	}
	defer cd.Close()
	prompt := m.Vocab.Encode(kernelPrompt, true)
	const gen = 8
	s := testInstance(t, m, len(prompt)+gen+1, WithCPU(cd))
	defer s.Close()
	var g *gpu.GPU
	dev := nn.CPU
	if !strings.HasPrefix(arm, "cpu") {
		g, err = openGPU(t, gpu.WithDevices(arm), gpu.WithKernelCache(kc), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			return kernelRun{Skip: fmt.Sprintf("no %s here: %v", arm, err)}
		}
		defer g.Close()
		if err := s.SetDeviceLayers(g, -1); err != nil {
			t.Fatalf("placement on %s: %v (%s)", arm, err, g.Err())
		}
		if s.GPULayers() != m.Cfg.NLayer {
			t.Fatalf("%s took %d of %d blocks: %s", arm, s.GPULayers(), m.Cfg.NLayer, g.Err())
		}
		dev = s.WhereIs(0)
	}
	logits, err := s.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	var r kernelRun
	for range gen {
		tok := argmaxID(logits)
		r.Tokens = append(r.Tokens, tok)
		if logits, err = s.Forward(tok); err != nil {
			t.Fatal(err)
		}
	}
	r.Logits = slices.Clone(logits)
	r.Digests = map[string]uint64{}
	devs := []string{nn.CPU}
	if dev != nn.CPU {
		devs = append(devs, dev)
	}
	for _, d := range devs {
		a := s.Account(d)
		r.Asks += a.Asks
		r.Formed += a.Formed
		r.Loaded += a.Loaded
		if d != nn.CPU {
			r.CardFormed, r.CardLoaded = a.Formed, a.Loaded
		}
	}
	for _, d := range s.devices() {
		if e, ok := d.(*cpudev.Exec); ok && e.Composer() != nil {
			ds, err := e.Composer().Digests()
			if err != nil {
				t.Fatal(err)
			}
			for k, v := range ds {
				r.Digests[fmt.Sprintf("cpu %016x", uint64(k))] = v
			}
		}
	}
	if g != nil {
		ds, ok, err := g.DigestsOn(dev)
		if err != nil || !ok {
			t.Fatalf("the digests on %s: %v (named %v)", dev, err, ok)
		}
		for k, v := range ds {
			r.Digests[fmt.Sprintf("card %016x", uint64(k))] = v
		}
	}
	after := kc.Stats()
	r.Stats = kcache.Stats{Hits: after.Hits - before.Hits, Misses: after.Misses - before.Misses,
		Refused: after.Refused - before.Refused, Written: after.Written - before.Written, Evicted: after.Evicted - before.Evicted}
	return r
}

// sameAnswer fails t where two loads answered differently: the tokens, and
// the last logits bit for bit on the CPU, within tol on a card.
func sameAnswer(t *testing.T, what string, a, b kernelRun, tol float64) {
	t.Helper()
	if !slices.Equal(a.Tokens, b.Tokens) {
		t.Fatalf("%s: tokens %v, want %v", what, b.Tokens, a.Tokens)
	}
	if len(a.Logits) != len(b.Logits) {
		t.Fatalf("%s: %d logits, want %d", what, len(b.Logits), len(a.Logits))
	}
	worst := 0.0
	for i := range a.Logits {
		if math.IsNaN(float64(a.Logits[i])) || math.IsInf(float64(a.Logits[i]), 0) {
			t.Fatalf("%s: logit %d of the reference is %v", what, i, a.Logits[i])
		}
		worst = max(worst, math.Abs(float64(a.Logits[i]-b.Logits[i])))
	}
	if worst > tol {
		t.Fatalf("%s: the last logits differ by up to %g, past %g", what, worst, tol)
	}
	t.Logf("%s: the same %d tokens, logits within %g", what, len(a.Tokens), worst)
}

// kernelArms is the CPU and every card the test's devices select.
func kernelArms() []string {
	return append([]string{"cpu"}, testdevices.Specs("cuda", "vulkan", "metal")...)
}

// kernelTol is the logits' bound between two loads of arm: none on the CPU,
// whose kernels and order are the same; a card's tuners may order a
// reduction otherwise in another tier.
func kernelTol(arm string) float64 {
	if strings.HasPrefix(arm, "cpu") {
		return 0
	}
	return 1e-3
}

const kernelChildVar = "JITLLM_KERNEL_CACHE_CHILD"

// kernelChild is a child process's load: the cache's directory, the model,
// the arm and where it writes what it did.
type kernelChild struct {
	Dir, Path, Arm, Out string
}

// TestASecondProcessComposesNothing holds the kernel cache to the user's
// decision: a process loading a model on a device this build loaded it on
// before, in another process, composes nothing -- every form is read from
// the cache -- and runs the same forms (each form's digest, by its Key) to
// the same answer. Each arm runs two child processes of this binary on one
// cache: the first composes and keeps, the second reads. On a binary whose
// text is loaded at another address each run (macOS), a Key that hashed a
// function's address would name another entry in the second, which reads
// nothing.
func TestASecondProcessComposesNothing(t *testing.T) {
	if v := os.Getenv(kernelChildVar); v != "" {
		var c kernelChild
		if err := json.Unmarshal([]byte(v), &c); err != nil {
			t.Fatal(err)
		}
		m, err := model.Open(c.Path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		r := loadWithKernels(t, m, openKernelCache(t, c.Dir), c.Arm)
		b, err := json.Marshal(r)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(c.Out, b, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	names := []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf"}
	ran := 0
	for _, name := range names {
		for _, arm := range kernelArms() {
			t.Run(name+"/"+arm, func(t *testing.T) {
				path := jlmOf(t, testmodels.Path(name))
				dir := t.TempDir()
				first := kernelChildRun(t, dir, path, arm, "first")
				if first.Skip != "" {
					noDevice(t, arm, fmt.Errorf("%s", first.Skip))
				}
				if first.Formed == 0 || first.Stats.Written == 0 {
					t.Fatalf("the first process formed %d forms and kept %d: it composed nothing to keep (%+v)", first.Formed, first.Stats.Written, first.Stats)
				}
				second := kernelChildRun(t, dir, path, arm, "second")
				t.Logf("first: %d asks, %d formed, %d read, %+v; second: %d asks, %d formed, %d read, %+v",
					first.Asks, first.Formed, first.Loaded, first.Stats, second.Asks, second.Formed, second.Loaded, second.Stats)
				if second.Formed != 0 {
					t.Errorf("the second process formed %d forms, read %d: it composed what the first kept", second.Formed, second.Loaded)
				}
				if second.Loaded != first.Formed {
					t.Errorf("the second process read %d forms, the first formed %d", second.Loaded, first.Formed)
				}
				if second.Asks != first.Asks {
					t.Errorf("the second process asked %d forms, the first %d", second.Asks, first.Asks)
				}
				if len(first.Digests) == 0 {
					t.Fatal("no form's digest was read")
				}
				for k, d := range first.Digests {
					if got, ok := second.Digests[k]; !ok || got != d {
						t.Errorf("form %s: the second process's digest %016x (held %v), the first's %016x", k, got, ok, d)
					}
				}
				if len(second.Digests) != len(first.Digests) {
					t.Errorf("the second process holds %d forms, the first %d", len(second.Digests), len(first.Digests))
				}
				sameAnswer(t, "the second process", first, second, kernelTol(arm))
				ran++
			})
		}
	}
	if ran == 0 {
		t.Fatal("no arm ran: this gate proved nothing")
	}
}

// kernelChildRun runs arm's load of the model at path in a child process
// of this binary, on the cache in dir, and is what it did.
func kernelChildRun(t *testing.T, dir, path, arm, which string) kernelRun {
	t.Helper()
	out := filepath.Join(t.TempDir(), which+".json")
	spec, err := json.Marshal(kernelChild{Dir: dir, Path: path, Arm: arm, Out: out})
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestASecondProcessComposesNothing$", "-test.v", "-test.count=1")
	cmd.Env = append(slices.DeleteFunc(os.Environ(), func(e string) bool {
		return strings.HasPrefix(e, "JITLLM_TEST_KERNEL_CACHE")
	}), kernelChildVar+"="+string(spec))
	var log bytes.Buffer
	cmd.Stdout, cmd.Stderr = &log, &log
	if err := cmd.Run(); err != nil {
		t.Fatalf("the %s process: %v\n%s", which, err, log.String())
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatalf("the %s process wrote nothing: %v\n%s", which, err, log.String())
	}
	var r kernelRun
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

// TestTheKernelCacheKeepsDevicesApart: what one device composed is never
// read for another. The CPU at its SSE tier reads nothing its default tier
// kept, nor the default tier anything the SSE tier kept, and a card under
// one API reads nothing it kept under another; each reads back what it kept
// itself, so a cache that kept nothing does not pass for one that keeps
// devices apart.
func TestTheKernelCacheKeepsDevicesApart(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	t.Run("cpu", func(t *testing.T) {
		def, err := OpenCPU()
		if err != nil {
			t.Fatal(err)
		}
		sse, err := OpenCPU(WithDevices("cpu:sse"))
		if err != nil {
			def.Close()
			t.Fatal(err)
		}
		same := def.Target.ISA() == sse.Target.ISA()
		def.Close()
		sse.Close()
		if same {
			t.Skip("this host's default tier is its SSE tier")
		}
		kc := openKernelCache(t, t.TempDir())
		a := loadWithKernels(t, m, kc, "cpu")
		b := loadWithKernels(t, m, kc, "cpu:sse")
		c := loadWithKernels(t, m, kc, "cpu")
		d := loadWithKernels(t, m, kc, "cpu:sse")
		t.Logf("default %d formed; sse %d formed, %d read; default again %d read; sse again %d read",
			a.Formed, b.Formed, b.Loaded, c.Loaded, d.Loaded)
		switch {
		case a.Formed == 0:
			t.Fatal("the default tier formed nothing")
		case b.Loaded != 0:
			t.Fatalf("the SSE tier read %d forms the default tier kept", b.Loaded)
		case b.Formed == 0:
			t.Fatal("the SSE tier formed nothing")
		case c.Formed != 0 || c.Loaded != a.Formed:
			t.Fatalf("the default tier again formed %d and read %d of the %d it kept", c.Formed, c.Loaded, a.Formed)
		case d.Formed != 0 || d.Loaded != b.Formed:
			t.Fatalf("the SSE tier again formed %d and read %d of the %d it kept", d.Formed, d.Loaded, b.Formed)
		}
		sameAnswer(t, "the default tier again", a, c, 0)
		sameAnswer(t, "the SSE tier again", b, d, 0)
	})
	cards := testdevices.Specs("cuda:0", "vulkan:0")
	if len(cards) < 2 {
		return
	}
	t.Run(cards[0]+"/"+cards[1], func(t *testing.T) {
		kc := openKernelCache(t, t.TempDir())
		a := loadWithKernels(t, m, kc, cards[0])
		if a.Skip != "" {
			noDevice(t, cards[0], fmt.Errorf("%s", a.Skip))
		}
		b := loadWithKernels(t, m, kc, cards[1])
		if b.Skip != "" {
			noDevice(t, cards[1], fmt.Errorf("%s", b.Skip))
		}
		c := loadWithKernels(t, m, kc, cards[1])
		t.Logf("%s formed %d; %s formed %d and read %d; again formed %d and read %d",
			cards[0], a.CardFormed, cards[1], b.CardFormed, b.CardLoaded, c.CardFormed, c.CardLoaded)
		switch {
		case a.CardFormed == 0:
			t.Fatalf("%s formed nothing", cards[0])
		case b.CardLoaded != 0:
			t.Fatalf("%s read %d forms %s kept", cards[1], b.CardLoaded, cards[0])
		case b.CardFormed == 0:
			t.Fatalf("%s formed nothing", cards[1])
		case c.CardFormed != 0 || c.CardLoaded != b.CardFormed:
			t.Fatalf("%s again formed %d and read %d of the %d it kept", cards[1], c.CardFormed, c.CardLoaded, b.CardFormed)
		}
	})
}

// TestACorruptKernelIsComposedAgain: an entry that is not whole -- a byte of
// its payload changed, cut short, or another entry's under its name -- is
// refused, removed and composed again, to the same answer; the load after
// reads back what that one kept.
func TestACorruptKernelIsComposedAgain(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ran := 0
	for _, arm := range kernelArms() {
		t.Run(arm, func(t *testing.T) {
			dir := t.TempDir()
			kc := openKernelCache(t, dir)
			first := loadWithKernels(t, m, kc, arm)
			if first.Skip != "" {
				noDevice(t, arm, fmt.Errorf("%s", first.Skip))
			}
			if first.Formed == 0 || first.Stats.Written == 0 {
				t.Fatalf("the first load formed %d and kept %d", first.Formed, first.Stats.Written)
			}
			n := corruptEntries(t, dir)
			second := loadWithKernels(t, m, kc, arm)
			t.Logf("%d entries spoiled; the load after: %d formed, %d read, %+v", n, second.Formed, second.Loaded, second.Stats)
			switch {
			case second.Stats.Refused != int64(n):
				t.Fatalf("%d entries refused, %d spoiled", second.Stats.Refused, n)
			case second.Loaded != 0:
				t.Fatalf("%d forms read from spoiled entries", second.Loaded)
			case second.Formed != first.Formed:
				t.Fatalf("%d forms formed again, %d the first time", second.Formed, first.Formed)
			}
			sameAnswer(t, "composed again", first, second, kernelTol(arm))
			third := loadWithKernels(t, m, kc, arm)
			if third.Formed != 0 || third.Loaded != first.Formed {
				t.Fatalf("the load after formed %d and read %d of the %d kept again", third.Formed, third.Loaded, first.Formed)
			}
			sameAnswer(t, "read back", first, third, kernelTol(arm))
			ran++
		})
	}
	if ran == 0 {
		t.Fatal("no arm ran: this gate proved nothing")
	}
}

// corruptEntries spoils every entry in dir and is how many: the first holds
// the second's bytes under its own name, the rest a byte of their payload
// flipped, every third of those cut short as well.
func corruptEntries(t *testing.T, dir string) int {
	t.Helper()
	des, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var paths []string
	for _, de := range des {
		if de.Type().IsRegular() && len(de.Name()) == 64 {
			paths = append(paths, filepath.Join(dir, de.Name()))
		}
	}
	if len(paths) < 2 {
		t.Fatalf("%d entries kept: too few to spoil", len(paths))
	}
	for i, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		switch {
		case i == 0:
			if b, err = os.ReadFile(paths[1]); err != nil {
				t.Fatal(err)
			}
		default:
			b[len(b)-1-len(b)/3] ^= 0x40
			if i%3 == 0 {
				b = b[:len(b)-len(b)/5]
			}
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return len(paths)
}
