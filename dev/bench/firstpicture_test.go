package bench

import (
	"context"
	"fmt"
	"os"
	"reflect"
	"runtime/pprof"
	"sort"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestFirstPictureRow is one sample of the first-picture row, a process
// each: the model opened untimed, then the instance made and placed on a
// card (make), the first prompt with a picture prefilled on a fresh
// session to its logits (first), and a second, another picture, on
// another session (warm). It prints one ROW line; a script alternates two
// binaries' processes ABBA and takes the per-pair ratios (RULE 2).
//
// JITLLM_ROW_FIRSTPICTURE=1 runs it; JITLLM_ROW_MODEL, JITLLM_ROW_W and
// JITLLM_ROW_H as TestTwoSessionRow's. JITLLM_ROW_ACCOUNT=1 accounts the
// warm prefill: the card's counters moved over it, its kernels by form, and
// a CPU profile written to JITLLM_ROW_PROFILE.
func TestFirstPictureRow(t *testing.T) {
	if os.Getenv("JITLLM_ROW_FIRSTPICTURE") != "1" {
		t.Skip("a row: JITLLM_ROW_FIRSTPICTURE=1 runs it")
	}
	name := envOr("JITLLM_ROW_MODEL", "Qwen2.5-VL-3B-Instruct-Q4_K_M-vlm.jlm")
	w, h := envInt("JITLLM_ROW_W", 640), envInt("JITLLM_ROW_H", 480)
	path := testmodels.Path(name)
	if _, err := os.Stat(path); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS) -- this row proved nothing", err)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	spec := testdevices.Like(t, "cuda:0")
	g, err := gpu.OpenWith(gpu.WithAdmit(testdevices.Admit()), gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.Sessions, c.StepRows = 2, engine.MaxStepRows }))
	if err != nil || g == nil {
		t.Fatalf("NO CARD (%v): this row proved nothing", err)
	}
	defer g.Close()
	const maxSeq = 2048
	t0 := time.Now()
	in := testInstance(t, m, maxSeq, engine.WithDevices(spec))
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mk := ms(time.Since(t0))
	if in.GPULayers() != m.Cfg.NLayer || !in.HeadOnDevice() {
		t.Fatalf("%d of %d blocks on the card, head there %v: %s", in.GPULayers(), m.Cfg.NLayer, in.HeadOnDevice(), g.Err())
	}
	pool := engine.NewPool()
	if err := pool.Serve(in, 0); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := pool.Unserve(in); err != nil {
			t.Error(err)
		}
	}()
	r := &twoSessionRig{t: t, m: m, pool: pool, maxSeq: maxSeq, w: w, h: h}
	prefill := func(round int) float64 {
		spans := r.pictureSpans(round)
		s := r.session()
		defer s.Close()
		t0 := time.Now()
		if err := s.Run(context.Background(), engine.PhasePrefill, func(in *engine.Instance) error {
			_, err := in.PrefillMixed(spans...)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		return ms(time.Since(t0))
	}
	first := prefill(0)
	stop := warmAccount(t, g)
	warm := prefill(1)
	stop()
	if os.Getenv("JITLLM_ROW_ACCOUNT") == "1" {
		warmSplit(t, r, g)
	}
	fmt.Printf("ROW make %.1f first %.1f warm %.1f positions %d blocks %v of %d\n",
		mk, first, warm, r.picturePositions(0), g.Placed(), len(m.Layers))
}

// warmAccount starts the warm prefill's account under JITLLM_ROW_ACCOUNT=1
// and returns what ends and prints it.
func warmAccount(t *testing.T, g *gpu.GPU) func() {
	if os.Getenv("JITLLM_ROW_ACCOUNT") != "1" {
		return func() {}
	}
	ctr := g.Counters()
	ctr.SetCUDAKernelTiming(true)
	ctr.CUDAKernelTimes()
	var prof *os.File
	if p := os.Getenv("JITLLM_ROW_PROFILE"); p != "" {
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := pprof.StartCPUProfile(f); err != nil {
			t.Fatal(err)
		}
		prof = f
	}
	s0 := g.Stats()
	return func() {
		s1 := g.Stats()
		if prof != nil {
			pprof.StopCPUProfile()
			if err := prof.Close(); err != nil {
				t.Error(err)
			}
		}
		a, b := reflect.ValueOf(s0), reflect.ValueOf(s1)
		for i := range a.NumField() {
			f := a.Type().Field(i)
			switch x, y := a.Field(i), b.Field(i); x.Kind() {
			case reflect.Int, reflect.Int64:
				if d := y.Int() - x.Int(); d != 0 {
					if f.Type == reflect.TypeOf(time.Duration(0)) {
						fmt.Printf("ACCT stat %s %.1f ms\n", f.Name, ms(time.Duration(d)))
					} else {
						fmt.Printf("ACCT stat %s %d\n", f.Name, d)
					}
				}
			}
		}
		us, n := ctr.CUDAKernelTimes()
		names := make([]string, 0, len(us))
		total := 0.0
		for k, v := range us {
			names = append(names, k)
			total += v
		}
		sort.Slice(names, func(i, j int) bool { return us[names[i]] > us[names[j]] })
		fmt.Printf("ACCT kernels %.1f ms\n", total/1000)
		for _, k := range names {
			fmt.Printf("ACCT kernel %-40s %9.1f us %5d\n", k, us[k], n[k])
		}
	}
}

// warmSplit times a warm picture prompt's parts apart: the picture's decode
// into words (Go), the whole prompt -- the picture's ops (its stages, entry,
// blocks and head, each on the device holding it) then the text's blocks --
// and the prompt's prefill over rows given in the picture's place, with the
// card's work in each. The picture's ops are the difference of the two.
func warmSplit(t *testing.T, r *twoSessionRig, g *gpu.GPU) {
	spans := r.pictureSpans(2)
	at := -1
	for i, sp := range spans {
		if sp.Input != nil {
			at = i
		}
	}
	if at < 0 {
		t.Fatal("the prompt carries no picture")
	}
	in := spans[at].Input
	var sc model.InputScratch
	for range 2 {
		if err := in.Src.Decode(&sc); err != nil {
			t.Fatal(err)
		}
	}
	t0 := time.Now()
	if err := in.Src.Decode(&sc); err != nil {
		t.Fatal(err)
	}
	fmt.Printf("ACCT split decode %.1f ms\n", ms(time.Since(t0)))
	dst := make([]float32, in.Rows*r.m.Cfg.NEmbd)
	deep := make([]float32, in.Rows*r.m.Cfg.TapsWidth())
	s := r.session()
	defer s.Close()
	run := func(name string, f func(*engine.Instance) error) {
		s0 := g.Stats()
		t0 := time.Now()
		if err := s.Run(context.Background(), engine.PhasePrefill, f); err != nil {
			t.Fatal(err)
		}
		el := time.Since(t0)
		s1 := g.Stats()
		fmt.Printf("ACCT split %s %.1f ms: card layers %.1f ms, %d submission(s), stage %.1f submit %.1f read %.1f ms\n", name, ms(el),
			ms(s1.TLayer-s0.TLayer), s1.Submits-s0.Submits, ms(s1.TSubStage-s0.TSubStage), ms(s1.TSubLaunch-s0.TSubLaunch), ms(s1.TSubRead-s0.TSubRead))
	}
	for k := range 2 {
		run(fmt.Sprintf("prompt%d", k), func(i *engine.Instance) error {
			i.Reset()
			_, err := i.PrefillMixed(spans...)
			return err
		})
	}
	given := append([]model.Span(nil), spans...)
	given[at].Embd, given[at].Input = dst, nil
	if len(deep) > 0 {
		given[at].Deep = deep
	}
	run("prompt-over-rows", func(i *engine.Instance) error {
		i.Reset()
		_, err := i.PrefillMixed(given...)
		return err
	})
}
