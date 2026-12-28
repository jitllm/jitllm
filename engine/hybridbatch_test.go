package engine

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestHybridPrefillBatchesOnTheDevice gates the chunked gated delta rule: a
// hybrid with every block placed prefills a prompt longer than one device chunk
// in batched chunks, and every position's final residual is held to the
// row-by-row device path (Config.NoBatch, the single-row oracle) and to the
// host. Every position, because a chunked recurrence that drops the padded
// tail or restarts at a boundary gets row 0 of each chunk right and drifts from
// there.
//
// Fixtures: the three qwen3next shapes (dense, routed mixture, tiled key
// pairing) and Kimi-Linear's (per-channel decay, latent full blocks).
func TestHybridPrefillBatchesOnTheDevice(t *testing.T) {
	const ctx = 1024
	for _, c := range []struct {
		name string
		o    hyOpt
	}{{"dense", hyOpt{ctx: ctx}}, {"moe", hyOpt{moe: true, ctx: ctx}},
		{"tiled", hyOpt{tiled: true, ctx: ctx}}} {
		t.Run(c.name, func(t *testing.T) { m, io := hybridModelOpt(t, c.o); hybridBatchedPrefill(t, m, io...) })
	}
	// Kimi Delta Attention's per-channel decay through a batch, beside latent
	// full blocks whose float absorb banks the batched latent attention reads.
	t.Run("synth-kimilinear", func(t *testing.T) {
		m, err := model.Open(hfContainer(t, "synth-kimilinear"))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		hybridBatchedPrefill(t, m)
	})
	// Real models by name. JITLLM_HYBRID_MODEL is a comma-separated list of containers,
	// JITLLM_HYBRID_DEVICES the device spec for models bigger than one card, and
	// JITLLM_HYBRID_HOST=1 adds the host arm (it needs the whole model in host
	// memory).
	for _, name := range strings.Split(os.Getenv("JITLLM_HYBRID_MODEL"), ",") {
		if name == "" {
			continue
		}
		t.Run(filepath.Base(name), func(t *testing.T) {
			p := testmodels.Path(name)
			if _, err := os.Stat(p); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %v", err)
			}
			m, err := model.Open(p)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			hybridBatchedPrefill(t, m)
		})
	}
}

// hybridBatchBound is what the batched chunk may differ from the row-by-row
// device path by at any position. They differ in the batched matvec twins' and
// tiled attention's reduction order, and in the scan's lane-split dots.
const hybridBatchBound = 1e-2

// hybridArm is one prefill of the prompt and the forced tokens: the final
// residual at every position, the logits after each, and the device's stats.
type hybridArm struct {
	rows   []float32 // [plen][NEmbd]
	logits [][]float32
	st     gpu.Stats
	err    string
}

// hybridBatchedPrefill runs the prompt through the host, the row-by-row
// device path and the batched one, in the forms as shipped and in the float
// forms (Config.ComposedFloat against the CPU's float reference over a float32
// history). As shipped, every arm quantizes its activations to int8 in its own
// reduction order, so each takes its own rounding ties at its own positions:
// one carries a single position's residual far from the other arms and the
// recurrence carries it on to the positions after (the tiled fixture reads
// 2.4e-03 at 490 between the arm that rounded a near-tie at 465 apart and the
// other two: on Metal the batched arm, on CUDA the host; the float forms 4e-11
// at their worst). The shipped forms are held in bulk and loosely at the worst
// position; the float forms, which take no tie, hold every position of a dense
// model to cardFloatBand. The row arm is the independent one: the host's
// prompt runs the batched arm's multi-row scan.
func hybridBatchedPrefill(t *testing.T, m *model.Model, io ...Option) {
	c := m.Cfg
	if !c.Hybrid() {
		t.Fatal("not a hybrid: this gate would prove nothing")
	}
	chunk := device.MaxPrefillChunk
	plen := chunk + 88
	if plen+8 > c.NCtx {
		t.Fatalf("the fixture holds %d positions; the prompt must cross a %d-row chunk", c.NCtx, chunk)
	}
	rnd := rand.New(rand.NewSource(3))
	prompt := make([]int32, plen)
	for i := range prompt {
		prompt[i] = int32(2 + rnd.Intn(min(c.NVocab, 4000)-2))
	}
	forced := []int32{5, 9, 3, 7}

	volta := os.Getenv("JITLLM_HYBRID_VOLTA") != ""
	// A named result: the Stats are read in a defer, after an unnamed one
	// would already have been copied out.
	run := func(dev, noBatch, float bool) (a hybridArm) {
		a.rows = make([]float32, plen*c.NEmbd)
		opts := io
		if float {
			opts = append(slices.Clone(io), WithKVF16(false), withCPUFloat())
		}
		st := testInstance(t, m, plen+len(forced)+1, opts...)
		defer st.Close()
		if dev {
			spec := testdevices.One("gpu:0")
			g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff),
				gpu.WithPoisonScratch(true),
				gpu.WithConfig(func(cf *gpu.Config) {
					cf.NoBatch = noBatch
					cf.ComposedFloat = float
					// The matrix unit's forms (off here) read binary16
					// activations where every other path reads int8, which
					// alone moves a residual far more than the recurrence
					// under test. JITLLM_HYBRID_VOLTA=1 runs the shipping
					// path, held to the bulk and logit bounds only.
					cf.NoMMA = float || !volta
				}))
			if err != nil || g == nil {
				noDevice(t, "device", err)
			}
			defer g.Close()
			st.SetDeviceLayers(g, c.NLayer)
			if st.GPULayers() != c.NLayer {
				t.Fatalf("the device took %d of %d blocks (%s) -- this gate needs every one",
					st.GPULayers(), c.NLayer, g.Err())
			}
			defer func() { a.st, a.err = g.Stats(), g.Err() }()
		}
		st.rowTap = func(base int, rows []float32) { copy(a.rows[base*c.NEmbd:], rows) }
		lg, err := st.Prefill(prompt)
		if err != nil {
			t.Fatalf("prefill (device %v, rows %v, float %v): %v", dev, noBatch, float, err)
		}
		a.logits = append(a.logits, append([]float32(nil), lg...))
		for _, id := range forced {
			lg, err := st.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			a.logits = append(a.logits, append([]float32(nil), lg...))
		}
		if d := st.DeviceDemotions(); d != 0 {
			t.Fatalf("the device demoted %d time(s)", d)
		}
		return a
	}
	withHost := m.Cfg.NEmbd <= 64 || os.Getenv("JITLLM_HYBRID_HOST") != ""
	nmse := func(got, want []float32) float64 {
		var num, den float64
		for i := range want {
			if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
				return math.Inf(1)
			}
			d := float64(got[i] - want[i])
			num += d * d
			den += float64(want[i]) * float64(want[i])
		}
		return num / den
	}
	// series is the residual NMSE between a and b at every position.
	series := func(a, b hybridArm) []float64 {
		es := make([]float64, plen)
		for p := range es {
			es[p] = nmse(a.rows[p*c.NEmbd:(p+1)*c.NEmbd], b.rows[p*c.NEmbd:(p+1)*c.NEmbd])
		}
		return es
	}
	worst := func(es []float64) (float64, int) {
		w, at := 0.0, -1
		for p, e := range es {
			if e > w || math.IsInf(e, 0) {
				w, at = e, p
			}
		}
		return w, at
	}
	quantile := func(es []float64, q float64) float64 {
		s := slices.Clone(es)
		sort.Float64s(s)
		return s[int(q*float64(len(s)-1))]
	}
	logitSeries := func(a, b hybridArm) []float64 {
		es := make([]float64, len(a.logits))
		for i := range es {
			es[i] = nmse(a.logits[i], b.logits[i])
		}
		return es
	}

	form := func(float bool) (br []float64) {
		name := "as shipped"
		if float {
			name = "float"
		}
		var host hybridArm
		if withHost {
			host = run(false, false, float)
		}
		rows := run(true, true, float)
		bat := run(true, false, float)
		// The arms are the composer's prompt part at two widths: a chunk of
		// one row at a time, and the prompt's rows batched in fewer chunks.
		rp, _ := rows.st.ServedPart(device.ComposedPrompt)
		bp, _ := bat.st.ServedPart(device.ComposedPrompt)
		if bp == 0 || bp >= rp {
			t.Fatalf("%s: composed prompt steps: %d one row at a time, %d batched -- the arms are not the two widths (%s)",
				name, rp, bp, bat.err)
		}
		br = series(bat, rows)
		wr, wrAt := worst(br)
		p90 := quantile(br, 0.9)
		t.Logf("%s, %d positions: residual NMSE batched/rows p50 %.3e p90 %.3e worst %.3e at %d",
			name, plen, quantile(br, 0.5), p90, wr, wrAt)
		lg := logitSeries(bat, rows)
		t.Logf("%s, logits after the prompt and %d forced tokens, batched/rows: %.2e", name, len(forced), lg)
		var bh, rh []float64
		if withHost {
			bh, rh = series(bat, host), series(rows, host)
			wh, whAt := worst(bh)
			wo, woAt := worst(rh)
			t.Logf("%s: residual NMSE batched/host worst %.3e at %d, rows/host worst %.3e at %d; logits batched/host %.2e, rows/host %.2e",
				name, wh, whAt, wo, woAt, logitSeries(bat, host), logitSeries(rows, host))
		}
		if !float {
			// The bulk is bound, and the worst position looser: a rounding
			// tie, or a real mixture's routing tie, carries one position
			// and the recurrence after it. A recurrence restarted at the
			// chunk boundary reads 0.81 to 2.3 there on the fixtures, and
			// a value head paired with the wrong key head is past the
			// bound at its 90th percentile.
			if !(p90 <= hybridBatchBound) || (!volta && !(wr <= 10*hybridBatchBound)) {
				t.Errorf("as shipped: residual NMSE between the batched chunk and row-by-row device prefill: "+
					"p90 %.3e, worst %.3e at position %d", p90, wr, wrAt)
			}
			if w := slices.Max(lg); !(w <= hybridBatchBound) {
				t.Errorf("as shipped: logit NMSE %.3e between the batched and row-by-row arms", w)
			}
			return br
		}
		// The float forms take no rounding tie, so a dense model is held at
		// every position and every logit, against the row path and the
		// host alike. A mixture can still cross a routing tie in f32 and is
		// held in bulk, as shipped is.
		type pair struct {
			name   string
			es, lg []float64
		}
		pairs := []pair{{"batched/rows", br, lg}}
		if withHost {
			pairs = append(pairs, pair{"batched/host", bh, logitSeries(bat, host)},
				pair{"rows/host", rh, logitSeries(rows, host)})
		}
		for _, pr := range pairs {
			w, at := worst(pr.es)
			if c.NExpert <= 1 {
				if !(w < cardFloatBand) {
					t.Errorf("float: residual NMSE %s %.3e at position %d (bound %.0e at every position)", pr.name, w, at, cardFloatBand)
				}
				if l := slices.Max(pr.lg); !(l < cardFloatBand) {
					t.Errorf("float: logit NMSE %s %.3e (bound %.0e)", pr.name, l, cardFloatBand)
				}
				continue
			}
			if q := quantile(pr.es, 0.9); !(q < cardFloatBand) || !(w <= 10*hybridBatchBound) {
				t.Errorf("float: residual NMSE %s p90 %.3e, worst %.3e at position %d", pr.name, q, w, at)
			}
		}
		return br
	}
	shipped := form(false)
	float := form(true)
	// The float forms must read below the shipped ones where those read past
	// the float band: the device ran float activations.
	if w := slices.Max(shipped); !volta && w > cardFloatBand && !(slices.Max(float) < w) {
		t.Errorf("the float forms read %.3e batched/rows, the shipped ones %.3e: the device did not run float activations",
			slices.Max(float), w)
	}
}
