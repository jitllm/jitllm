package engine

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// kimodoMotion is the one Kimodo container: the encoder, with the
// SOMA denoiser as its tower.
func kimodoMotion(t *testing.T) string {
	return kimodoContainer(t, "kimodo-soma-test", "Kimodo-SOMA-RP-v1")
}

// TestKimodoMotionLowers opens the Kimodo container: its motion denoiser
// lowers into a step's graphs -- an entry over the windows of the longest
// motion's rows, one block for each layer of both stages, a head of a row
// per window row -- and a readout of a row per frame, each verified
// against the tensors it binds; the denoiser's blocks are tower blocks
// after the text's.
func TestKimodoMotionLowers(t *testing.T) {
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	mo, mg := m.Container.Vision().Motion, rowsGraphs(m)
	if mo == nil || mg == nil {
		t.Fatalf("the container's motion denoiser %v lowered to %v", mo != nil, mg != nil)
	}
	rows := int(mo.Windows * (mo.TextRows + 2 + mo.MaxFrames))
	if len(mg.Blocks) != mo.MotionBlocks() || mg.Rows != rows || mg.Head == nil || mg.Classes[model.MotionReadout].Entry[0] == nil {
		t.Fatalf("%d blocks of %d over %d rows (want %d), head %v, readout %v",
			len(mg.Blocks), mo.MotionBlocks(), mg.Rows, rows, mg.Head != nil, mg.Classes[model.MotionReadout].Entry[0] != nil)
	}
	if got := len(m.Layers) - m.SegmentBase(); got != mo.MotionBlocks() {
		t.Fatalf("%d tower layers after the text's, want %d", got, mo.MotionBlocks())
	}
	out := mg.Classes[model.MotionReadout].Entry[0].Values[mg.Classes[model.MotionReadout].Entry[0].Out[0]]
	if want := int(3 + 2 + 4 + 21*mo.Joints + 3); out.Width != want || out.Rows != int(mo.MaxFrames) {
		t.Fatalf("the readout writes %d rows of %d, want %d of %d", out.Rows, out.Width, mo.MaxFrames, want)
	}
}

// kimodoMotionCase is one motion of the denoiser's golden
// (scripts/kimodo/motiongold.py): its request, its text feature, the
// schedule's timesteps, the x after each step (where Xs is set) and after
// the last, each branch's root prediction at the first step (text,
// constraint, unconditioned), and the decoded arrays of the last x.
type kimodoMotionCase struct {
	Name      string               `json:"name"`
	Text      string               `json:"text"`
	Frames    int                  `json:"frames"`
	Steps     int                  `json:"steps"`
	Heading   float32              `json:"heading"`
	CFG       []float32            `json:"cfg"`
	Feat      []float32            `json:"feat"`
	Noise     []float32            `json:"noise"`
	Timesteps []int                `json:"timesteps"`
	X         []float32            `json:"x"`
	Xs        [][]float32          `json:"xs"`
	RootPred  []float32            `json:"root_pred"`
	Out       map[string][]float32 `json:"out"`
}

// kimodoMotionGolden is the denoiser's golden, its cases by name.
func kimodoMotionGolden(t *testing.T) map[string]*kimodoMotionCase {
	gp := testmodels.Path("kimodo/goldens/motion.json")
	b, err := os.ReadFile(gp)
	if err != nil {
		testmodels.Missing(t, "GOLDEN MISSING: %v -- run scripts/kimodo/motiongold.py (RULE 11)", err)
	}
	var g struct {
		Cases []*kimodoMotionCase `json:"cases"`
	}
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	cs := map[string]*kimodoMotionCase{}
	for _, c := range g.Cases {
		cs[c.Name] = c
	}
	return cs
}

// motionOutputs is each decoded array of the golden by the readout's
// output it is.
func motionOutputs() map[string]jlm.MotionOutput {
	return map[string]jlm.MotionOutput{"smooth_root_pos": jlm.MotionSmoothRoot, "global_root_heading": jlm.MotionHeading,
		"foot_contacts": jlm.MotionFootContacts, "global_rot_mats": jlm.MotionGlobalRots, "local_rot_mats": jlm.MotionLocalRots,
		"posed_joints": jlm.MotionPosedJoints, "root_positions": jlm.MotionRootPosition}
}

func motionNMSE(got, want []float32) float64 {
	var d, n float64
	for i := range want {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			return math.Inf(1)
		}
		e := float64(got[i]) - float64(want[i])
		d, n = d+e*e, n+float64(want[i])*float64(want[i])
	}
	return d / n
}

// runKimodoMotion is one generation of c on s from the golden's noise, its
// text feature the golden's (not the encoder's), guided by cfg (nil: c's),
// each window when every is set: after each step, step k of them, check
// sees x. The readout's rows are a copy.
func runKimodoMotion(t *testing.T, s *Instance, c *kimodoMotionCase, every bool, cfg []float32, check func(k int, x []float32)) MotionRows {
	t.Helper()
	if cfg == nil {
		cfg = c.CFG
	}
	return runKimodoMotionOf(t, s, c, MotionRequest{Frames: c.Frames, Steps: c.Steps, CFG: cfg, Heading: c.Heading, Noise: c.Noise, EveryWindow: every}, check)
}

// runKimodoMotionOf is runKimodoMotion of req, its text feature c's.
func runKimodoMotionOf(t *testing.T, s *Instance, c *kimodoMotionCase, req MotionRequest, check func(k int, x []float32)) MotionRows {
	t.Helper()
	if _, err := s.motionBegin(&req); err != nil {
		t.Fatal(err)
	}
	mr := runOf(s, model.InputRows).steps
	at := int(mr.mo.MaxFrames * mr.mo.Dim)
	copy(mr.in[at:at+int(mr.mo.TextWidth)], c.Feat)
	for i, ts := range c.Timesteps {
		if got := mr.timestep(i); got != ts {
			t.Fatalf("%s: step %d takes the schedule's timestep %d, the publisher's %d", c.Name, i, got, ts)
		}
	}
	defer s.fr.Enter()()
	for i := c.Steps - 1; i >= 0; i-- {
		if err := runOf(s, model.InputRows).steps.step(i); err != nil {
			t.Fatal(err)
		}
		if check != nil {
			check(c.Steps-1-i, mr.in[:c.Frames*int(mr.mo.Dim)])
		}
	}
	r, err := runOf(s, model.InputRows).steps.readout()
	if err != nil {
		t.Fatal(err)
	}
	r.Rows = slices.Clone(r.Rows)
	return r
}

// motionRootStage is each window's root prediction at c's first step (the
// root stage's output, before its stats): the entry and the root stage's
// blocks run on the CPU device over the step input motionBegin wrote.
func motionRootStage(t *testing.T, s *Instance, c *kimodoMotionCase) [][]float32 {
	t.Helper()
	mr := runOf(s, model.InputRows).steps
	tr, tg := mr.tr, rowsGraphs(s.m)
	mr.stepWords(c.Steps - 1)
	defer s.fr.Enter()()
	ch := tr.parts.(nn.TowerChain)
	cl := tg.Classes[0]
	tr.posTab[0] = uint32(mr.live)
	e := cl.Entry[0]
	o := e.Values[e.Out[0]]
	cur := tr.act[0][:o.Rows*o.Width]
	if err := tr.entry(nil, 0, 0, mr.words, cl.Rows, cur); err != nil {
		t.Fatal(err)
	}
	nl := int(mr.mo.NLayer)
	width := 0
	for b := 0; b <= nl; b++ {
		g := tg.Blocks[b]
		o := g.Values[g.Out[0]]
		out := tr.act[(b+1)%2][:o.Rows*o.Width]
		w, err := tr.lease.Ensure(tr.base + b)
		if err != nil {
			t.Fatal(err)
		}
		if err := ch.ChainBlock(b, tr.base+b, w, tr.req, tr.posTab, cur, out); err != nil {
			t.Fatal(err)
		}
		cur, width = out, o.Width
	}
	R, E, RD := int(mr.mo.TextRows)+2+c.Frames, int(mr.mo.NEmbd), int(mr.mo.RootDim)
	var wins [][]float32
	for w := range mr.windows {
		var p []float32
		for f := range c.Frames {
			at := (w*R+int(mr.mo.TextRows)+2+f)*width + E
			p = append(p, cur[at:at+RD]...)
		}
		wins = append(wins, p)
	}
	return wins
}

// motionAgainst holds a motion's readout to the golden's decoded arrays:
// each within bound NMSE, the foot contacts exactly; it returns the worst.
func motionAgainst(t *testing.T, what string, r MotionRows, c *kimodoMotionCase, bound float64) float64 {
	t.Helper()
	worst := 0.0
	for name, o := range motionOutputs() {
		want := c.Out[name]
		var got []float32
		for f := range r.Frames {
			got = append(got, r.Of(o, f)...)
		}
		if len(got) != len(want) {
			t.Fatalf("%s: %s is %d values, the publisher's %d", what, name, len(got), len(want))
		}
		if o == jlm.MotionFootContacts {
			if !slices.Equal(got, want) {
				t.Errorf("%s: the foot contacts %v, the publisher's %v", what, got, want)
			}
			continue
		}
		e := motionNMSE(got, want)
		worst = max(worst, e)
		if !(e <= bound) {
			t.Errorf("%s: %s at NMSE %.3e from the publisher's (bound %.0e)", what, name, e, bound)
			w := len(want) / r.Frames
			col := make([]float64, w)
			for i := range want {
				col[i%w] = max(col[i%w], math.Abs(float64(got[i]-want[i])))
			}
			t.Logf("%s: %s the first values a frame off by %.3e at worst", what, name, col[:min(3, w)])
			for range 6 {
				at := 0
				for c := range col {
					if col[c] > col[at] {
						at = c
					}
				}
				var fs []float32
				for f := range r.Frames {
					fs = append(fs, got[f*w+at]-want[f*w+at])
				}
				t.Logf("%s: %s value %d, each frame off by %v", what, name, at, fs)
				t.Logf("%s: %s value %d of %d a frame off by %.3e at worst", what, name, at, w, col[at])
				col[at] = -1
			}
		}
	}
	return worst
}

// kimodoMotionBound is the NMSE a step's x and the decoded arrays are held
// to against the publisher's f32 run, both in f32 from one noise and one
// text feature.
const kimodoMotionBound = 1e-6

// TestKimodoMotionMatchesThePublisher runs each golden motion on the CPU
// device in both forms of a step (the longest, 300 frames over 100 steps, in
// the first) -- the constraint branch in a window of its own and folded into
// the unconditioned one, which with no constraint is the same branch --
// from the golden's noise and text feature, and holds the schedule's
// timesteps to the publisher's exactly; each branch's root prediction at
// the first step, the x after every step and the decoded arrays to the
// publisher's within kimodoMotionBound. One motion runs from its text
// through the container's encoder (GenerateMotion), the band the encoder's
// feature moves it by reported and held. The violation: the
// guidance weights swapped, the motion is not the publisher's.
func TestKimodoMotionMatchesThePublisher(t *testing.T) {
	cs := kimodoMotionGolden(t)
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	s := testInstance(t, m, 256)
	defer s.Close()
	mo := m.Container.Vision().Motion
	for _, name := range []string{"walk", "two", "empty", "long"} {
		c := cs[name]
		if c == nil {
			t.Fatalf("the golden has no case %q", name)
		}
		forms := []bool{false}
		if c.Xs != nil {
			forms = append(forms, true)
		}
		for _, every := range forms {
			what := c.Name
			if every {
				what += "/every-window"
			}
			worst := 0.0
			r := runKimodoMotion(t, s, c, every, nil, func(k int, x []float32) {
				if k < len(c.Xs) {
					e := motionNMSE(x, c.Xs[k])
					worst = max(worst, e)
					if !(e <= kimodoMotionBound) {
						t.Fatalf("%s: x after step %d at NMSE %.3e from the publisher's", what, k, e)
					}
				}
			})
			ex := motionNMSE(runOf(s, model.InputRows).steps.in[:len(c.X)], c.X)
			if !(ex <= kimodoMotionBound) {
				t.Fatalf("%s: the last x at NMSE %.3e from the publisher's", what, ex)
			}
			eo := motionAgainst(t, what, r, c, kimodoMotionBound)
			t.Logf("%s: %d frames, %d steps, %d windows: x NMSE worst %.3e over its steps, last %.3e; decoded worst %.3e",
				what, c.Frames, c.Steps, runOf(s, model.InputRows).steps.windows, worst, ex, eo)
		}
		if c.RootPred == nil {
			continue
		}
		for _, every := range []bool{false, true} {
			req := MotionRequest{Frames: c.Frames, Steps: c.Steps, CFG: c.CFG, Heading: c.Heading, Noise: c.Noise, EveryWindow: every}
			if _, err := s.motionBegin(&req); err != nil {
				t.Fatal(err)
			}
			copy(runOf(s, model.InputRows).steps.in[int(mo.MaxFrames*mo.Dim):], c.Feat)
			wins := motionRootStage(t, s, c)
			n := c.Frames * int(mo.RootDim)
			branch := []int{0, 2}
			if every {
				branch = []int{0, 1, 2}
			}
			for w, b := range branch {
				e := motionNMSE(wins[w], c.RootPred[b*n:(b+1)*n])
				t.Logf("%s: window %d's root prediction at the first step: NMSE %.3e from branch %d's", c.Name, w, e, b)
				if !(e <= kimodoMotionBound) {
					t.Errorf("%s: window %d's root prediction at NMSE %.3e from the publisher's branch %d", c.Name, w, e, b)
				}
			}
		}
	}
	c := cs["two"]
	swapped := runKimodoMotion(t, s, c, false, []float32{c.CFG[1], c.CFG[0]}, nil)
	if e := motionNMSE(swapped.Rows, runKimodoMotion(t, s, c, false, nil, nil).Rows); !(e > 1e-3) {
		t.Fatalf("VIOLATION: the guidance weights swapped move the motion by NMSE %.3e only", e)
	}
	c = cs["walk"]
	got, err := s.GenerateMotion(MotionRequest{Text: c.Text, Frames: c.Frames, Steps: c.Steps, CFG: c.CFG, Heading: c.Heading, Noise: c.Noise})
	if err != nil {
		t.Fatal(err)
	}
	ex := motionNMSE(runOf(s, model.InputRows).steps.in[:len(c.X)], c.X)
	eo := motionAgainst(t, "walk from its text", got, c, 1e-3)
	t.Logf("walk from its text through the encoder: the last x at NMSE %.3e, decoded worst %.3e", ex, eo)
	if !(ex <= 1e-3) {
		t.Fatalf("walk from its text: the last x at NMSE %.3e from the publisher's", ex)
	}
}

// TestKimodoPromptMatchesThePublisher renders each golden text through the
// container's prompt template, as GenerateMotion does, and holds the text
// to the publisher's sanitize_texts and its ids to the ones the publisher's
// encoder tokenizes it to (scripts/kimodo/promptgold.py). The violation:
// the texts as given, which the golden's rules change, are not the
// publisher's ids.
func TestKimodoPromptMatchesThePublisher(t *testing.T) {
	b, err := os.ReadFile(testmodels.Path("kimodo/goldens/prompt.json"))
	if err != nil {
		testmodels.Missing(t, "GOLDEN MISSING: %v -- run scripts/kimodo/promptgold.py (RULE 11)", err)
	}
	var g struct {
		Prompts []struct {
			Text      string  `json:"text"`
			Sanitized string  `json:"sanitized"`
			IDs       []int32 `json:"ids"`
		} `json:"prompts"`
	}
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	s := testInstance(t, m, 256)
	defer s.Close()
	if err := readyOf(s, model.InputRows); err != nil {
		t.Fatal(err)
	}
	changed, differ := 0, 0
	for _, c := range g.Prompts {
		got, err := runOf(s, model.InputRows).steps.promptOf(c.Text)
		if err != nil {
			t.Fatal(err)
		}
		if got != c.Sanitized {
			t.Errorf("%q reads as %q, the publisher's %q", c.Text, got, c.Sanitized)
			continue
		}
		if ids := m.EmbedIDs(got); !slices.Equal(ids, c.IDs) {
			t.Errorf("%q: ids %v, the publisher's %v", c.Text, ids, c.IDs)
		}
		if c.Text != c.Sanitized {
			changed++
			if !slices.Equal(m.EmbedIDs(c.Text), c.IDs) {
				differ++
			}
		}
	}
	t.Logf("%d texts, %d of them changed by the rules, %d of those to other ids", len(g.Prompts), changed, differ)
	if differ < 10 {
		t.Fatalf("VIOLATION: only %d texts as given tokenize to other ids than the publisher's", differ)
	}
}

// TestKimodoMotionRunsOnTheCard places the denoiser's blocks on each device,
// every block and the first half of them (PlaceMotionChain), and holds a
// motion's last x and decoded arrays to the publisher's within three times
// the CPU device's distance from them, or 1e-5, in both forms of a step;
// with every block placed it moves them to the CPU device halfway through a
// motion (the relocation principle), its answer within the same band;
// placed back on the CPU device, a motion is the CPU device's bit for bit.
// With every block placed the longest motion runs too, its request words
// three a live row, more than the form's rows, its last x held to the
// publisher's within kimodoMotionBound. No part forms at a step.
func TestKimodoMotionRunsOnTheCard(t *testing.T) {
	cs := kimodoMotionGolden(t)
	c, long := cs["walk"], cs["long"]
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	host := testInstance(t, m, 256)
	want := runKimodoMotion(t, host, c, false, nil, nil)
	bound := max(1e-5, 3*motionNMSE(runOf(host, model.InputRows).steps.in[:len(c.X)], c.X))
	host.Close()
	nb := len(rowsGraphs(m).Blocks)
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			gd, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || gd == nil {
				noDevice(t, dev, err)
			}
			defer gd.Close()
			for _, blocks := range []int{nb, nb / 2} {
				s := testInstance(t, m, 256)
				if err := s.PlaceMotionChain(gd, blocks); err != nil {
					s.Close()
					t.Fatalf("%d of %d blocks on %s: %v (%s)", blocks, nb, dev, err, gd.Err())
				}
				formed := gd.Stats().UnformedAtStep
				if blocks == nb {
					runKimodoMotion(t, s, long, false, nil, nil)
					el := motionNMSE(runOf(s, model.InputRows).steps.in[:len(long.X)], long.X)
					t.Logf("%s: the longest motion, %d frames over %d steps: the last x at NMSE %.3e", dev, long.Frames, long.Steps, el)
					if !(el <= kimodoMotionBound) {
						t.Fatalf("%s: the longest motion's last x at NMSE %.3e from the publisher's (bound %.0e)", dev, el, kimodoMotionBound)
					}
				}
				for _, every := range []bool{false, true} {
					r := runKimodoMotion(t, s, c, every, nil, nil)
					ex := motionNMSE(runOf(s, model.InputRows).steps.in[:len(c.X)], c.X)
					eo := motionAgainst(t, dev, r, c, bound)
					t.Logf("%s: %d of %d blocks, %d windows: the last x at NMSE %.3e, decoded worst %.3e (bound %.1e)",
						dev, blocks, nb, runOf(s, model.InputRows).steps.windows, ex, eo, bound)
					if !(ex <= bound) {
						t.Fatalf("%s: %d of %d blocks: the last x at NMSE %.3e from the publisher's (bound %.1e)", dev, blocks, nb, ex, bound)
					}
				}
				if blocks == nb {
					half := c.Steps / 2
					moved := false
					runKimodoMotion(t, s, c, false, nil, func(k int, x []float32) {
						if k == half {
							moved = true
							if err := s.PlaceMotionChain(gd, 0); err != nil {
								t.Fatal(err)
							}
						}
					})
					ex := motionNMSE(runOf(s, model.InputRows).steps.in[:len(c.X)], c.X)
					t.Logf("%s: moved to the CPU device after step %d of %d: the last x at NMSE %.3e", dev, half, c.Steps, ex)
					if !moved || !(ex <= bound) {
						t.Fatalf("%s: moved to the CPU device mid-motion (%v): the last x at NMSE %.3e (bound %.1e)", dev, moved, ex, bound)
					}
				}
				if st := gd.Stats(); st.UnformedAtStep != formed {
					t.Fatalf("%d of the denoiser's parts formed at a step on %s, not at the placement", st.UnformedAtStep-formed, dev)
				}
				if err := s.PlaceMotionChain(gd, 0); err != nil {
					s.Close()
					t.Fatal(err)
				}
				back := runKimodoMotion(t, s, c, false, nil, nil)
				s.Close()
				sameWords(t, "placed back on the CPU device", back.Rows, want.Rows)
			}
		})
	}
}

// TestKimodoMotionPages is the paging principle for the denoiser: a motion
// made twice under a page budget of its largest block's page -- each block
// evicting the one before it -- is the resident denoiser's bit for bit, and
// the second read the denoiser's pages again where the resident one read
// none. The violation: a resident block's page overwritten, the motion is
// another.
func TestKimodoMotionPages(t *testing.T) {
	c := kimodoMotionGolden(t)["walk"]
	path := kimodoMotion(t)
	run := func(budget uint64, spoil bool) (first, second []float32, read int64) {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		var opts []Option
		if budget > 0 {
			opts = append(opts, WithPageBudget(sched.Bytes(budget)))
		}
		s := testInstance(t, m, 64, opts...)
		defer s.Close()
		first = runKimodoMotion(t, s, c, false, nil, nil).Rows
		if spoil {
			l := &m.Layers[m.SegmentBase()]
			qs, _, _ := s.fr.Span(l.Mats[0].T.E)
			if len(qs) == 0 {
				t.Fatal("the denoiser's first block is not resident after a motion")
			}
			for i := range qs {
				qs[i] ^= 0x5a
			}
		}
		_, in0, _ := m.PageStats(s.fr)
		second = runKimodoMotion(t, s, c, false, nil, nil).Rows
		_, in1, _ := m.PageStats(s.fr)
		return first, second, in1 - in0
	}
	want, again, read := run(0, false)
	if read != 0 {
		t.Fatalf("the resident denoiser read %d pages on its second motion", read)
	}
	sameWords(t, "the resident denoiser's second motion", again, want)
	if _, spoilt, _ := run(0, true); slices.Equal(spoilt, want) {
		t.Fatal("VIOLATION: a resident block's page overwritten makes the same motion: the motion is not read from the pages")
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	page := uint64(0)
	for li := m.SegmentBase(); li < len(m.Layers); li++ {
		page = max(page, m.Container.PageBytes(li))
	}
	m.Close()
	got, got2, read := run(page, false)
	sameWords(t, "under one page", got, want)
	sameWords(t, "under one page, again", got2, want)
	if read == 0 {
		t.Fatalf("under a budget of one page (%d bytes) the second motion read no page: the arm proved nothing", page)
	}
	t.Logf("the motion bit for bit under one page of %d bytes, %d pages read again; a spoilt resident page moves it", page, read)
}

// TestKimodoMotionStepDoesNotAllocate is the allocation principle for the
// denoiser: a warm step -- the entry, every block and the head -- and the
// readout make no engine heap allocation. The counter sees the text's
// tokenization at the motion's start.
func TestKimodoMotionStepDoesNotAllocate(t *testing.T) {
	c := kimodoMotionGolden(t)["walk"]
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	s := testInstance(t, m, 256)
	defer s.Close()
	runKimodoMotion(t, s, c, false, nil, nil)
	req := MotionRequest{Text: c.Text, Frames: c.Frames, Steps: c.Steps, Noise: c.Noise}
	begin := countAllocs(func() {
		if _, err := s.motionBegin(&req); err != nil {
			t.Fatal(err)
		}
	})
	if begin.engine == 0 {
		t.Fatal("VIOLATION: the motion's start, which tokenizes its text, counted no allocation")
	}
	defer s.fr.Enter()()
	step := func() {
		if err := runOf(s, model.InputRows).steps.step(c.Steps - 1); err != nil {
			t.Fatal(err)
		}
		if _, err := runOf(s, model.InputRows).steps.readout(); err != nil {
			t.Fatal(err)
		}
	}
	step()
	warm := countAllocs(step)
	if warm.engine != 0 {
		t.Fatalf("a warm step made %d engine allocations:\n%s", warm.engine, warm.where)
	}
	t.Logf("the start %d engine allocations, a warm step and readout %d (%d in the runtime's caches)", begin.engine, warm.engine, warm.caches)
}

// TestKimodoMotionDrawsItsNoise is the sampler's start drawn in the engine:
// the container states its noise (jlm.Motion.Noise, a graph.OpGaussian),
// and a motion given none starts from the frames of it its seed draws --
// within oracle.GaussianBand of the definition (oracle.Gaussian), the
// first frames of the longest motion's draw bit for bit, the frames past
// the motion zero -- and is the motion those numbers given as the caller's
// noise make, bit for bit; the motion from the definition's noise sits
// within kimodoMotionBound of it, its x compared after every step. The
// violation: the seed one more, the start and the motion are others.
func TestKimodoMotionDrawsItsNoise(t *testing.T) {
	c := kimodoMotionGolden(t)["walk"]
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if len(rowsGraphs(m).Classes) <= model.MotionNoise {
		t.Fatal("the container states no noise for a motion")
	}
	s := testInstance(t, m, 256)
	defer s.Close()
	mo := m.Container.Vision().Motion
	F, D := int(mo.MaxFrames), int(mo.Dim)
	const seed = 1234
	drawn := func(frames int, seed uint32) []float32 {
		req := MotionRequest{Frames: frames, Steps: 1, Seed: seed}
		if _, err := s.motionBegin(&req); err != nil {
			t.Fatal(err)
		}
		return slices.Clone(runOf(s, model.InputRows).steps.in[:F*D])
	}
	long, short := drawn(F, seed), drawn(c.Frames, seed)
	sameWords(t, "a short motion's start against the longest's first frames", short[:c.Frames*D], long[:c.Frames*D])
	if slices.ContainsFunc(short[c.Frames*D:], func(v float32) bool { return v != 0 }) {
		t.Fatal("a short motion's start holds noise past its frames")
	}
	worst := 0.0
	want := oracle.Gaussian(seed, 0, F*D, 10)
	for i, v := range long {
		e := math.Abs(float64(v) - want[i])
		if !(e <= oracle.GaussianBand) {
			t.Fatalf("the start's element %d is %v, its definition %v (band %.0e)", i, v, want[i], oracle.GaussianBand)
		}
		worst = max(worst, e)
	}
	given := MotionRequest{Frames: c.Frames, Steps: c.Steps, CFG: c.CFG, Heading: c.Heading}
	given.Seed = seed
	var xs [][]float32
	got := runKimodoMotionOf(t, s, c, given, func(_ int, x []float32) { xs = append(xs, slices.Clone(x)) })
	given.Noise = short[:c.Frames*D]
	sameWords(t, "the drawn start against the same numbers given", runKimodoMotionOf(t, s, c, given, nil).Rows, got.Rows)
	def := make([]float32, c.Frames*D)
	for i := range def {
		def[i] = float32(want[i])
	}
	given.Noise = def
	k, xw := 0, 0.0
	runKimodoMotionOf(t, s, c, given, func(_ int, x []float32) {
		e := motionNMSE(x, xs[k])
		xw = max(xw, e)
		if !(e <= kimodoMotionBound) {
			t.Fatalf("the definition's start: x after step %d at NMSE %.3e from the drawn start's", k, e)
		}
		k++
	})
	given.Noise, given.Seed = nil, seed+1
	other := runKimodoMotionOf(t, s, c, given, nil)
	if e := motionNMSE(drawn(c.Frames, seed+1)[:c.Frames*D], short[:c.Frames*D]); !(e > 0.5) {
		t.Fatalf("VIOLATION: the seed one more draws a start at NMSE %.3e from this one's", e)
	}
	if e := motionNMSE(other.Rows, got.Rows); !(e > 1e-4) {
		t.Fatalf("VIOLATION: the seed one more makes a motion at NMSE %.3e from this one's", e)
	}
	t.Logf("the start within %.2e of its definition (band %.0e); the motion from the definition's start within NMSE %.3e over its %d steps",
		worst, oracle.GaussianBand, xw, k)
}

// motionPlace is where TestKimodoMotionRelocates puts the denoiser's
// blocks: the first n on dev, the rest on the CPU device (n 0: every one).
type motionPlace struct {
	name string
	dev  *gpu.GPU
	n    int
}

// TestKimodoMotionRelocates is the relocation principle for a motion in
// flight (modelled on TestLayerRelocatesToAnotherDevice): at step k of N the
// denoiser's blocks move -- from the CPU device to a card, from a card back
// to it, from one card to another, and from half of them on one card to
// every one on another -- and the motion's x after every step is the
// unmoved CPU device's trajectory: bit for bit before the move where the
// blocks start on the CPU device, within the band of TestKimodoMotionRunsOnTheCard
// (three times the CPU device's distance from the publisher, or 1e-5) at
// every step after it, its decoded arrays the publisher's within it. The
// request's state (its frames, its text feature, its guidance and its
// counter) is the session's, held where the CPU device reads it, so a move
// carries it by construction; the gate holds that it did. A card the blocks
// leave holds the bytes it held before they came, which placing them
// raised, and every card the bytes it held before the instance did. The
// violation: the motion's frames lost at the move (its start drawn again),
// the trajectory leaves the band.
func TestKimodoMotionRelocates(t *testing.T) {
	c := kimodoMotionGolden(t)["walk"]
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	host := testInstance(t, m, 256)
	var want [][]float32
	runKimodoMotion(t, host, c, false, nil, func(_ int, x []float32) { want = append(want, slices.Clone(x)) })
	bound := max(1e-5, 3*motionNMSE(want[len(want)-1], c.X))
	host.Close()
	nb := len(rowsGraphs(m).Blocks)
	var cards []motionPlace
	for _, dev := range stepDevices() {
		gd, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || gd == nil {
			continue
		}
		defer gd.Close()
		cards = append(cards, motionPlace{name: dev, dev: gd, n: nb})
	}
	if len(cards) == 0 {
		noDevice(t, "a card", nil)
	}
	cpu := motionPlace{name: "cpu"}
	half := cards[0]
	half.n = nb / 2
	arms := [][2]motionPlace{{cpu, cards[0]}, {cards[0], cpu}, {half, cpu}}
	if len(cards) > 1 {
		arms = append(arms, [2]motionPlace{cards[0], cards[1]}, [2]motionPlace{half, cards[1]}, [2]motionPlace{cards[1], cards[0]})
	} else if testdevices.Selected() {
		t.Fatalf("one card opens of %v: the card-to-card arms need two (name two cards in %s)", stepDevices(), testdevices.Var)
	} else {
		t.Logf("one card here: the card-to-card arms are the two-card hosts'")
	}
	k := c.Steps / 2
	put := func(s *Instance, p motionPlace) {
		t.Helper()
		dev := cards[0].dev
		if p.dev != nil {
			dev = p.dev
		}
		if err := s.PlaceMotionChain(dev, p.n); err != nil {
			t.Fatalf("%d of %d blocks on %s: %v", p.n, nb, p.name, err)
		}
	}
	for _, a := range arms {
		what := a[0].name + fmt.Sprintf("(%d)", a[0].n) + " to " + a[1].name + fmt.Sprintf("(%d)", a[1].n)
		var before uint64
		if a[0].dev != nil {
			before = a[0].dev.Bytes()
		}
		start := make([]uint64, len(cards))
		for i, cd := range cards {
			start[i] = cd.dev.Bytes()
		}
		s := testInstance(t, m, 256)
		put(s, a[0])
		if a[0].dev != nil && a[0].dev.Bytes() <= before {
			t.Fatalf("%s: placing %d blocks on %s raised its bytes from %d to %d only", what, a[0].n, a[0].name, before, a[0].dev.Bytes())
		}
		worst, moved := 0.0, false
		r := runKimodoMotion(t, s, c, false, nil, func(step int, x []float32) {
			e := motionNMSE(x, want[step])
			if step <= k && a[0].dev == nil && e != 0 {
				t.Fatalf("%s: x after step %d, before the move on the CPU device, at NMSE %.3e from the unmoved run's", what, step, e)
			}
			if !(e <= bound) {
				t.Fatalf("%s: x after step %d (moved after step %d) at NMSE %.3e from the unmoved run's (bound %.1e)", what, step, k, e, bound)
			}
			worst = max(worst, e)
			if step == k {
				put(s, a[1])
				moved = true
			}
		})
		if !moved {
			t.Fatalf("%s: the blocks never moved", what)
		}
		eo := motionAgainst(t, what, r, c, bound)
		if a[0].dev != nil && a[0].dev != a[1].dev {
			if after := a[0].dev.Bytes(); after != before {
				t.Errorf("%s: %s holds %d bytes after the blocks left it, %d before they came", what, a[0].name, after, before)
			}
		}
		s.Close()
		for i, cd := range cards {
			if b := cd.dev.Bytes(); b != start[i] {
				t.Errorf("%s: %s holds %d bytes after the instance closed, %d before it came", what, cd.name, b, start[i])
			}
		}
		t.Logf("%s after step %d of %d: x within NMSE %.3e of the unmoved run's at every step, decoded worst %.3e (bound %.1e)",
			what, k, c.Steps, worst, eo, bound)
	}
	s := testInstance(t, m, 256)
	defer s.Close()
	put(s, cards[0])
	lost := 0.0
	runKimodoMotion(t, s, c, false, nil, func(step int, x []float32) {
		if step == k {
			put(s, cpu)
			copy(x, c.Noise)
		}
		if step > k {
			lost = max(lost, motionNMSE(x, want[step]))
		}
	})
	if !(lost > bound) {
		t.Fatalf("VIOLATION: the motion's frames lost at the move keep x within NMSE %.3e of the unmoved run's (bound %.1e)", lost, bound)
	}
}
