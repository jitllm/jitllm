package engine

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/engine/device/cpudev"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// projectorRows is scripts/visiongold.py's patch_rows: a picture input's last hidden
// state that is no picture, every row and channel distinct.
func projectorRows(n, width int) []float32 {
	out := make([]float32, n*width)
	for p := range n {
		for c := range width {
			fp, fc := float64(p), float64(c)
			out[p*width+c] = float32(math.Sin(0.37*fp+0.11*fc) + 0.5*math.Cos(0.013*fp*fc))
		}
	}
	return out
}

// readF32 is a little-endian float32 file.
func readF32(t *testing.T, path string) []float32 {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		testmodels.Missing(t, "GOLDEN MISSING: %v (scripts/visiongold.py writes it) -- this gate proved nothing", err)
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

// projectorFrom is the picture input's head's ops from from up to to (0: its end)
// -- the projector, where the ops before it are the picture input's own
// (Gemma 3's post norm) and the ones after it its marker rows -- run on the
// CPU device over rows, the head's input grid gw x gh.
func projectorFrom(t *testing.T, s *Instance, from, to int, rows []float32, gw, gh int) []float32 {
	t.Helper()
	if err := readyOf(s, jlm.FrontInputPixels); err != nil {
		t.Fatal(err)
	}
	m, tr := s.m, inputOf(s, jlm.FrontInputPixels)
	ts := s
	defer inCall(s, tr)()
	E := int(embdOf(m, jlm.FrontInputPixels))
	n := len(rows) / E
	// The head the container STORES, bound to this grid and sliced to the ops
	// asked for: the graph is the artefact, so a gate that runs part of the
	// head runs part of that.
	stored, err := graph.DecodeUnverified([]byte(tableOf(m, jlm.FrontInputPixels).Head()), -1)
	if err != nil {
		t.Fatal(err)
	}
	full := stored.Stripped()
	if err := full.Bind(gw, gh); err != nil {
		t.Fatal(err)
	}
	if to == 0 {
		to = len(full.Ops)
	}
	g, out, err := headSlice(full, from, to)
	if err != nil {
		t.Fatal(err)
	}
	b := &graph.Builder{G: g}
	if err := graph.Verify(b.G, m.DenseFacts()); err != nil {
		t.Fatal(err)
	}
	f, err := ts.pictureForm(b.G, n, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := execOf(ts).Bindings().Check(f, -1, &ts.dense.ProgramDense); err != nil {
		t.Fatalf("the projector's weights: %v", err)
	}
	outRows := b.G.Values[out].Rows
	if outRows == 0 {
		outRows = n
	}
	tr.size(n, E)
	copy(tr.blk, rows)
	tr.req[composer.RequestGrid], tr.req[composer.RequestGridH] = uint32(gw), uint32(gh)
	got := make([]float32, outRows*b.G.Values[out].Width)
	bd := new(cpudev.Bound)
	*bd = cpudev.Bound{Li: -1, Own: execOf(ts).Device().Own(f), N: n, Req: tr.req, Pos: tr.posTab,
		IO: make([]unsafe.Pointer, f.Places)}
	bd.Weights, _ = execOf(ts).Bindings().Bind(f, -1, &ts.dense.ProgramDense)
	bd.IO[0], bd.IO[1] = unsafe.Pointer(&tr.blk[0]), unsafe.Pointer(&got[0])
	execOf(ts).Runner().Run(bd, f)
	return got
}

// TestProjectorMatchesTransformers holds the stated projector ALONE to
// transformers' on rows that are no picture (scripts/visiongold.py): Gemma
// 3's pool, RMSNorm and matrix, InternVL's shuffle, LayerNorm and MLP. With
// the picture input out of it the only error is the projector's own, so a pool or a
// shuffle in the wrong order -- which a picture barely shows, its
// neighbouring patches alike after the blocks -- cannot hide: the rows'
// grid transposed is the violation.
func TestProjectorMatchesTransformers(t *testing.T) {
	fams := []struct {
		name, text, mm string
		// from is the first op of the head that is the projector's; lead
		// the class rows the head drops first.
		from, lead int
	}{
		{"gemma3", "gemma-3-4b-it-Q4_K_M.gguf", "vlm/mmproj-gemma-3-4b-it-f16.gguf", 1, 0},
		{"internvl", "vlm/InternVL3-1B-Instruct-Q8_0.gguf", "vlm/mmproj-InternVL3-1B-Instruct-Q8_0.gguf", 0, 1},
	}
	for _, fam := range fams {
		t.Run(fam.name, func(t *testing.T) {
			text, mm := testmodels.Path(fam.text), testmodels.Path(fam.mm)
			if !sourcePresent(text, mm) {
				testmodels.Missing(t, "MODEL MISSING: %s and %s (see docs/testing.md) -- this gate proved nothing", text, mm)
			}
			want := readF32(t, testmodels.Path(filepath.Join("vlm", "goldens", fam.name, "projector.features.f32")))
			m, err := model.Open(jlmOfPair(t, text, mm))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			s := testInstance(t, m, 64)
			defer s.Close()
			side, E := pixelGraphs(m).Side, int(embdOf(m, jlm.FrontInputPixels))
			x := projectorRows(side*side, E)
			run := func(x []float32) []float32 {
				return projectorFrom(t, s, fam.from, 0, append(make([]float32, fam.lead*E), x...), side, side)
			}
			got := run(x)
			if len(got) != len(want) {
				t.Fatalf("%d values, transformers %d", len(got), len(want))
			}
			clean, worst := nmseOf(got, want)
			t.Logf("projector alone: NMSE %.3e against transformers, max|d| %.3g", clean, worst)
			if !(clean < 1e-3) {
				t.Fatalf("the projector alone reads NMSE %.3e (bound 1e-3)", clean)
			}
			tx := make([]float32, len(x))
			for y := range side {
				for c := range side {
					copy(tx[(y*side+c)*E:][:E], x[(c*side+y)*E:][:E])
				}
			}
			v, _ := nmseOf(run(tx), want)
			t.Logf("violation (the grid transposed): NMSE %.3e", v)
			if !(v > 100*clean) {
				t.Fatalf("VIOLATION: the grid transposed reads NMSE %.3e against a clean %.3e: the gate cannot see it", v, clean)
			}
		})
	}
}

// headSlice is ops [from, to) of a bound head as a graph of its own, over one
// input -- the value the first of them reads -- and the value the
// last of them writes.
//
// A slice is not a cut: graph.Cut splits a graph for two DEVICES, by what each
// side reads, and a gate running the projector alone wants the ops themselves,
// in their order, with whatever they read from before them handed in.
func headSlice(g *graph.Graph, from, to int) (*graph.Graph, graph.ValueID, error) {
	if from < 0 || to > len(g.Ops) || from >= to {
		return nil, 0, fmt.Errorf("ops [%d, %d) of a head of %d", from, to, len(g.Ops))
	}
	// The two sets are kept apart: a value made BEFORE the slice is one it
	// reads from outside, and one made INSIDE it is its own. Counting both as
	// made would call every intermediate value an input.
	before := map[graph.ValueID]bool{}
	for i := range from {
		for _, v := range g.Ops[i].Out {
			before[v] = true
		}
	}
	inside := map[graph.ValueID]bool{}
	for i := from; i < to; i++ {
		for _, v := range g.Ops[i].Out {
			inside[v] = true
		}
	}
	// Everything but the ops is the head's own -- its block index among the
	// rest, which is what its tensors' formats are looked up under.
	cp := *g
	out := &cp
	out.Values = append([]graph.Value(nil), g.Values...)
	out.Ops = append([]graph.Op(nil), g.Ops[from:to]...)
	out.Routed = graph.Region{}
	// Whatever the slice reads from before it is its one input: the rows the
	// call hands in. More than one and the slice is not a run of its own.
	var in graph.ValueID
	for i := range out.Ops {
		for _, v := range out.Ops[i].In {
			if inside[v] || !(before[v] || v == g.In[0]) {
				continue
			}
			if in != 0 && v != in {
				return nil, 0, fmt.Errorf("ops [%d, %d) read %s and %s from before them",
					from, to, out.Values[in].Name, out.Values[v].Name)
			}
			in = v
		}
	}
	if in == 0 {
		in = g.In[0]
	}
	// Its rows are as the head states them: live where the head's input is
	// (the call's), so a row-wise op after it agrees with it; the form is
	// made over the call's rows.
	out.In = []graph.ValueID{in}
	last := out.Ops[len(out.Ops)-1].Out[0]
	out.Out = []graph.ValueID{last}
	return out, last, nil
}
