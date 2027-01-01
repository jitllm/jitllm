package engine

import (
	"encoding/binary"
	"image"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// A two-geometry forward: a chained picture input's fine rows pooled into coarse
// groups, a trunk over the coarse ones, the coarse rows spread back onto the
// fine ones, and a skip from before the pool added after the spread. The
// skip's rows live longer than a block and shorter than a request -- the
// forward lifetime the run already holds for the blocks the head reads
// (runState.kept) -- and the grouping's bounds are the index row the pool
// and the spread read (jlm.ChainBounds).
//
// The gate restates a chained fixture's picture input: the family's own blocks are
// left alone and three blocks are appended after them, so no block's
// tensors move and the head reads the shapes it did. The appended blocks
// bind a vector of their own, so each is a weighted op of a real page rather
// than a shape that happens to run.

// twoGeoGroup and twoGeoEven are the fine rows a group holds in the ragged
// arm and in the arm whose groups divide the rows: a group count that
// divides the rows is the easy case, and the ragged one is where the op's
// own gates found their bugs.
const (
	twoGeoGroup = 5
	twoGeoEven  = 4
)

// twoGeoSeed is the restatement's vectors' seed, drawn again by the gate's
// reference.
const twoGeoSeed = 20261217

// twoGeoBlocks is the blocks the restatement appends: the pool, the trunk
// and the spread.
const twoGeoBlocks = 3

// twoGeoShape is how the appended blocks are stated, as the gate's arms
// differ: Group the fine rows a group holds (0 states no grouping at all),
// Skip says the spread adds the rows from before the pool, and Flat runs the
// trunk over the fine rows with no pool and no spread.
type twoGeoShape struct {
	Group int32
	Skip  bool
	Flat  bool
}

// twoGeoVecs is the vectors the appended blocks bind, each width wide, drawn
// under twoGeoSeed: the pool's gain, the trunk's and the spread's. The gate
// draws them again to compute its reference.
func twoGeoVecs(width int) [3][]float32 {
	r := rand.New(rand.NewPCG(twoGeoSeed, 7))
	var vs [3][]float32
	for i := range vs {
		vs[i] = make([]float32, width)
		for j := range vs[i] {
			vs[i][j] = float32(1 + 0.25*r.NormFloat64())
		}
	}
	return vs
}

// twoGeoRestate states a two-geometry forward after a picture's own blocks,
// each over rows a program of its own: the pool of their last block's rows
// into the groups the shape states, a trunk over the coarse rows, and the
// spread back onto the fine ones with the last such block's rows added
// where the shape keeps the skip. The rows program reads the spread's rows,
// which are the shape the picture's last block left, so it and every
// earlier block are untouched but for the block it reads.
func twoGeoRestate(sh twoGeoShape) func(*jlm.Source) {
	return func(s *jlm.Source) {
		c := s.Config
		in := slices.Index(c.Front.Names, jlm.FrontInputPixels)
		if in < 0 {
			return
		}
		_, enter := storedOps(c.Front.Graphs[in])
		end := len(c.Geoms)
		if end == 0 || enter.Of >= end || c.Geoms[end-1].Rows == 0 {
			return
		}
		lastAt := end - 1
		last := c.Geoms[lastAt]
		// The rows and width the picture's last block leaves: the next
		// block's stated grid is the one before it left, so the rows
		// program's grid is the last block's own program's -- which the
		// restatement keeps by spreading back onto it.
		rows, width := int(last.Rows), int(last.NEmbd)
		vs := twoGeoVecs(width)
		add := func(rows int32, from []int32, enc string) {
			g := last
			g.Rows, g.From = rows, from
			c.Blocks.SetBlock(len(c.Geoms), enc)
			c.Geoms = append(c.Geoms, g)
		}
		group := int32(0)
		// The blocks are graphs, as every block over rows of its own is: the
		// gate builds the ops a grouping runs rather than a statement of them.
		gain := func(b *graph.Builder, x graph.ValueID) graph.ValueID {
			return b.Map("gain", graph.Attrs{Fn: graph.MapMul},
				[]graph.Binding{{Role: jlm.RoleFFNNorm, K: width}}, width, x)
		}
		switch {
		case sh.Flat:
			// One block over the fine rows: the trunk with no geometry
			// change, so an arm that groups nothing runs the same weights.
			b := graph.NewBlock(-1)
			x := b.In("x", width)
			b.G.Values[x].Rows = rows
			b.Out(gain(b, x))
			add(int32(rows), nil, mustEncode(b.G))
		default:
			groups := (rows + int(sh.Group) - 1) / int(sh.Group)
			group = sh.Group
			// The pool: the fine rows into one row a group, then the pool's
			// own gain.
			pb := graph.NewBlock(-1)
			px := pb.In("x", width)
			pb.G.Values[px].Rows = rows
			pbounds := pb.In("bounds", groups+1)
			pb.G.Values[pbounds].Rows, pb.G.Values[pbounds].Elem = 1, graph.ElemU32
			pb.Out(gain(pb, pb.RowGroupPool(px, pbounds, groups, int(sh.Group), true)))
			add(int32(rows), []int32{jlm.ChainBounds}, mustEncode(pb.G))
			// The trunk over the coarse rows.
			tb := graph.NewBlock(-1)
			tx := tb.In("x", width)
			tb.G.Values[tx].Rows = groups
			tb.Out(gain(tb, tx))
			add(int32(groups), nil, mustEncode(tb.G))
			// The spread back onto the fine rows, the skip added after it.
			sb := graph.NewBlock(-1)
			sx := sb.In("x", width)
			sb.G.Values[sx].Rows = groups
			sbounds := sb.In("bounds", groups+1)
			sb.G.Values[sbounds].Rows, sb.G.Values[sbounds].Elem = 1, graph.ElemU32
			out := sb.RowGroupSpread(sx, sbounds, rows)
			from := []int32{jlm.ChainBounds}
			if sh.Skip {
				from = append(from, int32(lastAt))
				skip := sb.In("skip", width)
				sb.G.Values[skip].Rows = rows
				out = sb.Add(out, skip)
			}
			sb.Out(out)
			add(int32(groups), from, mustEncode(sb.G))
		}
		// The input's grouping, and the rows program reading the new last
		// block.
		c.Front.Graphs[in] = restatedWrite(c.Front.Graphs[in], func(a *graph.Output) { a.Group = int(group) })
		for i, n := range c.Front.Names {
			if _, out := storedOps(c.Front.Graphs[i]); n == jlm.FrontRows && len(out.From) > 0 && int(out.From[0]) == lastAt {
				c.Front.Graphs[i] = restatedWrite(c.Front.Graphs[i], func(a *graph.Output) { a.From[0] = int32(len(c.Geoms) - 1) })
			}
		}
		// Every appended block is a page of its own: its vector, so the
		// block is a weighted op rather than a shape, and so the writer
		// gives it a page the pager reads in.
		for li := end; li < len(c.Geoms); li++ {
			page := int32(li)
			if len(c.WeightsOf) != 0 {
				page = int32(slices.Max(c.WeightsOf) + 1)
				c.WeightsOf = append(c.WeightsOf, uint32(page))
			}
			tn := jlm.Tensor{Role: jlm.RoleFFNNorm, Block: page, Index: -1, Type: jlm.TypeF32,
				NDim: 1, Dims: [4]uint64{uint64(width)}, Name: "v.blk.twogeo.norm"}
			tn.Data = make([]byte, 4*width)
			for j, x := range vs[(li-end)%len(vs)] {
				binary.LittleEndian.PutUint32(tn.Data[4*j:], math.Float32bits(x))
			}
			s.Tensors = append(s.Tensors, tn)
		}
	}
}

// restatedWrite is the stored program enc with what its output op states
// edited.
func restatedWrite(enc string, edit func(*graph.Output)) string {
	g, err := graph.DecodeUnverified([]byte(enc), -1)
	if err != nil {
		return enc
	}
	o := g.WriteOp()
	if o == nil || o.Attr.Output == nil {
		return enc
	}
	edit(o.Attr.Output)
	return mustEncode(g)
}

// twoGeoContainer is the synth-gemma3nv fixture converted with its picture input
// restated by sh.
func twoGeoContainer(t *testing.T, name string, sh twoGeoShape) string {
	t.Helper()
	text, proj := testmodels.Path("synth-gemma3nv.gguf"), testmodels.Path("mmproj-synth-gemma3nv.gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and its mmproj (scripts/gemma3nvisiongold.py writes them) (RULE 11)", text)
	}
	dst := filepath.Join(t.TempDir(), name+model.Ext)
	fp := jlm.Fingerprint{Host: "test", Writer: BuildIDForTest()}
	opts := append(ggufOptions(text), convert.WithWrittenSource(twoGeoRestate(sh)))
	if _, err := convert.FromGGUFs(text, proj, dst, fp, opts...); err != nil {
		t.Fatalf("converting %s restated as %+v: %v", name, sh, err)
	}
	return dst
}

// twoGeoModel is twoGeoContainer opened.
func twoGeoModel(t *testing.T, name string, sh twoGeoShape) *model.Model {
	t.Helper()
	m, err := model.Open(twoGeoContainer(t, name, sh))
	if err != nil {
		t.Fatalf("opening %s restated as %+v: %v", name, sh, err)
	}
	return m
}

// twoGeoPicture is the gate's picture: a drawn one of the picture input's own size,
// every pixel its own value, so no channel is constant and no row of the
// picture input's is another's.
func twoGeoPicture(m *model.Model) image.Image {
	n := int(pixelSquare(m))
	if n == 0 {
		n = 64
	}
	img := image.NewNRGBA(image.Rect(0, 0, n, n))
	r := rand.New(rand.NewPCG(twoGeoSeed, 11))
	for i := range n * n {
		img.Pix[4*i], img.Pix[4*i+1] = byte(r.Uint32()), byte(r.Uint32())
		img.Pix[4*i+2], img.Pix[4*i+3] = byte(r.Uint32()), 255
	}
	return img
}

// twoGeoRun encodes img through m's picture input and hands back the head's rows,
// the chain's own last rows (the spread's, over the fine geometry), the
// rows the skip carried (the family's last block's) and the bounds the run
// wrote.
func twoGeoRun(t *testing.T, s *Instance, img image.Image) (head, fine, skip []float32, bounds []uint32) {
	t.Helper()
	rows, err := testEncodePicture(s, img)
	if err != nil {
		t.Fatal(err)
	}
	tr := inputOf(s, jlm.FrontInputPixels)
	if tr == nil {
		t.Fatal("the instance runs no segment over pixels")
	}
	tg := tr.graphs
	nb := len(tg.Blocks)
	g := tg.Blocks[nb-1]
	o := g.Values[g.Out[0]]
	fine = tr.act[nb%2][:o.Rows*o.Width]
	// The skip's source is the block before the three the restatement
	// appended: the family's last block, whose rows the spread adds.
	// A kept buffer is sized for the widest value any input keeps: the skip
	// is its block's rows of it.
	if at := tr.keepAt[nb-twoGeoBlocks-1]; at >= 0 {
		sg := tg.Blocks[nb-twoGeoBlocks-1]
		skip = tr.kept[at]
		if v := sg.Values[sg.Out[0]]; v.Rows > 0 {
			skip = skip[:min(len(skip), v.Rows*v.Width)]
		}
	}
	return rows, fine, skip, tr.boundsW
}

// TestTwoGeometryForwardMatchesTheHost holds a two-geometry forward to a
// host reference: the fine rows pooled into the groups the statement names,
// the trunk's gain over the coarse rows, the coarse rows spread back and the
// skip added. The bounds the run wrote and the group count are checked
// rather than assumed, the arm's group count does not divide its rows, and
// three violations must not match -- a uniform grouping, the skip dropped,
// and the same weights with no grouping at all.
func TestTwoGeometryForwardMatchesTheHost(t *testing.T) {
	for _, c := range []struct {
		name  string
		group int32
	}{{"ragged", twoGeoGroup}, {"even", twoGeoEven}} {
		t.Run(c.name, func(t *testing.T) {
			m := twoGeoModel(t, "twogeo-"+c.name, twoGeoShape{Group: c.group, Skip: true})
			defer m.Close()
			tg := pixelGraphs(m)
			if tg == nil || !tg.Chain {
				t.Fatal("the restated picture input is not a chain")
			}
			if tg.ChainGroup != int(c.group) || tg.Groups != (tg.Fine+int(c.group)-1)/int(c.group) || tg.Fine == 0 {
				t.Fatalf("the chain groups %d rows a group over %d fine rows in %d groups, want %d a group",
					tg.ChainGroup, tg.Fine, tg.Groups, c.group)
			}
			if c.name == "ragged" && tg.Fine%int(c.group) == 0 {
				t.Fatalf("%d fine rows in groups of %d divide: the ragged arm is the easy case", tg.Fine, c.group)
			}
			s := testInstance(t, m, 64)
			defer s.Close()
			img := twoGeoPicture(m)
			_, fine, skip, bounds := twoGeoRun(t, s, img)
			t.Logf("%d fine rows in %d groups of %d, %d wide", tg.Fine, tg.Groups, tg.ChainGroup,
				tg.Blocks[len(tg.Blocks)-1].Values[tg.Blocks[len(tg.Blocks)-1].Out[0]].Width)
			W := tg.Blocks[len(tg.Blocks)-1].Values[tg.Blocks[len(tg.Blocks)-1].Out[0]].Width
			twoGeoCheck(t, tg, fine, skip, bounds, W)
		})
	}
}

// twoGeoCheck holds the chain's fine rows to the host reference over the
// skip's rows and the bounds, and to three violations.
func twoGeoCheck(t *testing.T, tg *model.InputGraphs, got, skip []float32, bounds []uint32, W int) {
	t.Helper()
	if len(skip) == 0 {
		t.Fatal("no block's rows were kept: the skip is not the forward-lived value this gate reads")
	}
	if len(bounds) != tg.Groups+1 {
		t.Fatalf("the run wrote %d bounds for %d groups and one past them", len(bounds), tg.Groups+1)
	}
	// The reference reads the bounds the statement names, not the ones the
	// run wrote, so a run that writes the wrong bounds fails the comparison
	// as well as the check below.
	stated := make([]uint32, tg.Groups+1)
	for g := range stated {
		stated[g] = uint32(min(g*tg.ChainGroup, tg.Fine))
	}
	vs := twoGeoVecs(W)
	ref := twoGeoReference(tg, skip, stated, vs, W, true)
	if e, _ := nmseOf(got, ref); e > 1e-10 {
		t.Fatalf("the two-geometry forward is NMSE %.3g from the host reference", e)
	}
	// Violation: the same rows pooled in uniform groups of the same count.
	uni := make([]uint32, len(stated))
	for g := range uni {
		uni[g] = uint32(min(g*(tg.Fine/tg.Groups), tg.Fine))
	}
	if e, _ := nmseOf(got, twoGeoReference(tg, skip, uni, vs, W, true)); e <= 1e-10 && tg.Fine%tg.ChainGroup != 0 {
		t.Fatalf("a uniform grouping gives the same answer (NMSE %.3g): the stated bounds did nothing", e)
	}
	// Violation: the skip dropped.
	if e, _ := nmseOf(got, twoGeoReference(tg, skip, stated, vs, W, false)); e <= 1e-10 {
		t.Fatalf("dropping the skip gives the same answer (NMSE %.3g): it is not load-bearing", e)
	}
	// The table itself, after the answer: a run that writes other bounds is
	// caught by the comparison first, and by this where two tables agree on
	// the answer.
	for g, want := range stated {
		if bounds[g] != want {
			t.Fatalf("bound %d is row %d, want %d", g, bounds[g], want)
		}
	}
}

// twoGeoReference is the two-geometry forward on the host: each group's mean
// of the fine rows bounds holds, the pool's gain and the trunk's over it,
// spread back onto the fine rows -- zero for a row no group holds -- and the
// fine rows added where skip is kept.
func twoGeoReference(tg *model.InputGraphs, fine []float32, bounds []uint32, vs [3][]float32, W int, skip bool) []float32 {
	rows := len(fine) / W
	coarse := make([]float32, tg.Groups*W)
	for g := range tg.Groups {
		lo, hi := int(bounds[g]), int(bounds[g+1])
		if hi > rows {
			hi = rows
		}
		if hi <= lo {
			continue
		}
		for r := lo; r < hi; r++ {
			for c := range W {
				coarse[g*W+c] += fine[r*W+c]
			}
		}
		for c := range W {
			coarse[g*W+c] = coarse[g*W+c] / float32(hi-lo) * vs[0][c] * vs[1][c]
		}
	}
	out := make([]float32, rows*W)
	for r := range rows {
		g := -1
		for k := range tg.Groups {
			if int(bounds[k]) <= r && r < int(bounds[k+1]) {
				g = k
				break
			}
		}
		for c := range W {
			v := float32(0)
			if g >= 0 {
				v = coarse[g*W+c]
			}
			if skip {
				v += fine[r*W+c]
			}
			out[r*W+c] = v
		}
	}
	return out
}

// TestTwoGeometryGroupingIsLoadBearing runs the same appended weights with
// no grouping at all -- one block over the fine rows, no pool and no spread
// -- and holds its picture's rows apart from the grouped arm's: a forward
// that pools nothing is not the one that does.
func TestTwoGeometryGroupingIsLoadBearing(t *testing.T) {
	two := twoGeoModel(t, "twogeo-grouped", twoGeoShape{Group: twoGeoGroup, Skip: true})
	defer two.Close()
	flat := twoGeoModel(t, "twogeo-flat", twoGeoShape{Flat: true})
	defer flat.Close()
	if g := pixelGraphs(flat); g.Groups != 0 || g.ChainGroup != 0 {
		t.Fatalf("the flat arm groups %d rows a group in %d groups: it is not the ungrouped arm", g.ChainGroup, g.Groups)
	}
	img := twoGeoPicture(two)
	a, b := twoGeoHeadRows(t, two, img), twoGeoHeadRows(t, flat, img)
	if len(a) != len(b) {
		t.Fatalf("the grouped arm writes %d values and the flat one %d", len(a), len(b))
	}
	if e, _ := nmseOf(a, b); e <= 1e-10 {
		t.Fatalf("the grouped and the ungrouped arms agree (NMSE %.3g): the grouping changed nothing", e)
	}
	// And the skip dropped is a third answer.
	noskip := twoGeoModel(t, "twogeo-noskip", twoGeoShape{Group: twoGeoGroup})
	defer noskip.Close()
	if e, _ := nmseOf(a, twoGeoHeadRows(t, noskip, img)); e <= 1e-10 {
		t.Fatalf("the forward with the skip and without it agree (NMSE %.3g)", e)
	}
}

// twoGeoHeadRows is img's rows through m's picture input on the CPU device.
func twoGeoHeadRows(t *testing.T, m *model.Model, img image.Image) []float32 {
	t.Helper()
	s := testInstance(t, m, 64)
	defer s.Close()
	rows, err := testEncodePicture(s, img)
	if err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), rows...)
}

// TestTwoGeometryForwardRunsOnTheCard places a two-geometry forward on each
// device and holds its picture's rows to the CPU device's: every block, then
// three partial seams that each cut at a geometry boundary -- the spread on
// the CPU behind the coarse trunk on the card, the trunk and the spread on
// the CPU behind the pool on the card, and the whole grouping on the CPU
// behind the family's blocks. A seam between the geometries is where the
// skip's rows and the coarse rows cross devices inside one forward. A grey
// picture's rows are the violation.
func TestTwoGeometryForwardRunsOnTheCard(t *testing.T) {
	m := twoGeoModel(t, "twogeo-card", twoGeoShape{Group: twoGeoGroup, Skip: true})
	defer m.Close()
	img := twoGeoPicture(m)
	host := testInstance(t, m, 64)
	want, err := testEncodePicture(host, img)
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	grey := image.NewGray(img.Bounds())
	for i := range grey.Pix {
		grey.Pix[i] = 128
	}
	blank, err := testEncodePicture(host, grey)
	if err != nil {
		t.Fatal(err)
	}
	blank = slices.Clone(blank)
	host.Close()
	const bound = 1e-3
	if bad, _ := nmseOf(blank, want); !(bad > 10*bound) {
		t.Fatalf("VIOLATION: a grey picture's rows sit at NMSE %.3e from the picture's, within ten times %0.e", bad, bound)
	}
	nb := len(pixelGraphs(m).Blocks)
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || g == nil {
				noDevice(t, dev, err)
			}
			defer g.Close()
			for _, blocks := range []int{nb, nb - 1, nb - 2, nb - twoGeoBlocks} {
				s := testInstance(t, m, 64)
				s.SetDeviceFallback(false)
				if err := placeRangeOn(s, jlm.FrontInputPixels, g, devName(dev), blocks); err != nil {
					s.Close()
					t.Fatalf("%d of the chain's %d blocks on %s: %v (%s)", blocks, nb, dev, err, g.Err())
				}
				if n := placedBlocks(s, inputOf(s, jlm.FrontInputPixels)); n != blocks {
					s.Close()
					t.Fatalf("%d of the chain's %d blocks placed on %s, want %d: %s", n, nb, dev, blocks, g.Err())
				}
				got, err := testEncodePicture(s, img)
				s.Close()
				if err != nil {
					t.Fatal(err)
				}
				if st := g.Stats(); st.UnformedAtStep != 0 {
					t.Fatalf("%d of the chain's parts formed at a step on %s, not at the placement", st.UnformedAtStep, dev)
				}
				e, _ := nmseOf(got, want)
				t.Logf("%s: %d of %d chained blocks on the card: NMSE %.3e from the CPU device's", dev, blocks, nb, e)
				if math.IsNaN(e) || e > bound {
					t.Fatalf("%d of %d chained blocks on %s: NMSE %.3e from the CPU device's rows (bound %0.e)", blocks, nb, dev, e, bound)
				}
			}
		})
	}
}

// TestTwoGeometryBlocksMoveBetweenDevices moves a two-geometry forward's
// blocks to a card and back between pictures, every block then the grouping
// alone left on the CPU, and holds each placement's rows to the CPU
// device's: the skip's rows and the coarse rows are the run's, so a block
// that changes device carries none of them with it.
func TestTwoGeometryBlocksMoveBetweenDevices(t *testing.T) {
	m := twoGeoModel(t, "twogeo-move", twoGeoShape{Group: twoGeoGroup, Skip: true})
	defer m.Close()
	img := twoGeoPicture(m)
	host := testInstance(t, m, 64)
	want, err := testEncodePicture(host, img)
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	host.Close()
	nb := len(pixelGraphs(m).Blocks)
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || g == nil {
				noDevice(t, dev, err)
			}
			defer g.Close()
			s := testInstance(t, m, 64)
			defer s.Close()
			s.SetDeviceFallback(false)
			for _, blocks := range []int{nb, 0, nb - twoGeoBlocks, nb, 0} {
				if err := placeRangeOn(s, jlm.FrontInputPixels, g, devName(dev), blocks); err != nil {
					t.Fatalf("moving %d of the chain's %d blocks to %s: %v (%s)", blocks, nb, dev, err, g.Err())
				}
				if n := placedBlocks(s, inputOf(s, jlm.FrontInputPixels)); n != blocks {
					t.Fatalf("%d of the chain's %d blocks on %s after the move, want %d", n, nb, dev, blocks)
				}
				got, err := testEncodePicture(s, img)
				if err != nil {
					t.Fatalf("%d of the chain's %d blocks on %s: %v (%s)", blocks, nb, dev, err, g.Err())
				}
				e, _ := nmseOf(got, want)
				if math.IsNaN(e) || e > 1e-3 {
					t.Fatalf("with %d of %d blocks on %s: NMSE %.3e from the CPU device's rows", blocks, nb, dev, e)
				}
				t.Logf("%s: %d of %d blocks: NMSE %.3e", dev, blocks, nb, e)
			}
		})
	}
}

// TestTwoGeometryPagesWithTheSameAnswer runs a two-geometry forward under a
// page budget that holds fewer pages than the chain has blocks, so every
// block is evicted and read again, and holds its rows to the same
// instance's with no budget: the grouping's blocks are paged blocks like any
// other, and the skip's rows survive a page-in.
func TestTwoGeometryPagesWithTheSameAnswer(t *testing.T) {
	m := twoGeoModel(t, "twogeo-paged", twoGeoShape{Group: twoGeoGroup, Skip: true})
	defer m.Close()
	img := twoGeoPicture(m)
	s := testInstance(t, m, 64)
	want, err := testEncodePicture(s, img)
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	s.Close()
	nb := len(pixelGraphs(m).Blocks)
	page := m.Container.PageBytes(m.HistoryBlocks())
	if page == 0 {
		t.Fatal("the picture input's pages are 0 bytes: the budget below cannot bite")
	}
	budget := sched.Bytes(2 * page)
	p := testInstance(t, m, 64, WithPageBudget(budget))
	defer p.Close()
	got, err := testEncodePicture(p, img)
	if err != nil {
		t.Fatalf("under a budget of %d bytes for %d blocks of %d: %v", 2*page, nb, page, err)
	}
	if e, _ := nmseOf(got, want); e != 0 {
		t.Fatalf("under a budget of %d bytes the rows sit at NMSE %.3e from the unbudgeted ones", 2*page, e)
	}
	// The budget must be the one the gate asked for: a budget that holds
	// every page evicts nothing and the arm proved nothing.
	if 2*page >= uint64(nb)*page {
		t.Fatalf("a budget of %d bytes holds every one of %d pages of %d: nothing was evicted", 2*page, nb, page)
	}
}

// TestTwoGeometryWarmForwardDoesNotAllocate holds a warm two-geometry
// forward to zero engine allocations on the host: the grouping's bounds, the
// skip's rows and a block's values are the run's buffers, written in place.
func TestTwoGeometryWarmForwardDoesNotAllocate(t *testing.T) {
	m := twoGeoModel(t, "twogeo-allocs", twoGeoShape{Group: twoGeoGroup, Skip: true})
	defer m.Close()
	img := twoGeoPicture(m)
	s := testInstance(t, m, 64)
	defer s.Close()
	e := &inputEncoder{s: s}
	encode := func() {
		if _, _, err := e.picture(img); err != nil {
			t.Fatal(err)
		}
	}
	cold := countAllocs(encode)
	if cold.engine == 0 {
		t.Fatal("VIOLATION: the first encode, which grows the run's buffers, counted no allocation")
	}
	encode()
	warm := countAllocs(encode)
	if warm.engine != 0 {
		t.Fatalf("a warm two-geometry forward made %d engine allocations:\n%s", warm.engine, warm.where)
	}
	t.Logf("cold %d engine allocations, warm %d (%d in the runtime's caches)", cold.engine, warm.engine, warm.caches)
}

// mustEncode is g as the container stores it; a graph this gate built itself
// cannot fail to encode, and an empty string would be refused at load.
func mustEncode(g *graph.Graph) string {
	raw, err := graph.Encode(g)
	if err != nil {
		return ""
	}
	return string(raw)
}
