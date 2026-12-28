package convert

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/tok"
	"github.com/jitllm/jitllm/tok/jinja"
)

// statedTower is the tower s carries written down as its reference runs it
// (jlm.Statement), as the projector library states it (libraryTower), so the
// engine knows no family.
//
// A projector no entry states is REFUSED here, naming what it lacks: a
// statement may name a projector (mjPictureSide.Projector) that neither this
// build nor a file beside the model states, and converting it wrote a
// container whose picture blocks state nothing -- a model that fails to open,
// hours later, on the absence rather than on the name.
func statedTower(s *source, src jinja.Value, o options) (*jlm.Statement, error) {
	if s.front == nil {
		return nil, nil
	}
	lt, by, err := libraryTower(s.front.Projector, o.projectorLib)
	if err != nil {
		return nil, err
	}
	if lt == nil {
		lib, err := projectorLibrary(o.projectorLib)
		if err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("convert: the projector %v: no statement covers its tower (stated: %s): %w",
			s.front.Projector, strings.Join(slices.Sorted(maps.Keys(lib)), ", "), ErrUnstated)
	}
	pics, err := pictureLibrary()
	if err != nil {
		return nil, err
	}
	pics.taken = o.taken
	if lt, err = o.processorTower(lt); err != nil {
		return nil, err
	}
	took, tookDone := towerTakes(o.taken, s.front.Projector.String())
	t, err := lt.state(by, s, src, o.longestEdge, took)
	if err != nil {
		return nil, err
	}
	// What its entry and its head run, as graphs: one for every picture
	// class, which a reader binds a class and runs.
	//
	// Stated here, before the geometry and before the container is held
	// valid: whether a video takes a group of frames together is whether it
	// states an entry of its own (jlm.Video.AsPictures), which is a question
	// about the graph this writes.
	if err := stateTowerGraphs(t, lt, s, src, visionGeom(s.front, 0), jlm.OwnerOther, int(s.front.NEmbd),
		took); err != nil {
		return nil, fmt.Errorf("convert: %v's tower: %w", s.front.Projector, err)
	}
	if o.pictureStep != nil {
		edit := func(steps []jlm.PreStep) {
			for i := range steps {
				o.pictureStep(&steps[i])
			}
		}
		edit(t.Pre)
		if t.Video != nil {
			edit(t.Video.Pre)
		}
	}
	// The picture's geometry is stated from the stater's steps by the
	// library's rule, which lowers them to the container's generic ones; a
	// video's frames read as pictures under steps of their own take a
	// geometry of their own and the picture's steps.
	var pre []jlm.PreStep
	if t.Geometry, pre, err = towerPicture(pics, t, s.front, t.Pre); err != nil {
		return nil, err
	}
	switch v := t.Video; {
	case v != nil && v.AsPictures() && len(v.Pre) > 0:
		if v.Frames, _, err = towerPicture(pics, t, s.front, v.Pre); err != nil {
			return nil, fmt.Errorf("convert: the video's frames: %w", err)
		}
		v.Pre = nil
	case v != nil && !v.AsPictures():
		patch := 0
		if t.Shape != nil {
			patch = int(t.Shape.Patch)
		}
		if v.Frames, v.Pre, err = videoFrames(pics, v, patch); err != nil {
			return nil, err
		}
	}
	t.Pre = pre
	// The patch grid a fixed square is read as: a chained run reads the
	// picture's every patch of the shape's own patch, every other the
	// container's. Every run that reads a picture states it, which is why it
	// is not inside the block statement below -- whether a run's blocks are
	// one repeating graph or a staged set of their own says nothing about the
	// grid its entry reads, and stating it there left the one staged tower
	// (Gemma 3n's MobileNet, which states its blocks under `block` and no
	// `graph`) with no side at all, so its entry was asked for a grid of 0.
	// It is stated before Valid, which refuses a geometry with no side.
	if p := s.front.PatchSize; true {
		if len(t.Chain) > 0 && t.Shape != nil && t.Shape.Patch > 0 {
			p = uint32(t.Shape.Patch)
		}
		if p > 0 {
			t.Side = s.front.ImageSize / p
		}
	}
	if err := t.Valid(); err != nil {
		return nil, fmt.Errorf("convert: the stated tower (%v): %w", s.front.Projector, err)
	}
	// What its blocks RUN, stated into the run of blocks that reads a picture:
	// one graph per block, each built at its place in its own inventory and at
	// its place in the model's one block space. One statement per family,
	// whatever the source was, so a GGUF and a safetensors checkpoint of one
	// family run the same blocks.
	if lt.Graph != nil {
		s.front.Statement = t
		if err := statePictureRun(lt.Graph, s, src, o); err != nil {
			return nil, err
		}
	}
	tookDone()
	return t, nil
}

// statePictureRun states the graphs of the blocks that read a picture into the
// container's run for them.
func statePictureRun(g *mjGraph, s *source, src jinja.Value, o options) error {
	names, err := readTensorNames()
	if err != nil {
		return err
	}
	if err := g.check(names); err != nil {
		return fmt.Errorf("convert: the picture's blocks: %w", err)
	}
	gs, err := stateRunGraphs(hfBlockRun{graph: g, prefix: "the picture's blocks"},
		runConfig(s.front), s, int(s.front.NLayer), int(s.Config.NLayer), src, names, o.taken)
	if err != nil {
		return err
	}
	s.Config.Runs = jlm.WithRunGraphs(runsOf(s.Config, s.front), jlm.ReadsPixels, gs)
	return nil
}

// StatesTower reports whether the converter states projector p's tower, so a
// container of p written without one is a stale conversion. It reads what this
// build SHIPS, as Projectors does.
func StatesTower(p Projector) bool {
	t, _, err := libraryTower(p, nil)
	return err == nil && t != nil
}

// StatesVideo reports whether the converter states how a projector's tower
// reads a video (jlm.Video).
func StatesVideo(p Projector) bool {
	if t, _, err := libraryTower(p, nil); err == nil && t != nil {
		return t.Video != nil
	}
	return false
}

// cardinal is n in English words as num2words writes a cardinal below a
// thousand: "zero", "twenty-one", "one hundred and five".
func cardinal(n int) string {
	ones := [...]string{"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
		"eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"}
	tens := [...]string{"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
	switch {
	case n < 20:
		return ones[n]
	case n < 100 && n%10 == 0:
		return tens[n/10]
	case n < 100:
		return tens[n/10] + "-" + ones[n%10]
	case n%100 == 0:
		return ones[n/100] + " hundred"
	}
	return ones[n/100] + " hundred and " + cardinal(n%100)
}

// erfGELU is the activation of a tower whose class's hidden_act is "gelu"
// (ACT2FN's GELUActivation, the erf form): the file says only that the tower
// runs GELU. The tower runs exact GELU; the GGUF oracle runs the tanh form, a
// divergence.
func erfGELU(v *vision, family string) (jlm.Expr, error) {
	if !v.Flags.Has(jlm.FlagGELU) || v.Flags.Has(jlm.FlagQuickGELU) {
		return jlm.Expr{}, fmt.Errorf("convert: %s: the tower's activation is not GELU", family)
	}
	var e jlm.ExprBuilder
	e.GELUErf(jlm.Operand(0))
	x := jlm.Expr{Terms: e.T}
	return x, x.Valid()
}

// towerFFNByShape names each tower block's two MLP matrices by what they do,
// not what the file calls them: the one that expands NEmbd to the MLP's
// width is RoleVFC1, the one that contracts it back RoleVFC2, their biases
// with them. SmolVLM's mmproj names them the other way round. A block whose MLP is as wide as
// the tower cannot be told by shape and keeps the file's names; one whose
// matrices fit neither arrangement is refused.
func towerFFNByShape(s *source) error {
	d := uint64(s.front.NEmbd)
	type pair struct{ up, down, upB, downB *jlm.Tensor }
	blocks := map[int32]*pair{}
	for i := range s.Tensors {
		t := &s.Tensors[i]
		if t.Block == jlm.DenseBlock || t.Owner != jlm.OwnerOther {
			continue
		}
		p := blocks[t.Block]
		if p == nil {
			p = &pair{}
			blocks[t.Block] = p
		}
		switch t.Role {
		case jlm.RoleVFC1:
			p.up = t
		case jlm.RoleVFC2:
			p.down = t
		case jlm.RoleVFC1Bias:
			p.upB = t
		case jlm.RoleVFC2Bias:
			p.downB = t
		}
	}
	for b, p := range blocks {
		if p.up == nil || p.down == nil {
			continue
		}
		upK, upRows := p.up.Dims[0], p.up.Dims[1]
		downK, downRows := p.down.Dims[0], p.down.Dims[1]
		// A matrix over the tower's width is stored that wide or padded to
		// the next whole block (quantizeTower).
		pad := (d + q8Elems - 1) / q8Elems * q8Elems
		over := func(k uint64) bool { return k == d || k == pad }
		switch {
		case over(upK) && downRows == d && upRows == downK:
			// As named, or as wide as the tower and so as named.
		case upRows == d && over(downK) && upK == downRows:
			p.up.Role, p.down.Role = jlm.RoleVFC2, jlm.RoleVFC1
			if p.upB != nil {
				p.upB.Role = jlm.RoleVFC2Bias
			}
			if p.downB != nil {
				p.downB.Role = jlm.RoleVFC1Bias
			}
		default:
			return fmt.Errorf("convert: the tower's block %d has MLP matrices of %dx%d and %dx%d over a width of %d: "+
				"neither expands it", b, upK, upRows, downK, downRows, d)
		}
	}
	return nil
}

// markerIDs is each marker's id in s's vocabulary, found by its decoded piece.
func markerIDs(s *source, pieces ...string) ([]int32, error) {
	v, err := tok.New(s.Vocab)
	if err != nil {
		return nil, fmt.Errorf("convert: the tower's markers: %w", err)
	}
	out := make([]int32, len(pieces))
	for i, p := range pieces {
		id, ok := v.ID(p)
		if !ok {
			return nil, fmt.Errorf("convert: the tower's marker %q is no token of this vocabulary", p)
		}
		out[i] = id
	}
	return out, nil
}

// widestPicture is the widest side of a picture a tower's picture op reads
// (composer.PictureSide), the bound on a piece's grid.
const widestPicture = 4096

// sincosAxes writes the resampler's key positions as two tables of length
// rows each (jlm.RoleVRsPosAxes): row x of the first sin(x*w_i) then
// cos(x*w_i) over the first half, row y of the second the same of y over
// the second, w_i = 10000^(-i/(d/4)) for i < d/4 -- resampler.py's
// get_2d_sincos_pos_embed, whose first half is the column's (it meshgrids
// (w, h)), in float32 as numpy computes it.
func sincosAxes(s *source, d, length int) error {
	q := d / 4
	omega := make([]float32, q)
	for i := range omega {
		omega[i] = 1 / float32(math.Pow(10000, float64(float32(i)/float32(q))))
	}
	table := make([]float32, 2*length*d)
	for p := range length {
		x, y := table[p*d:(p+1)*d], table[(length+p)*d:(length+p+1)*d]
		for i, w := range omega {
			a := float64(float32(p) * w)
			sn, cs := float32(math.Sin(a)), float32(math.Cos(a))
			x[i], x[q+i] = sn, cs
			y[2*q+i], y[3*q+i] = sn, cs
		}
	}
	e := jlm.Tensor{Role: jlm.RoleVRsPosAxes, Block: jlm.DenseBlock, Index: -1,
		Owner: jlm.OwnerOther, Name: "resampler.pos_axes"}
	setF32Dims(&e, table, uint64(d), uint64(2*length))
	s.Tensors = append(s.Tensors, e)
	return nil
}

// processorTower is lt with the steps of the publisher's processor in place
// of its own, where the config WithModelConfig names states a class lt
// states steps for (mjTower.Processors), and lt where it names none.
func (o options) processorTower(lt *mjTower) (*mjTower, error) {
	if o.modelConfig == "" || len(lt.Processors) == 0 {
		return lt, nil
	}
	c, err := modelConfigOf(o.modelConfig)
	if err != nil {
		return nil, err
	}
	for _, class := range c.Architectures {
		if pre, ok := lt.Processors[class]; ok {
			with := *lt
			with.Pre = pre
			return &with, nil
		}
	}
	return lt, nil
}
