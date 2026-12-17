package convert

import (
	"fmt"
	"math"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/tok"
)

// statedSegment is the segment s carries written down as its reference runs it
// (jlm.Segment), as the projector library states it (librarySegment), so the
// engine knows no family. A projector the library states no segment for gets
// none, and the engine refuses its container by name.
func statedSegment(s *jlm.Source, o options) (*jlm.Segment, error) {
	if s.Vision == nil {
		return nil, nil
	}
	lt, by, err := librarySegment(s.Vision.Projector)
	if err != nil || lt == nil {
		return nil, err
	}
	pics, err := pictureLibrary()
	if err != nil {
		return nil, err
	}
	pics.taken = o.taken
	if lt, err = o.processorSegment(lt); err != nil {
		return nil, err
	}
	t, err := lt.state(by, s, o.longestEdge, segmentTook(o.taken, s.Vision.Projector.String()))
	if err != nil {
		return nil, err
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
	if t.Geometry, pre, err = segmentPicture(pics, t, s.Vision, t.Pre); err != nil {
		return nil, err
	}
	switch v := t.Video; {
	case v != nil && v.AsPictures() && len(v.Pre) > 0:
		if v.Frames, _, err = segmentPicture(pics, t, s.Vision, v.Pre); err != nil {
			return nil, fmt.Errorf("convert: the video's frames: %w", err)
		}
		v.Pre = nil
	case v != nil && !v.AsPictures():
		if v.Frames, v.Pre, err = videoFrames(pics, v); err != nil {
			return nil, err
		}
	}
	t.Pre = pre
	if err := t.Valid(); err != nil {
		return nil, fmt.Errorf("convert: the stated segment (%v): %w", s.Vision.Projector, err)
	}
	return t, nil
}

// StatesSegment reports whether the converter states projector p's segment, so a
// container of p written without one is a stale conversion.
func StatesSegment(p jlm.Projector) bool {
	t, _, err := librarySegment(p)
	return err == nil && t != nil
}

// StatesVideo reports whether the converter states how a projector's segment
// reads a video (jlm.Video).
func StatesVideo(p jlm.Projector) bool {
	if t, _, err := librarySegment(p); err == nil && t != nil {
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

// erfGELU is the activation of a segment whose class's hidden_act is "gelu"
// (ACT2FN's GELUActivation, the erf form): the file says only that the segment
// runs GELU. The segment runs exact GELU; the GGUF oracle runs the tanh form, a
// divergence.
func erfGELU(v *jlm.Vision, family string) (jlm.Expr, error) {
	if !v.Flags.Has(jlm.FlagGELU) || v.Flags.Has(jlm.FlagQuickGELU) {
		return jlm.Expr{}, fmt.Errorf("convert: %s: the segment's activation is not GELU", family)
	}
	var e jlm.ExprBuilder
	e.GELUErf(jlm.Operand(0))
	x := jlm.Expr{Terms: e.T}
	return x, x.Valid()
}

// segmentFFNByShape names each segment block's two MLP matrices by what they do,
// not what the file calls them: the one that expands NEmbd to the MLP's
// width is RoleVFC1, the one that contracts it back RoleVFC2, their biases
// with them. SmolVLM's mmproj names them the other way round. A block whose MLP is as wide as
// the segment cannot be told by shape and keeps the file's names; one whose
// matrices fit neither arrangement is refused.
func segmentFFNByShape(s *jlm.Source) error {
	d := uint64(s.Vision.NEmbd)
	type pair struct{ up, down, upB, downB *jlm.Tensor }
	blocks := map[int32]*pair{}
	for i := range s.Tensors {
		t := &s.Tensors[i]
		if t.Block == jlm.DenseBlock || !t.Role.Vision() {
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
		// A matrix over the segment's width is stored that wide or padded to
		// the next whole block (quantizeSegment).
		pad := (d + q8Elems - 1) / q8Elems * q8Elems
		over := func(k uint64) bool { return k == d || k == pad }
		switch {
		case over(upK) && downRows == d && upRows == downK:
			// As named, or as wide as the segment and so as named.
		case upRows == d && over(downK) && upK == downRows:
			p.up.Role, p.down.Role = jlm.RoleVFC2, jlm.RoleVFC1
			if p.upB != nil {
				p.upB.Role = jlm.RoleVFC2Bias
			}
			if p.downB != nil {
				p.downB.Role = jlm.RoleVFC1Bias
			}
		default:
			return fmt.Errorf("convert: the segment's block %d has MLP matrices of %dx%d and %dx%d over a width of %d: "+
				"neither expands it", b, upK, upRows, downK, downRows, d)
		}
	}
	return nil
}

// markerIDs is each marker's id in s's vocabulary, found by its decoded piece.
func markerIDs(s *jlm.Source, pieces ...string) ([]int32, error) {
	v, err := tok.New(s.Vocab)
	if err != nil {
		return nil, fmt.Errorf("convert: the segment's markers: %w", err)
	}
	out := make([]int32, len(pieces))
	for i, p := range pieces {
		id, ok := v.ID(p)
		if !ok {
			return nil, fmt.Errorf("convert: the segment's marker %q is no token of this vocabulary", p)
		}
		out[i] = id
	}
	return out, nil
}

// widestPicture is the widest side of a picture a segment's picture op reads
// (composer.PictureSide), the bound on a piece's grid.
const widestPicture = 4096

// sincosAxes writes the resampler's key positions as two tables of length
// rows each (jlm.RoleVRsPosAxes): row x of the first sin(x*w_i) then
// cos(x*w_i) over the first half, row y of the second the same of y over
// the second, w_i = 10000^(-i/(d/4)) for i < d/4 -- resampler.py's
// get_2d_sincos_pos_embed, whose first half is the column's (it meshgrids
// (w, h)), in float32 as numpy computes it.
func sincosAxes(s *jlm.Source, d, length int) error {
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
	e := jlm.Tensor{Role: jlm.RoleVRsPosAxes, Block: jlm.DenseBlock, Index: -1, Name: "resampler.pos_axes"}
	setF32Dims(&e, table, uint64(d), uint64(2*length))
	s.Tensors = append(s.Tensors, e)
	return nil
}

// processorSegment is lt with the steps of the publisher's processor in place
// of its own, where the config WithModelConfig names states a class lt
// states steps for (mjSegment.Processors), and lt where it names none.
func (o options) processorSegment(lt *mjSegment) (*mjSegment, error) {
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
