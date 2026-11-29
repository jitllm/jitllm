package composer

import (
	"fmt"
	"math"
)

// The kinds of a pass of libvips' resize (VipsPass.Kind).
const (
	// VipsBox is vips_shrinkh/vips_shrinkv: each output the mean of N
	// samples, rounded as libvips' 8-bit box does, the side's last sample
	// read again past its end.
	VipsBox uint8 = iota
	// VipsReduce is vips_reduceh/vips_reducev's lanczos3 at the residual
	// shrink, its mask at one of 65 phases in 12-bit fixed point.
	VipsReduce
	// VipsAffine is vips_affine's bicubic (Catmull-Rom) on both axes,
	// centre-sampled, its masks at one of 65 phases in 12-bit fixed point;
	// an axis libvips' resize does not enlarge is sampled at a scale of 1.
	VipsAffine
)

// vipsGap is vips_resize's default reducing gap: a reduce first box-shrinks
// by the whole part of shrink / gap.
const vipsGap = 2.0

// vipsPhases is VIPS_TRANSFORM_SCALE, the phases a mask is tabled at, and
// vipsUnit VIPS_INTERPOLATE_SCALE, a mask's fixed point.
const (
	vipsPhases = 64
	vipsUnit   = 4096
)

// rawLift is the units a raw resize's horizontal sum is lifted by before
// its unsigned shift (graph.Attrs.PicRaw): a lanczos3 or Catmull-Rom sum of
// bytes is never below -rawLift units, and with it under 2^32.
const rawLift = 1 << (32 - 1 - pilPrecision)

// VipsRowBand is the rows over which libvips steps a vertical reduce's
// sample position by adding its shrink, from each band's first computed
// afresh (reducev's regions of 128 rows); a horizontal reduce steps it
// across the whole row (reduceh's strips). The sum's rounding is libvips',
// so a position on a phase's edge takes the phase libvips' would. Where
// libvips' sink cuts its regions otherwise -- behind a horizontal box, in
// 16 rows, and unevenly in places -- a row's phase can differ by one
// (.notes/divergences.md, "libvips' regions").
const VipsRowBand = 128

// VipsReduceTaps is the most taps a reduce pass reads: libvips' lanczos3 at
// a residual shrink under twice the gap.
const VipsReduceTaps = 2*12 + 1

// A VipsPass is one pass of libvips' resize (vips_resize, kernel lanczos3,
// gap 2), a resize of the Pillow form (graph.Attrs.PicRaw) over the last
// pass's bytes: the picture W x H in, OW x OH out, the axis it runs on
// (Vertical; an affine runs both) and what it computes.
type VipsPass struct {
	Kind     uint8
	Vertical bool
	W, H     int
	OW, OH   int
	// N is a box's samples an output.
	N int
	// Shrink and Extra are a reduce's residual shrink and the samples its
	// output invents past the input, both after its box (vips_reduceh's
	// residual_hshrink and extra_pixels).
	Shrink, Extra float64
	// HScale and VScale are an affine's scales.
	HScale, VScale float64
}

// VipsPasses appends to dst the passes pyvips' resize(ow / w, vscale = oh /
// h) runs on a w x h picture of 8-bit samples, in order: on the vertical
// axis its box and reduce, then on the horizontal, then where an axis is
// enlarged the affine over both; none for a picture already ow x oh. The
// last pass's output is the resize's, which may differ from ow x oh as
// libvips rounds it.
func VipsPasses(w, h, ow, oh int, dst []VipsPass) []VipsPass {
	hs := float64(ow) / float64(w)
	vs := float64(oh) / float64(h)
	hs = max(hs, 1/float64(w))
	vs = max(vs, 1/float64(h))
	if vs < 1 {
		dst, h = vipsReduce(dst, true, w, h, 1/vs)
	}
	if hs < 1 {
		dst, w = vipsReduce(dst, false, w, h, 1/hs)
	}
	if hs > 1 || vs > 1 {
		a := VipsPass{Kind: VipsAffine, W: w, H: h, HScale: max(hs, 1), VScale: max(vs, 1)}
		a.OW, a.OH = vipsRoundInt(a.HScale*float64(w)), vipsRoundInt(a.VScale*float64(h))
		dst = append(dst, a)
	}
	return dst
}

// vipsReduce appends an axis's reduce by shrink of a side of n samples --
// its box where the gap takes one, then the residual reduce -- and is the
// side's samples after them.
func vipsReduce(dst []VipsPass, vertical bool, w, h int, shrink float64) ([]VipsPass, int) {
	n := w
	if vertical {
		n = h
	}
	out := int(float64(n)/shrink + 0.5)
	extra := float64(float64(out)*shrink) - float64(n)
	at := func(p VipsPass, o int) VipsPass {
		p.Vertical, p.W, p.H, p.OW, p.OH = vertical, w, h, w, h
		if vertical {
			p.OH, h = o, o
		} else {
			p.OW, w = o, o
		}
		return p
	}
	if box := max(1, int(math.Floor(float64(n)/float64(out)/vipsGap))); box > 1 {
		o := (n + box - 1) / box
		dst = append(dst, at(VipsPass{Kind: VipsBox, N: box}, o))
		shrink /= float64(box)
		extra /= float64(box)
		n = o
	}
	if shrink != 1 {
		dst = append(dst, at(VipsPass{Kind: VipsReduce, Shrink: shrink, Extra: extra}, out))
	}
	return dst, out
}

// vipsRoundInt is VIPS_ROUND_INT: half away from zero.
func vipsRoundInt(v float64) int {
	if v > 0 {
		return int(v + 0.5)
	}
	return int(v - 0.5)
}

// VipsTapCount is the most taps an entry of pass p reads (VipsTaps).
func (p VipsPass) VipsTapCount() int {
	switch p.Kind {
	case VipsBox:
		return p.N
	case VipsReduce:
		return vipsPoints(p.Shrink)
	}
	return 4
}

// vipsPoints is vips_reduce_get_points for lanczos3: 2 rint(3 shrink) + 1.
func vipsPoints(shrink float64) int { return 2*int(math.RoundToEven(3*shrink)) + 1 }

// VipsBias is what pass p's finishes add before their shift
// (RequestPicBias): half the unit, or for a box the bias at which its
// weights (VipsTaps) round as libvips' box does.
func (p VipsPass) VipsBias() (uint32, error) {
	if p.Kind != VipsBox {
		return 1 << (pilPrecision - 1), nil
	}
	_, b, err := vipsBoxWeights(p.N)
	return b, err
}

// vipsBoxWeights is the weight w and bias b at which a box of n 8-bit
// samples, (w s + b) >> pilPrecision over their sum s, is libvips' 8-bit
// box: ((s + n/2) m) >> 24, m = 2^32 / (256 n) truncated. Each output q is
// a run of sums from the first that reaches it, and a w holds every run
// where the biases each run allows meet.
func vipsBoxWeights(n int) (uint32, uint32, error) {
	m := int64(1<<32) / int64(256*n)
	h := int64(n / 2)
	first := func(q int64) int64 { return max((q<<24+m-1)/m-h, 0) }
	top := int64(255 * n)
	unit := int64(1) << pilPrecision
	for d := range int64(17) {
		w := unit/int64(n) + (d+1)/2*(1-2*(d%2))
		lo, hi := int64(math.MinInt64), int64(math.MaxInt64)
		for q := int64(0); ; q++ {
			s0 := first(q)
			if s0 > top {
				break
			}
			s1 := min(first(q+1)-1, top)
			if s1 < s0 {
				continue
			}
			lo = max(lo, q*unit-w*s0)
			hi = min(hi, (q+1)*unit-1-w*s1)
		}
		if lo <= hi && hi >= 0 && lo < unit {
			return uint32(w), uint32(max(lo, 0)), nil
		}
	}
	return 0, 0, fmt.Errorf("composer: no weights hold libvips' box of %d samples", n)
}

// VipsTaps writes the entries of outputs from to from+n-1 of pass p on one
// axis (vertical, or the columns) into dst, n entries of PILEntryWords(k)
// words each as PILTaps writes them: the first sample an output reads, how
// many, then their weights at the Pillow form's fixed point -- libvips'
// 12-bit weights shifted up to it, a box's its own (vipsBoxWeights); the
// axis a box or reduce does not run on reads its own sample alone. A tap
// past the side reads its last sample and one before it its first, as
// libvips' copy extend does, so each entry folds those into its edge's.
func VipsTaps(p VipsPass, vertical bool, from, n, k int, dst []uint32) error {
	side, out := p.W, p.OW
	if vertical {
		side, out = p.H, p.OH
	}
	if from < 0 || from+n > out {
		return fmt.Errorf("composer: libvips' taps of outputs %d to %d of %d", from, from+n, out)
	}
	E := PILEntryWords(k)
	var ws [256]int64
	put := func(i, first, count int) error {
		lo, hi := min(max(first, 0), side-1), min(max(first+count-1, 0), side-1)
		if hi-lo+1 > k {
			return fmt.Errorf("composer: libvips' entry of %d taps, past %d", hi-lo+1, k)
		}
		e := dst[i*E : (i+1)*E]
		clear(e)
		e[0], e[1] = uint32(lo), uint32(hi-lo+1)
		for t := range count {
			at := min(max(first+t, 0), side-1) - lo
			e[2+at] = uint32(int32(int64(int32(e[2+at])) + ws[t]))
		}
		return nil
	}
	if p.Kind != VipsAffine && p.Vertical != vertical {
		ws[0] = 1 << pilPrecision
		for i := range n {
			if err := put(i, from+i, 1); err != nil {
				return err
			}
		}
		return nil
	}
	switch p.Kind {
	case VipsBox:
		w, _, err := vipsBoxWeights(p.N)
		if err != nil {
			return err
		}
		if p.N > len(ws) {
			return fmt.Errorf("composer: libvips' box of %d samples", p.N)
		}
		for t := range p.N {
			ws[t] = int64(w)
		}
		for i := range n {
			if err := put(i, (from+i)*p.N, p.N); err != nil {
				return err
			}
		}
	case VipsReduce:
		pts := vipsPoints(p.Shrink)
		if pts > VipsReduceTaps {
			return fmt.Errorf("composer: libvips' reduce of %d points, past %d", pts, VipsReduceTaps)
		}
		var masks [vipsPhases + 1][VipsReduceTaps]int64
		var made [vipsPhases + 1]bool
		hoff := float64((1+p.Extra)/2) - 1
		pad := int(math.Ceil(float64(pts)/2)) - 1
		band := out
		if vertical {
			band = VipsRowBand
		}
		fresh := func(o int) float64 { return float64(float64(float64(o)+0.5)*p.Shrink) - 0.5 - hoff }
		x := fresh(from / band * band)
		for o := from / band * band; o < from; o++ {
			x += p.Shrink
		}
		for i := range n {
			o := from + i
			if i > 0 {
				x += p.Shrink
			}
			if o%band == 0 {
				x = fresh(o)
			}
			ix := int(x)
			tx := (int(float64(x*vipsPhases*2))&(vipsPhases*2-1) + 1) >> 1
			if !made[tx] {
				vipsLanczosMask(masks[tx][:pts], p.Shrink, float64(float32(tx)/vipsPhases))
				made[tx] = true
			}
			for t, c := range masks[tx][:pts] {
				ws[t] = c << (pilPrecision - 12)
			}
			if err := put(i, ix-pad, pts); err != nil {
				return err
			}
		}
	case VipsAffine:
		s := p.HScale
		if vertical {
			s = p.VScale
		}
		for i := range n {
			x := float64(float64(from+i)/s) - 0.5 + 8
			ix := int(x)
			tx := (int(float64(x*vipsPhases*2))&(vipsPhases*2-1) + 1) >> 1
			for t, c := range vipsCatmull(float64(tx) / vipsPhases) {
				ws[t] = int64(int32(c*vipsUnit)) << (pilPrecision - 12)
			}
			if err := put(i, ix-9, 4); err != nil {
				return err
			}
		}
	}
	return nil
}

// vipsLanczosMask writes libvips' lanczos3 mask of len(out) points at
// shrink and phase x into out, normalised, in its 12-bit fixed point
// truncated toward zero (calculate_coefficients, then the cast to short).
func vipsLanczosMask(out []int64, shrink, x float64) {
	half := x + float64(len(out))/2 - 1
	var c [VipsReduceTaps]float64
	sum := 0.0
	for i := range out {
		c[i] = vipsLanczos3(float64(float64(i)-half) / shrink)
		sum += c[i]
	}
	for i := range out {
		out[i] = int64(int16(float64(c[i]/sum) * vipsUnit))
	}
}

// vipsLanczos3 is libvips' filter<VIPS_KERNEL_LANCZOS3>.
func vipsLanczos3(x float64) float64 {
	if x >= -3 && x <= 3 {
		return vipsSinc(x) * vipsSinc(x/3)
	}
	return 0
}

// vipsSinc is libvips' sinc_filter.
func vipsSinc(x float64) float64 {
	if x == 0 {
		return 1
	}
	x = float64(x * math.Pi)
	return math.Sin(x) / x
}

// vipsCatmull is libvips' calculate_coefficients_catmull at phase x.
func vipsCatmull(x float64) [4]float64 {
	cr1 := 1 - x
	cr2 := -0.5 * x
	cr3 := float64(cr1 * cr2)
	cone := float64(cr1 * cr3)
	cfou := float64(x * cr3)
	cr4 := cfou - cone
	return [4]float64{cone, cr1 - cone + cr4, x - cfou - cr4, cfou}
}
