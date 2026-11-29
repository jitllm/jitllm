package oracle

import "math"

// VipsResize is pyvips' resize(ow / w, vscale = oh / h) of an RGB picture,
// three bytes a pixel, w x h, with libvips' defaults (kernel lanczos3, gap
// 2), as libvips 8.18 computes it on 8-bit samples: where an axis shrinks,
// vips_reducev then vips_reduceh -- each a box shrink by the whole part of
// shrink / gap (vips_shrinkv/h, ceil'd, the last sample read again past the
// end) and then lanczos3 at the residual shrink, its masks at 65 phases in
// 12-bit fixed point, rounded and clamped to a byte, its sample position
// stepped as libvips steps it (composer.VipsRowBand) -- and where an axis
// enlarges, vips_affine's bicubic over both axes, centre-sampled, each
// row's horizontal sum rounded but not clamped before the vertical one. It
// is the picture and its size.
func VipsResize(rgb []byte, w, h, ow, oh int) ([]byte, int, int) {
	return vipsResize(rgb, w, h, ow, oh, false)
}

// vipsResize is VipsResize, its box a rounded mean where mean says: a
// gate's violation.
func vipsResize(rgb []byte, w, h, ow, oh int, mean bool) ([]byte, int, int) {
	hs := max(float64(ow)/float64(w), 1/float64(w))
	vs := max(float64(oh)/float64(h), 1/float64(h))
	img := vipsImage{w: w, h: h, px: make([]int64, len(rgb))}
	for i, b := range rgb {
		img.px[i] = int64(b)
	}
	if vs < 1 {
		img = img.transposed().reduce(1/vs, mean, 128).transposed()
	}
	if hs < 1 {
		img = img.reduce(1/hs, mean, 0)
	}
	if hs > 1 || vs > 1 {
		img = img.affine(max(hs, 1), max(vs, 1))
	}
	out := make([]byte, len(img.px))
	for i, v := range img.px {
		out[i] = byte(v)
	}
	return out, img.w, img.h
}

type vipsImage struct {
	w, h int
	px   []int64
}

func (m vipsImage) at(x, y, c int) int64 {
	return m.px[(min(max(y, 0), m.h-1)*m.w+min(max(x, 0), m.w-1))*3+c]
}

func (m vipsImage) transposed() vipsImage {
	t := vipsImage{w: m.h, h: m.w, px: make([]int64, len(m.px))}
	for y := range m.h {
		for x := range m.w {
			copy(t.px[(x*t.w+y)*3:][:3], m.px[(y*m.w+x)*3:][:3])
		}
	}
	return t
}

// reduce is vips_reduceh by shrink, its sample position stepped by adding
// the shrink across each band of outputs from the band's first computed
// afresh: a whole row's (band 0, reduceh's strips) or, transposed,
// reducev's regions of 128 rows.
func (m vipsImage) reduce(shrink float64, mean bool, band int) vipsImage {
	out := int(float64(m.w)/shrink + 0.5)
	extra := float64(float64(out)*shrink) - float64(m.w)
	if n := max(1, int(math.Floor(float64(m.w)/float64(out)/2))); n > 1 {
		m = m.box(n, mean)
		shrink /= float64(n)
		extra /= float64(n)
	}
	if shrink == 1 {
		return m
	}
	pts := 2*int(math.RoundToEven(3*shrink)) + 1
	var masks [65][]int64
	for t := range masks {
		half := float64(float32(t)/64) + float64(pts)/2 - 1
		c := make([]float64, pts)
		sum := 0.0
		for i := range c {
			x := float64(float64(i)-half) / shrink
			if x >= -3 && x <= 3 {
				c[i] = vipsSinc(x) * vipsSinc(x/3)
			}
			sum += c[i]
		}
		masks[t] = make([]int64, pts)
		for i := range c {
			masks[t][i] = int64(int16(float64(c[i]/sum) * 4096))
		}
	}
	hoff := float64((1+extra)/2) - 1
	pad := int(math.Ceil(float64(pts)/2)) - 1
	r := vipsImage{w: out, h: m.h, px: make([]int64, out*m.h*3)}
	if band == 0 {
		band = out
	}
	var X float64
	for x := range out {
		if x%band == 0 {
			X = float64(float64(float64(x)+0.5)*shrink) - 0.5 - hoff
		} else {
			X += shrink
		}
		ix := int(X)
		mask := masks[(int(float64(X*128))&127+1)>>1]
		for y := range m.h {
			for c := range 3 {
				var s int64
				for i, k := range mask {
					s += k * m.at(ix+i-pad, y, c)
				}
				r.px[(y*out+x)*3+c] = min(max((s+2048)>>12, 0), 255)
			}
		}
	}
	return r
}

// box is vips_shrinkh by n, ceil'd.
func (m vipsImage) box(n int, mean bool) vipsImage {
	out := (m.w + n - 1) / n
	mul := int64(1<<32) / int64(256*n)
	r := vipsImage{w: out, h: m.h, px: make([]int64, out*m.h*3)}
	for y := range m.h {
		for x := range out {
			for c := range 3 {
				s := int64(n / 2)
				for i := range n {
					s += m.at(x*n+i, y, c)
				}
				if mean {
					r.px[(y*out+x)*3+c] = s / int64(n)
					continue
				}
				r.px[(y*out+x)*3+c] = (s * mul) >> 24
			}
		}
	}
	return r
}

// affine is vips_affine(hs, 0, 0, vs) with the bicubic interpolator,
// idx = idy = 0.5 and extend copy.
func (m vipsImage) affine(hs, vs float64) vipsImage {
	ow := int(hs*float64(m.w) + 0.5)
	oh := int(vs*float64(m.h) + 0.5)
	var cat [65][4]int64
	for t := range cat {
		x := float64(t) / 64
		cr1 := 1 - x
		cr2 := -0.5 * x
		cr3 := float64(cr1 * cr2)
		cone := float64(cr1 * cr3)
		cfou := float64(x * cr3)
		cr4 := cfou - cone
		for i, v := range [4]float64{cone, cr1 - cone + cr4, x - cfou - cr4, cfou} {
			cat[t][i] = int64(int32(v * 4096))
		}
	}
	taps := func(o int, s float64) (int, [4]int64) {
		e := float64(float64(o)/s) - 0.5 + 8
		return int(e) - 9, cat[(int(float64(e*128))&127+1)>>1]
	}
	r := vipsImage{w: ow, h: oh, px: make([]int64, ow*oh*3)}
	for y := range oh {
		y0, cy := taps(y, vs)
		for x := range ow {
			x0, cx := taps(x, hs)
			for c := range 3 {
				var s int64
				for j := range 4 {
					var row int64
					for i := range 4 {
						row += cx[i] * m.at(x0+i, y0+j, c)
					}
					s += cy[j] * ((row + 2048) >> 12)
				}
				r.px[(y*ow+x)*3+c] = min(max((s+2048)>>12, 0), 255)
			}
		}
	}
	return r
}

func vipsSinc(x float64) float64 {
	if x == 0 {
		return 1
	}
	x = float64(x * math.Pi)
	return math.Sin(x) / x
}
