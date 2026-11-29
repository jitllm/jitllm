package composer

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
)

// TestComposedCPUVipsResize runs libvips' resize as its passes
// (VipsPasses), each a raw Pillow-form resize (graph.Attrs.PicRaw) in band
// passes and a finish writing its bytes, the next reading them, and holds
// the last pass's bytes to the oracle's libvips resize byte for byte: box
// shrinks on either axis, the residual reduce, and the affine on one axis
// and on both, whose horizontal sums overshoot a byte. The violation is the
// same passes formed without PicRaw -- Pillow's bias and a byte between the
// sums -- which the box and the overshoot must part from.
func TestComposedCPUVipsResize(t *testing.T) {
	const W, side = 64, 32
	r := Default().WithoutInt8(DeviceCPU)
	dev := Device{Kind: DeviceCPU, Slots: 1, Lanes: 8, ISA: uint64(cpu.Probe().ISA()), ExactDiv: true}
	type vcase struct{ w, h, ow, oh int }
	cases := []vcase{{300, 200, 64, 64}, {40, 30, 64, 48}, {200, 20, 48, 48}, {17, 150, 48, 32}, {130, 517, 37, 61}, {64, 48, 64, 48}, {700, 90, 64, 30}}
	K, area, most := 4, 1, 1
	kinds := map[uint8]int{}
	for _, c := range cases {
		for _, p := range VipsPasses(c.w, c.h, c.ow, c.oh, nil) {
			K = max(K, p.VipsTapCount())
			area, most = max(area, p.OW*p.OH), max(most, p.OW, p.OH)
			kinds[p.Kind]++
		}
	}
	if kinds[VipsBox] == 0 || kinds[VipsReduce] == 0 || kinds[VipsAffine] == 0 {
		t.Fatalf("the cases' passes are %v: a kind is never run", kinds)
	}
	rows := (area + W - 1) / W
	form := func(raw bool, pass uint8) []Code {
		a := graph.Attrs{Pixels: graph.PixRGBA8, PicW: most, PicH: most, PicArea: area, PicLive: true, PicSide: side,
			Chain: graph.ChainPIL, Filter: graph.FilterLanczos, Taps: K, Std: [3]float64{1, 1, 1}, PicRaw: raw, PicPass: pass,
			PicBytes: pass == graph.PicFinish}
		b := graph.NewBlock(-1)
		b.In("unused", 1)
		res := graph.Result{Name: "pixels", Width: W}
		if a.PicBytes {
			res.Elem = graph.ElemU32
		} else {
			res.Width = 3
		}
		b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{res}, nil, a, nil, nil)[0])
		if err := graph.Verify(b.G, graph.Facts{}); err != nil {
			t.Fatal(err)
		}
		_, codes, err := r.Form(Request{Graph: b.G, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: dev, Apart: true})
		if err != nil {
			t.Fatalf("raw %v pass %d: %v", raw, pass, err)
		}
		return codes
	}
	E := PILEntryWords(K)
	probe := graph.Attrs{PicW: most, PicH: most, PicArea: area, PicLive: true, PicSide: side}
	req := make([]uint32, RequestPicTaps+PicEntries(probe)*E)
	acc := make([]uint32, area*3)
	resize := func(raw bool, band, fin []Code, c vcase) ([]byte, int, int) {
		rgb := oracle.PILPattern(c.w, c.h)
		rgba := make([]byte, c.w*c.h*4)
		for i := range c.w * c.h {
			copy(rgba[4*i:], rgb[3*i:3*i+3])
			rgba[4*i+3] = 255
		}
		words := unsafe.Slice((*uint32)(unsafe.Pointer(&rgba[0])), len(rgba)/4)
		w, h := c.w, c.h
		for _, p := range VipsPasses(c.w, c.h, c.ow, c.oh, nil) {
			if p.W != w || p.H != h {
				t.Fatalf("%v: a pass of %dx%d after %dx%d", c, p.W, p.H, w, h)
			}
			for i := range req {
				req[i] = 0xdeadbeef
			}
			req[RequestPicW], req[RequestPicH], req[RequestPicStride] = uint32(w), uint32(h), uint32(w*4)
			req[RequestPicOW], req[RequestPicOH] = uint32(p.OW), uint32(p.OH)
			req[RequestPicWide], req[RequestPicInk] = 0, 0
			bias, err := p.VipsBias()
			if err != nil {
				t.Fatal(err)
			}
			req[RequestPicBias] = bias
			B := PicBandRows(probe, p.OW)
			req[RequestPicBandRows] = uint32(B)
			if err := VipsTaps(p, false, 0, p.OW, K, req[RequestPicTaps:]); err != nil {
				t.Fatal(err)
			}
			if err := VipsTaps(p, true, 0, p.OH, K, req[RequestPicTaps+p.OW*E:]); err != nil {
				t.Fatal(err)
			}
			run := func(codes []Code) []float32 {
				got, err := runCPUBound(hostArm(), codes, []float32{0}, rows*W, [3][]uint32{}, nil, func(o Operand) []uint32 {
					switch o.Name {
					case "request":
						return req
					case "picture":
						return words
					case "picture.acc", "picture.acc.out":
						return acc
					}
					return nil
				})
				if err != nil {
					t.Fatalf("%v: %v", c, err)
				}
				return got
			}
			for i := range acc {
				acc[i] = 0xdeadbeef
			}
			for b := 0; b < h; b += B {
				req[RequestPicBand] = uint32(b)
				run(band)
			}
			got := run(fin)
			next := make([]uint32, p.OW*p.OH)
			for i := range next {
				next[i] = math.Float32bits(got[i])
				if next[i]>>24 != 0xff {
					t.Fatalf("%v: pass %+v's pixel %d reads %#08x", c, p, i, next[i])
				}
			}
			if p.OW*p.OH < rows*W {
				if past := math.Float32bits(got[p.OW*p.OH]); past != 0 {
					t.Fatalf("%v: the word past the picture reads %#08x", c, past)
				}
			}
			words, w, h = next, p.OW, p.OH
		}
		out := make([]byte, w*h*3)
		for i, v := range words {
			out[3*i], out[3*i+1], out[3*i+2] = byte(v), byte(v>>8), byte(v>>16)
		}
		return out, w, h
	}
	rawBand, rawFin := form(true, graph.PicBand), form(true, graph.PicFinish)
	pilBand, pilFin := form(false, graph.PicBand), form(false, graph.PicFinish)
	parted := 0
	for _, c := range cases {
		name := fmt.Sprintf("%dx%d to %dx%d", c.w, c.h, c.ow, c.oh)
		want, ww, wh := oracle.VipsResize(oracle.PILPattern(c.w, c.h), c.w, c.h, c.ow, c.oh)
		got, gw, gh := resize(true, rawBand, rawFin, c)
		if gw != ww || gh != wh {
			t.Fatalf("%s: %dx%d, libvips' %dx%d", name, gw, gh, ww, wh)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s: byte %d reads %d, libvips' %d", name, i, got[i], want[i])
			}
		}
		bad, _, _ := resize(false, pilBand, pilFin, c)
		n := 0
		for i := range want {
			if bad[i] != want[i] {
				n++
			}
		}
		if n > 0 {
			parted++
		}
		t.Logf("%s: libvips' %d bytes; without the raw passes %d part", name, len(want), n)
	}
	if parted < 3 {
		t.Fatalf("the violation parts on %d cases", parted)
	}
}
