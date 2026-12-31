//go:build amd64

package composer

import (
	"image/color"
	"math"
	"strings"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/objdump"
	"github.com/jitllm/jitllm/internal/oracle"
)

// TestComposedCPUScalarPictureKeepsItsWordsInGeneralRegisters composes the
// picture input entry's picture an earlier converter stated for SmolVLM -- premultiplied
// RGBA resampled half-pixel bilinear to 512x512, in rows of 768 -- and holds it
// to the oracle, as shipped and with no loop across lanes, the form a
// refusal by the registers leaves. There its words -- the call's geometry
// read from a table, the pixel coordinates its floats convert to -- are the
// general registers', which spill: no table word is loaded into a vector
// (vpbroadcastd from memory) and no float converts in one (cvttps2dq,
// cvtps2dq); each conversion is a scalar one to a general register. In
// vector registers they crowded the map out of the sixteen there are, and
// the entry was refused.
func TestComposedCPUScalarPictureKeepsItsWordsInGeneralRegisters(t *testing.T) {
	const W, side = 768, 512
	rows := side * side * 3 / W
	noLanes := Default().WithoutInt8(DeviceCPU)
	prof := noLanes.Profile(DeviceCPU)
	prof.Off = map[string]bool{Vectorize{}.Name(): true}
	noLanes.SetProfile(DeviceCPU, prof)
	dev := Device{Kind: DeviceCPU, Slots: 1, Lanes: 8, ISA: uint64(cpu.Probe().ISA()), ExactDiv: true}
	mean, std := [3]float64{0.5, 0.5, 0.5}, [3]float64{0.5, 0.5, 0.5}
	for _, arm := range []struct {
		name   string
		r      *Registry
		scalar bool
	}{{"as shipped", Default().WithoutInt8(DeviceCPU), false}, {"no lanes", noLanes, true}} {
		b := graph.NewBlock(-1)
		b.In("unused", 1)
		b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "pixels", Width: W}}, nil,
			graph.Attrs{Pixels: graph.PixRGBAPremul, PicW: side, PicH: side, Chain: graph.ChainHalfPixel, Filter: graph.FilterLinear,
				Mean: mean, Std: std}, nil, nil)[0])
		if err := graph.Verify(b.G, graph.Facts{}); err != nil {
			t.Fatal(err)
		}
		_, codes, err := arm.r.Form(Request{Graph: b.G, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
		if err != nil {
			t.Fatalf("%s: %v", arm.name, err)
		}
		// The machine-code half reads the code back through GNU objdump;
		// where the host has none (a Windows box), the execution half below
		// still runs, as ssegate.Require leaves its half.
		if _, ok := objdump.Tool(); arm.scalar && !ok {
			t.Logf("%s: no GNU objdump that reads x86-64 -- the machine-code half of this gate did not run here", arm.name)
		} else if arm.scalar {
			converts := 0
			for _, code := range codes {
				for _, in := range objdump.Disasm(t, t.TempDir(), code.Name, code.CPU) {
					op, _, _ := strings.Cut(in.Text, " ")
					switch op = strings.TrimPrefix(op, "v"); {
					case op == "pbroadcastd" && strings.Contains(in.Text, "ptr"), op == "cvttps2dq", op == "cvtps2dq":
						t.Fatalf("%s: %s holds a word in a vector register: %s", arm.name, code.Name, in.Text)
					case op == "cvttss2si", op == "cvtss2si":
						converts++
					}
				}
			}
			if converts == 0 {
				t.Fatalf("%s: no float converted to a general register: the scalar conversions this gate holds never ran", arm.name)
			}
			t.Logf("%s: %d scalar conversions to a general register", arm.name, converts)
		}
		for _, c := range []struct{ w, h, pad int }{{640, 480, 12}, {300, 200, 0}, {517, 389, 5}} {
			stride := c.w*4 + c.pad
			pix := make([]byte, (c.h*stride+3)/4*4)
			for i := range pix {
				pix[i] = byte(i*131 + i/7)
			}
			// A premultiplied pixel's colour is at most its alpha.
			for y := range c.h {
				for x := range c.w {
					p := pix[y*stride+x*4:]
					p[0], p[1], p[2] = min(p[0], p[3]), min(p[1], p[3]), min(p[2], p[3])
				}
			}
			req := make([]uint32, RequestPicOW)
			req[RequestPicW], req[RequestPicH], req[RequestPicStride] = uint32(c.w), uint32(c.h), uint32(stride)
			words := unsafe.Slice((*uint32)(unsafe.Pointer(&pix[0])), len(pix)/4)
			got, err := runCPUBound(hostArm(), codes, []float32{0}, rows*W, [3][]uint32{}, nil, func(o Operand) []uint32 {
				switch o.Name {
				case "request":
					return req
				case "picture":
					return words
				}
				return nil
			})
			if err != nil {
				t.Fatalf("%s: %dx%d: %v", arm.name, c.w, c.h, err)
			}
			want := oracle.PictureOf(func(y, x int) [3]byte {
				p := pix[y*stride+x*4:]
				s := color.NRGBAModel.Convert(color.RGBA{R: p[0], G: p[1], B: p[2], A: p[3]}).(color.NRGBA)
				return [3]byte{s.R, s.G, s.B}
			}, c.w, c.h, side, side, mean, std)
			worst := 0.0
			for i, g := range got[:len(want)] {
				if math.IsNaN(float64(g)) {
					t.Fatalf("%s: %dx%d: element %d is NaN", arm.name, c.w, c.h, i)
				}
				worst = max(worst, math.Abs(float64(g-want[i])))
			}
			if worst > 2e-5 {
				t.Fatalf("%s: %dx%d: %g from the oracle", arm.name, c.w, c.h, worst)
			}
			t.Logf("%s: %dx%d: %.1e from the oracle", arm.name, c.w, c.h, worst)
		}
	}
}
