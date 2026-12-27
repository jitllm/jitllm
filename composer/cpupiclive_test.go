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

// TestComposedCPUPicturePILLiveSums resizes pictures far smaller than their
// class (graph.Attrs.PicArea, PicSide) through a band pass and finish
// formed for a device of one worker and of eight: each pass's sums held to
// the ones the picture's band and output reach (Facts.Rows), dealt over
// the workers, every byte Pillow's (oracle.PILResize). It counts the sums'
// kernels that loop over their live rows alone and those dealt into
// calls: a form computing every sum its class holds, or one call doing
// it, is the violation.
func TestComposedCPUPicturePILLiveSums(t *testing.T) {
	const W, side, area, most = 48, 512, 512 * 512, 4096
	r := Default().WithoutInt8(DeviceCPU)
	type pcase struct{ w, h, ow, oh int }
	cases := []pcase{{150, 97, 90, 40}, {97, 150, 40, 90}, {640, 480, 64, 48}, {61, 61, 60, 60}}
	K := 0
	for _, c := range cases {
		K = max(K, PILTapCount(graph.FilterCubic, c.w, c.ow), PILTapCount(graph.FilterCubic, c.h, c.oh))
	}
	a := graph.Attrs{Pixels: graph.PixRGBA8, PicW: most, PicH: most, PicArea: area, PicLive: true, PicSide: side,
		Chain: graph.ChainPIL, Filter: graph.FilterCubic, Taps: K, Std: [3]float64{1, 1, 1}}
	rows := (area*3 + W - 1) / W
	request := func(pass uint8, slots int) Request {
		pa := a
		pa.PicPass = pass
		b := graph.NewBlock(-1)
		b.In("unused", 1)
		b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "pixels", Width: W}}, nil, pa, nil, nil)[0])
		if err := graph.Verify(b.G, graph.Facts{}); err != nil {
			t.Fatal(err)
		}
		dev := Device{Kind: DeviceCPU, Slots: slots, Lanes: 8, ISA: uint64(cpu.Probe().ISA()), ExactDiv: true}
		return Request{Graph: b.G, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: dev, Apart: true}
	}
	for _, slots := range []int{1, 8} {
		ks, err := r.formKernels(request(graph.PicBand, slots))
		if err != nil {
			t.Fatal(err)
		}
		held, dealt, sums := 0, 0, 0
		for _, k := range ks {
			if k.Rows == 0 {
				continue
			}
			sums++
			for _, l := range k.Loops {
				if l.Capped && l.Count > 0 {
					held++
					break
				}
			}
			if k.Calls > 0 && len(k.Space) > 0 && k.Space[0] > 1 {
				dealt++
			}
		}
		// The band pass's sums: a horizontal reduction a channel, the
		// vertical one and its accumulation.
		if sums != 5 || held != sums || slots > 1 && dealt < 4 {
			t.Fatalf("%d slots: %d of the band pass's kernels hold live rows, %d loop over them alone, %d dealt into calls; want 5, 5 and, past one slot, 4 or more",
				slots, sums, held, dealt)
		}
		t.Logf("%d slots: %d sums' kernels loop over their live rows alone, %d dealt into calls", slots, held, dealt)
		_, band, err := r.Form(request(graph.PicBand, slots))
		if err != nil {
			t.Fatal(err)
		}
		_, fin, err := r.Form(request(graph.PicFinish, slots))
		if err != nil {
			t.Fatal(err)
		}
		E := PILEntryWords(K)
		req := make([]uint32, RequestPicTaps+PicEntries(a)*E)
		acc := make([]uint32, area*3)
		for _, c := range cases {
			name := fmt.Sprintf("%d slots, %dx%d to %dx%d", slots, c.w, c.h, c.ow, c.oh)
			rgb := oracle.PILPattern(c.w, c.h)
			rgba := make([]byte, c.w*c.h*4)
			for i := range c.w * c.h {
				copy(rgba[4*i:], rgb[3*i:3*i+3])
				rgba[4*i+3] = 255
			}
			words := unsafe.Slice((*uint32)(unsafe.Pointer(&rgba[0])), len(rgba)/4)
			for i := range req {
				req[i] = 0xdeadbeef
			}
			req[RequestPicW], req[RequestPicH], req[RequestPicStride] = uint32(c.w), uint32(c.h), uint32(c.w*4)
			req[RequestPicOW], req[RequestPicOH] = uint32(c.ow), uint32(c.oh)
			req[RequestPicWide], req[RequestPicInk] = 0, 0
			B := min(PicBandRows(a, c.ow), 64)
			req[RequestPicBandRows] = uint32(B)
			PILTaps(graph.FilterCubic, c.w, c.ow, 0, c.ow, K, req[RequestPicTaps:])
			PILTaps(graph.FilterCubic, c.h, c.oh, 0, c.oh, K, req[RequestPicTaps+c.ow*E:])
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
					t.Fatalf("%s: %v", name, err)
				}
				return got
			}
			for i := range acc {
				acc[i] = 0xdeadbeef
			}
			for b := 0; b < c.h; b += B {
				req[RequestPicBand] = uint32(b)
				run(band)
			}
			got := run(fin)
			full := oracle.PILResize(rgb, c.w, c.h, c.ow, c.oh, true)
			for i := range c.ow * c.oh * 3 {
				if math.Abs(float64(got[i])*255-float64(full[i])) > 1e-3 {
					t.Fatalf("%s: byte %d reads %v in bands of %d, Pillow's %d", name, i, got[i]*255, B, full[i])
				}
			}
			t.Logf("%s: %d bands of %d rows, every one of %d bytes Pillow's", name, (c.h+B-1)/B, B, c.ow*c.oh*3)
		}
	}
}

// TestComposedCPUPicturePILFixedClassForms forms a picture of a fixed size's
// band pass (its output sides known, so its vertical sums' live rows are a
// constant) on a device of a worker count that is not a power of two: the
// share each call takes is a quotient of two known words, folded before the
// lowering (a form that does not compose is the violation).
func TestComposedCPUPicturePILFixedClassForms(t *testing.T) {
	r := Default().WithoutInt8(DeviceCPU)
	formed := 0
	for _, f := range []uint8{graph.FilterBilinear, graph.FilterCubic, graph.FilterLanczos} {
		for _, side := range []int{896, 384, 512} {
			a := graph.Attrs{Pixels: graph.PixRGBA8, PicW: side, PicH: side, PicSide: PictureSide, Chain: graph.ChainPIL, Filter: f,
				Std: [3]float64{1, 1, 1}, PicPass: graph.PicBand}
			a.Taps = max(PILTapCount(f, PictureMaxSide, a.PicW), PILTapCount(f, PictureMaxSide, a.PicH))
			for _, slots := range []int{1, 8, 12, 14} {
				b := graph.NewBlock(-1)
				b.Out(b.Emit(graph.OpPicture, nil, []graph.Result{{Name: "pixels.band", Width: 3}}, nil, a, nil, nil)[0])
				dev := Device{Kind: DeviceCPU, Slots: slots, Lanes: 8, ISA: uint64(cpu.Probe().ISA()), ExactDiv: true}
				req := Request{Graph: b.G, Step: Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: dev, Apart: true}
				ks, err := r.formKernels(req)
				if err != nil {
					t.Fatal(err)
				}
				held := 0
				for _, k := range ks {
					if k.Rows != 0 {
						held++
					}
				}
				if held != 5 {
					t.Fatalf("filter %d, a %d square, %d slots: %d of the band pass's kernels hold live rows, want 5", f, side, slots, held)
				}
				if _, _, err := r.Form(req); err != nil {
					t.Fatalf("filter %d, a %d square, %d slots: %v", f, side, slots, err)
				}
				formed++
			}
		}
	}
	t.Logf("%d band passes of a fixed size formed, each with its 5 sums held to their live rows", formed)
}

// TestComposedCPURopeTableLoopsKeepTheirTrips forms rotary tables of one
// pair up to 64 for steps of one row up to 2048 on the CPU. A table's rows
// are its calls (RowCalls) or a single row, so no loop of it runs over its
// live rows (Kernel.Rows): each forms, and no loop of it is held to a
// count. A bound put on the loop over its pairs computes too few of them,
// and one on a loop of one trip keeps it from folding away (a form that
// does not compose, or a held loop, is the violation).
func TestComposedCPURopeTableLoopsKeepTheirTrips(t *testing.T) {
	r := Default()
	formed := 0
	for _, nrot := range []int{2, 4, 6, 8, 16, 64, 128} {
		for _, rows := range []int{1, 7, 64, 2048} {
			for _, slots := range []int{1, 6, 14} {
				g := (&graph.RopeTable{NRot: nrot}).Build()
				dev := Device{Kind: DeviceCPU, Slots: slots, Lanes: 8, ISA: uint64(cpu.Probe().ISA()), ExactDiv: true}
				req := Request{Graph: g, Rotaries: []graph.Rotary{{NRot: nrot, Base: 10000}}, Apart: true,
					Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32, Seqs: 1}, Device: dev}
				ks, err := r.formKernels(req)
				if err != nil {
					t.Fatalf("%d turned, %d rows, %d slots: %v", nrot, rows, slots, err)
				}
				for _, k := range ks {
					for li, l := range k.Loops {
						if k.Rows != 0 && l.Capped {
							t.Fatalf("%d turned, %d rows, %d slots: %s's loop %d (%d trips) is held to the table's live rows", nrot, rows, slots, k.Name, li, l.Trip)
						}
					}
				}
				if _, _, err := r.Form(req); err != nil {
					t.Fatalf("%d turned, %d rows, %d slots: %v", nrot, rows, slots, err)
				}
				formed++
			}
		}
	}
	t.Logf("%d rotary tables formed, none of their loops held to the live rows", formed)
}
