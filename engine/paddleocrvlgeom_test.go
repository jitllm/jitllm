package engine

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestPaddleOCRVLGeometryMatchesThePublisher holds PaddleOCR-VL's stated
// picture geometry to the sizes its publisher's processor gives over the sweep
// of TestPictureGeometryHoldsItsSweep (scripts/paddleocrgeomgold.py): the one
// square's resized size and its grid, at the checkpoint's bounds and the
// fixture's. A picture the processor refuses (an aspect past 200, a side that
// rounds to nothing) is not one the sweep's sum can be held against: it is
// counted and the geometry's answer logged.
func TestPaddleOCRVLGeometryMatchesThePublisher(t *testing.T) {
	raw, err := os.ReadFile(testmodels.Ref(t, "testdata/golden/qwenvl/paddleocrvl.geom.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Sides []int
		Real  struct{ Sizes []*[2]int }
		Fix   struct{ Sizes []*[2]int } `json:"fixture"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	ran := 0
	for _, src := range towerSources(t) {
		var sizes []*[2]int
		switch src.name {
		case "paddleocr-vl-1.8":
			sizes = ref.Real.Sizes
		case "synth-paddleocrvl.gguf":
			sizes = ref.Fix.Sizes
		default:
			continue
		}
		t.Run(src.name, func(t *testing.T) {
			m, err := model.Open(pairContainer(t, src))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			tg := pixelGraphs(m)
			var ps model.PictureSquares
			sweep := func(report bool) (held, bad, refused, answered int) {
				k := 0
				for _, w := range ref.Sides {
					for _, h := range ref.Sides {
						want := sizes[k]
						k++
						n, err := ps.Of(tg, w, h)
						if want == nil {
							refused++
							if err == nil {
								answered++
							}
							continue
						}
						var sq model.Square
						if err == nil && n == 1 {
							sq, err = ps.At(0)
						}
						if err != nil || n != 1 || sq.Ow != want[0] || sq.Oh != want[1] || sq.Gw*tg.Patch != want[0] || sq.Gh*tg.Patch != want[1] {
							bad++
							if report && bad < 10 {
								t.Errorf("%dx%d: %d squares (%v), resized to %dx%d, grid %dx%d patches; the publisher's one at %dx%d", w, h, n, err, sq.Ow, sq.Oh, sq.Gw, sq.Gh, want[0], want[1])
							}
							continue
						}
						held++
					}
				}
				return
			}
			held, bad, refused, answered := sweep(true)
			if held == 0 {
				t.Fatal("no picture was held to the publisher's size: this gate proved nothing")
			}
			t.Logf("%d pictures held to the publisher's sizes, %d bad, %d refused by the processor, of which the geometry answers %d", held, bad, refused, answered)
			// The violation: the resize's sides swapped.
			g := tg.Geometry
			viol := *g
			viol.Square[jlm.SqOw], viol.Square[jlm.SqOh] = g.Square[jlm.SqOh], g.Square[jlm.SqOw]
			tg.Geometry = &viol
			_, vbad, _, _ := sweep(false)
			tg.Geometry = g
			if vbad == 0 {
				t.Fatal("VIOLATION: a geometry with its resize's sides swapped matches the publisher")
			}
			t.Logf("violation (sides swapped): %d pictures off the publisher's", vbad)
			ran++
		})
	}
	if ran == 0 {
		t.Skip("no PaddleOCR-VL tower in the audit list")
	}
}
