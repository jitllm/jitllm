package engine

import (
	"fmt"
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestRowsPartsFormBesideTheBlocks places a picture model on a card twice:
// with the parts over rows asked for beside the blocks' forms once the first
// block is placed (nn.CodeWarmer), and with nothing warmed
// (gpu.WithoutCodeWarm). Warmed, every form of a part over rows the card
// binds was made in that walk: none is composed after the blocks are placed,
// and every form asked for is bound, so a part the card refuses is never
// asked. Both arms compose the same forms and encode a picture alike. On a
// card too small for the picture's blocks, each form asked for a part the
// card did not take is let go from the composer's cache at the placement's
// end. SmolVLM binds one rows program; Qwen2.5-VL one per class.
//
// VIOLATION SIGNATURE: parts over rows formed after the placement, as the
// unwarmed arm does, fail "formed N after the blocks were placed"; a refused
// part asked ahead fails "N asked ahead and never bound"; a form asked for a
// part the card declined and held fails "held N forms".
func TestRowsPartsFormBesideTheBlocks(t *testing.T) {
	ran := 0
	for _, pair := range [][2]string{
		{"SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"},
		{"Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"},
	} {
		t.Run(pair[0], func(t *testing.T) {
			text, proj := testmodels.Path(pair[0]), testmodels.Path(pair[1])
			if !sourcePresent(text, proj) {
				testmodels.Missing(t, "MODEL MISSING: %s and %s (see docs/testing.md) -- this gate proved nothing", text, proj)
			}
			m, err := model.Open(jlmOfPair(t, text, proj))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			img := principlePicture()
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					type arm struct {
						st    gpu.Stats
						heads int
						rows  []float32
						bytes uint64
					}
					place := func(opts ...gpu.Option) arm {
						g := stepTier(t, m, dev, false, opts...)
						defer g.Close()
						s := testInstance(t, m, 64)
						defer s.Close()
						if err := s.SetDevice(g); err != nil {
							t.Fatal(err)
						}
						a := arm{st: g.Stats(), bytes: placedBytes(g)}
						for k := range s.rowParts {
							if c := &s.rowParts[k]; c.head && c.part != nil {
								a.heads++
							}
						}
						if a.heads > 0 {
							out, err := testEncodePicture(s, img)
							if err != nil {
								t.Fatal(err)
							}
							a.rows = append([]float32(nil), out...)
						}
						return a
					}
					warm, cold := place(), place(gpu.WithoutCodeWarm())
					t.Logf("%s on %s: warmed %d rows forms, %d late, %d forgotten, %d composer runs; unwarmed %d late, %d composer runs; %d heads on the card",
						pair[0], dev, warm.st.RowsWarmed, warm.st.RowsFormedLate, warm.st.RowsForgotten, warm.st.ComposerRuns,
						cold.st.RowsFormedLate, cold.st.ComposerRuns, warm.heads)
					if warm.heads == 0 {
						t.Fatal("no rows program on the card: the gate proved nothing")
					}
					if cold.st.RowsWarmed != 0 || cold.st.RowsFormedLate == 0 {
						t.Fatalf("VIOLATION: the unwarmed placement warmed %d rows forms and formed %d late: the count sees no serial phase", cold.st.RowsWarmed, cold.st.RowsFormedLate)
					}
					if warm.st.RowsWarmed == 0 {
						t.Fatal("warmed no rows form beside the blocks")
					}
					if warm.st.RowsFormedLate != 0 {
						t.Fatalf("formed %d after the blocks were placed: want every rows form warmed beside them", warm.st.RowsFormedLate)
					}
					if warm.st.RowsForgotten != 0 {
						t.Fatalf("%d asked ahead and never bound, on a card holding every block", warm.st.RowsForgotten)
					}
					if warm.st.ComposerRuns != cold.st.ComposerRuns {
						t.Fatalf("composed %d forms, the unwarmed placement's %d", warm.st.ComposerRuns, cold.st.ComposerRuns)
					}
					if len(warm.rows) == 0 || len(warm.rows) != len(cold.rows) {
						t.Fatalf("picture rows: %d against %d", len(warm.rows), len(cold.rows))
					}
					for _, v := range warm.rows {
						if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
							t.Fatal("the warmed placement's picture encodes to a value that is not finite")
						}
					}
					if n, _ := nmseOf(warm.rows, cold.rows); !(n <= 1e-6) {
						t.Fatalf("the picture encodes to NMSE %.3e against the unwarmed placement's", n)
					}
					// A card that takes the text blocks and not the picture's
					// lets go of what it asked for the picture's parts.
					tight := 0
					for k := 7; k >= 1; k-- {
						t.Run(fmt.Sprintf("%d eighths", k), func(t *testing.T) {
							a := place(gpu.WithBudget(sched.Bytes(warm.bytes * uint64(k) / 8)))
							t.Logf("budget %d/8: warmed %d, late %d, forgotten %d, heads %d", k, a.st.RowsWarmed, a.st.RowsFormedLate, a.st.RowsForgotten, a.heads)
							if a.heads > 0 || a.st.RowsWarmed == 0 {
								return
							}
							if a.st.RowsForgotten == 0 {
								t.Fatalf("held %d forms asked for parts the card did not take", a.st.RowsWarmed)
							}
							tight++
						})
						if tight > 0 {
							break
						}
					}
					if tight == 0 {
						t.Logf("no budget from 7/8 to 1/8 left the picture's parts unplaced after warming them")
					}
					ran++
				})
			}
		})
	}
	if ran == 0 {
		nothingRan(t, "no picture model was placed on a card")
	}
}
