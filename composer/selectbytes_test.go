package composer

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestTheSelectionHoldsNoBufferAnElement forms the sampler's walk and the
// whole row's walk (graph.SampleWalk at graph.SampleMaxK, the selection past
// selectMin) over two vocabularies at one row and at the 110 a card's ragged
// step holds of 151936 logits, on the CPU and on two cards as stated, and
// holds the widest buffer the selection names to under one byte a
// vocabulary entry a row: its places are counted from a word of masks for
// sixteen elements (selectWord), not held an element each. The split
// pass's planes are the pass's, a segment's sums, and are logged. A
// selection that held a count or a class an element, as it did, binds
// three buffers of four bytes an entry a row: with the rest, 243,860,480
// bytes on a card at 110 rows, which the card refused at every budget its
// blocks left.
func TestTheSelectionHoldsNoBufferAnElement(t *testing.T) {
	devs := map[string]Device{
		"cpu":       cpuDevice(hostArm()),
		"card":      {Kind: DeviceGPU, GroupShared: 48 << 10, Shared: 48 << 10, Slots: 65536, Lanes: 32, Units: 80, Regs: 255},
		"wide card": {Kind: DeviceGPU, GroupShared: 48 << 10, Shared: 96 << 10, Slots: 163840, Lanes: 32, Units: 80, Regs: 255},
	}
	held := 0
	for _, V := range []int{151936, 248320} {
		tk := graph.SampleTopK{NVocab: V, K: 256}
		for _, whole := range []bool{false, true} {
			g := (&graph.SampleWalk{SampleTopK: tk, Whole: whole}).Build()
			for name, dev := range devs {
				for _, rows := range []int{1, 110} {
					req := Request{Graph: g, Part: PartSample, Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: rows, Page: 64, Keys: 1}, Device: dev}
					if dev.Kind == DeviceCPU {
						req.Part = 0
					}
					_, codes, err := Default().Form(req)
					if err != nil {
						t.Fatalf("vocabulary %d, whole %v, %s, %d rows: forming: %v", V, whole, name, rows, err)
					}
					own := map[Operand]int64{}
					selected := false
					for _, c := range codes {
						for _, b := range c.Binds {
							if b.Operand.Kind == OperandScratch && (b.Read || b.Writes) {
								own[b.Operand] = max(own[b.Operand], b.Bytes)
								selected = selected || strings.Contains(b.Operand.Name, ".cnt0.")
							}
						}
					}
					if !selected {
						t.Fatalf("vocabulary %d, whole %v, %s, %d rows: no code binds the selection's threshold counts: the gate does not hold the selection", V, whole, name, rows)
					}
					var widest, planes Operand
					for o, n := range own {
						switch {
						case strings.HasSuffix(o.Name, ".planes"):
							if n > own[planes] {
								planes = o
							}
						case n > own[widest]:
							widest = o
						}
					}
					entries := float64(V * rows)
					if per := float64(own[widest]) / entries; per >= 1 {
						t.Errorf("vocabulary %d, whole %v, %s, %d rows: its widest buffer %s binds %d bytes, %.2f an entry a row",
							V, whole, name, rows, widest.Name, own[widest], per)
						continue
					}
					t.Logf("vocabulary %d, whole %v, %s, %d rows: %d codes, the widest buffer %s %.2f bytes an entry a row, the widest planes %s %.2f",
						V, whole, name, rows, len(codes), widest.Name, float64(own[widest])/entries, planes.Name, float64(own[planes])/entries)
					held++
				}
			}
		}
	}
	if want := 2 * 2 * len(devs) * 2; held != want {
		t.Fatalf("%d of %d forms held", held, want)
	}
}
