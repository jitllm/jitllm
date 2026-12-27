//go:build jitllmfault

package engine

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
)

// dropFlipModels are the hybrids whose recurrent blocks a dropped capture
// stepped twice.
func dropFlipModels() []string {
	return []string{"synth-jamba.gguf", "synth-kimilinear@q8", "synth-kimik3.gguf"}
}

// TestADroppedCaptureFlipsOnce decodes each hybrid on every card that records
// its steps (a backend with no recording has no capture to drop), with every
// capture dropped and the step issued again unrecorded (an errServedCold's
// path, gpu.Faults.SetDropCaptures), and with its recordings replayed, and
// holds both to the run that records nothing: a linear block's halves flip
// once a step whatever its submission emitted. The violation flips them
// while the step is emitted ("emitflip"), so a dropped capture flips them
// twice, and must fail it (RULE 10).
func TestADroppedCaptureFlipsOnce(t *testing.T) {
	for _, file := range dropFlipModels() {
		t.Run(file, func(t *testing.T) {
			m := frontModel(t, file)
			ids := m.Vocab.Encode("Once upon a time", true)
			toks := make([]int32, 12)
			for i := range toks {
				toks[i] = int32((int(ids[i%len(ids)])*7 + i) % m.Vocab.Size())
			}
			parts := device.ComposedBlock | device.ComposedHead
			recorded := 0
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					ref, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, false)
					worst := func(got [][]float32) float64 {
						w := 0.0
						for i := range ref {
							for _, v := range got[i] {
								if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
									return math.Inf(1)
								}
							}
							e, _ := nmseOf(got[i], ref[i])
							w = max(w, e)
						}
						return w
					}
					replayed, st, _ := composedDecode(t, m, nil, dev, ids, toks, parts, false, false)
					if st.Captures == 0 {
						t.Logf("%s records no step: it has no capture to drop", dev)
						return
					}
					recorded++
					if w := worst(replayed); w > dropFlipNMSE {
						t.Fatalf("replaying its recordings, the decode reads %.3g NMSE from the run that records nothing", w)
					}
					arm := func(violation string) (float64, int64) {
						var f gpu.Faults
						f.SetDropCaptures(true)
						f.SetRecFault(violation)
						got, st, _ := composedDecode(t, m, nil, dev, ids, toks, parts, false, false, gpu.WithFaults(&f))
						if st.Captures != 0 {
							t.Fatalf("%d capture(s) kept with every capture dropped", st.Captures)
						}
						return worst(got), f.CapturesDropped()
					}
					w, dropped := arm("")
					if dropped < int64(len(toks)) {
						t.Fatalf("%d capture(s) dropped over %d decode steps: the dropped path did not run every step", dropped, len(toks))
					}
					if w > dropFlipNMSE {
						t.Fatalf("with every capture dropped and issued again, the decode reads %.3g NMSE from the run that records nothing", w)
					}
					v, vdropped := arm("emitflip")
					t.Logf("%s: %d capture(s) dropped, worst %.3g NMSE (replayed %.3g); flipping at emit: %d dropped, worst %.3g",
						dev, dropped, w, worst(replayed), vdropped, v)
					if !(v > dropFlipViolation) {
						t.Fatalf("flipping at emit reads %.3g NMSE with every capture dropped: the gate cannot see a block stepped twice", v)
					}
				})
			}
			if recorded == 0 {
				t.Fatalf("no device recorded a step: the gate proved nothing")
			}
		})
	}
}

// dropFlipNMSE is the distance a decode issued another way may read from the
// run that records nothing: the same launches, so none.
const dropFlipNMSE = 1e-12

// dropFlipViolation is the least distance a block stepped twice must read.
const dropFlipViolation = 1e-4
