//go:build amd64 || arm64

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestThePredictionBlockGoesWithTheTrunk is where a prediction block is
// placed: in the trunk's own placement, where the trunk's last block runs,
// before the history's pool and the expert pages take the card's room. A
// trunk placed whole on a card holds its prediction block there at once --
// the block, its experts, its entry and its head, the host page given back
// -- and a speculation runs its entry and its head there. A seam that leaves
// the trunk's last block on the CPU leaves the prediction block there too,
// and a relocation of the trunk's last block takes it along at the next
// speculation. Counts, not rates: blocks placed, entry calls and heads
// served on each device.
func TestThePredictionBlockGoesWithTheTrunk(t *testing.T) {
	eachSpecModel(t, func(t *testing.T, name, path string) {
		m, io := openSpecModel(t, path)
		defer m.Close()
		c := m.Cfg
		ran := 0
		for _, spec := range testdevices.Specs("cuda:0", "vulkan:0", "metal") {
			t.Run(spec, func(t *testing.T) {
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				defer g.Close()
				ran++
				card := device.Name(spec)
				prompt := m.Vocab.Encode(specPrompts()[2], true)
				n := 24

				t.Run("whole", func(t *testing.T) {
					st := testInstance(t, m, len(prompt)+n+8, io...)
					defer st.Close()
					if err := st.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if st.GPULayers() != c.NLayer {
						t.Skipf("the trunk took %d of %d blocks: not a whole placement (%v)", st.GPULayers(), c.NLayer, st.DeviceDeclines())
					}
					d := st.draft
					if d == nil {
						t.Fatalf("the trunk's placement on %s placed no prediction block: %v", spec, st.DeviceDeclines())
					}
					if d.GPULayers() != 1 || d.WhereIs(d.lo) != st.WhereIs(st.hi-1) {
						t.Fatalf("prediction block %d is on %q, the trunk's last block on %q: %v; %s",
							d.lo, d.WhereIs(d.lo), st.WhereIs(st.hi-1), d.DeviceDeclines(), g.Err())
					}
					if c.MoEAt(d.lo) {
						eh := d.ld
						if !d.streamedAt(d.lo) && (eh == nil || !eh.HoldsExperts(d.lo)) {
							t.Fatalf("prediction block %d is on %s and its experts are not", d.lo, spec)
						}
					}
					if !d.HeadOnDevice() || d.entryDev == nil {
						t.Fatalf("the prediction block's head on the card %v, its entry %v: %v; %s",
							d.HeadOnDevice(), d.entryDev != nil, d.DeviceDeclines(), g.Err())
					}
					if d.fr.Retains(m.Container.PageOf(d.lo)) {
						t.Fatalf("the host keeps prediction block %d's page with the block on %s", d.lo, spec)
					}
					sp, err := st.Speculate(WithSpecDraft(3))
					if err != nil {
						t.Fatal(err)
					}
					defer sp.Close()
					if sp.Draft() != d {
						t.Fatalf("the speculation made a draft of its own beside the one placed with the trunk")
					}
					y, err := sp.Start(prompt, nil)
					if err != nil {
						t.Fatal(err)
					}
					for got := []int32{y}; len(got) < n; {
						ys, err := sp.Next(nil)
						if err != nil {
							t.Fatal(err)
						}
						got = append(got, ys...)
					}
					cpu, dev := entryCalls(d, card)
					s := sp.Stats()
					if cpu != 0 || dev == 0 || s.Drafted == 0 || s.DraftDeviceHeads == 0 {
						t.Fatalf("the entry ran %d times on the CPU and %d on %s; %d drafted, %d draft heads on the card",
							cpu, dev, spec, s.Drafted, s.DraftDeviceHeads)
					}
					specRan(t, "on "+spec, draftsAgree(name, nil), s.Drafted, s.Accepted)
					// A block whose experts stream reads them from its host page.
					if d.GPULayers() != 1 || !d.streamedAt(d.lo) && d.fr.Retains(m.Container.PageOf(d.lo)) {
						t.Fatalf("after speculating, prediction block %d is on the card %v and its host page held %v (streamed %v)",
							d.lo, d.GPULayers() == 1, d.fr.Retains(m.Container.PageOf(d.lo)), d.streamedAt(d.lo))
					}
				})

				t.Run("seam", func(t *testing.T) {
					st := testInstance(t, m, len(prompt)+n+8, io...)
					defer st.Close()
					if err := st.SetDeviceLayers(g, c.NLayer-1); err != nil {
						t.Fatal(err)
					}
					if st.devAt(st.hi - 1) {
						t.Fatalf("a seam below the last block left it on %s", spec)
					}
					d := st.draft
					if d == nil {
						t.Fatalf("the trunk's placement placed no prediction block: %v", st.DeviceDeclines())
					}
					if d.GPULayers() != 0 {
						t.Fatalf("the trunk's last block runs on the CPU and prediction block %d on %s", d.lo, d.WhereIs(d.lo))
					}
				})

				t.Run("off", func(t *testing.T) {
					st := testInstance(t, m, len(prompt)+n+8, append(io, WithPredictionPlacement(false))...)
					defer st.Close()
					if err := st.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if st.draft != nil {
						t.Fatalf("WithPredictionPlacement(false) and the trunk's placement placed prediction block %d on %q",
							st.draft.lo, st.draft.WhereIs(st.draft.lo))
					}
				})

				t.Run("follows", func(t *testing.T) {
					st := testInstance(t, m, len(prompt)+n+8, io...)
					defer st.Close()
					if err := st.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if st.GPULayers() != c.NLayer || st.draft == nil || st.draft.GPULayers() != 1 {
						t.Skipf("not a whole placement to move from: trunk %d of %d", st.GPULayers(), c.NLayer)
					}
					on := st.WhereIs(st.hi - 1)
					speculate := func() *Instance {
						sp, err := st.Speculate(WithSpecDraft(3))
						if err != nil {
							t.Fatal(err)
						}
						defer sp.Close()
						if _, err := sp.Start(prompt, nil); err != nil {
							t.Fatal(err)
						}
						if _, err := sp.Next(nil); err != nil {
							t.Fatal(err)
						}
						st.Reset()
						return sp.Draft()
					}
					if _, err := st.MoveBlocks(st.hi-1, st.hi, device.CPU); err != nil {
						t.Fatal(err)
					}
					if d := speculate(); d.WhereIs(d.lo) != device.CPU {
						t.Fatalf("the trunk's last block moved to the CPU and prediction block %d stayed on %q", d.lo, d.WhereIs(d.lo))
					}
					if _, err := st.MoveBlocks(st.hi-1, st.hi, on); err != nil {
						t.Fatal(err)
					}
					if d := speculate(); d.WhereIs(d.lo) != on || !d.streamedAt(d.lo) && d.fr.Retains(m.Container.PageOf(d.lo)) {
						t.Fatalf("the trunk's last block came back to %s and prediction block %d is on %q (host page held %v, streamed %v)",
							on, d.lo, d.WhereIs(d.lo), d.fr.Retains(m.Container.PageOf(d.lo)), d.streamedAt(d.lo))
					}
				})
			})
		}
		if ran == 0 {
			t.Skip("no device on this host -- this gate proved nothing")
		}
	})
}
