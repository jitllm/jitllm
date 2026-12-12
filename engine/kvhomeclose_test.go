package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestTheLastInstanceGivesTheCardBack closes the one instance of a model on a
// card whose prefix the card names for the store its sessions share, and
// requires the card to hold nothing of the model afterwards -- its blocks,
// head, scratch and pool gone, by the backend's own count -- with the named
// pages handed to the store as they went (GPU.ReleaseModelHome): a second
// instance of the model restores the prefix from the store, uploading it to
// the card, and continues as a cold run does.
//
// VIOLATION SIGNATURE: a last release that keeps the model for its named
// pages leaves the whole model on the card after Close ("N bytes left on
// cuda:0"), and a release that drops them without homing restores nothing.
func TestTheLastInstanceGivesTheCardBack(t *testing.T) {
	dev := stepDevices()[0]
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	m, err := model.Open(jlmOf(t, testmodels.Path("tinyllama-1.1b-q3_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const page = 256
	prompt := make([]int32, 0, 2*page+3)
	for j := 0; j < 2*page; j++ {
		prompt = append(prompt, int32((300+j*7)%m.Cfg.NVocab))
	}
	prompt = append(prompt, 11, 23, 41)
	store := NewSharedStore()
	open := func(share bool) *Instance {
		t.Helper()
		s, err := NewInstance(m, 4*page)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if n := s.GPULayers(); n != m.Cfg.NLayer {
			t.Fatalf("%s took %d of %d blocks: %s", dev, n, m.Cfg.NLayer, g.Err())
		}
		if share {
			mustKey(t, s, "last-instance")
			if err := s.ShareKV(store); err != nil {
				t.Fatal(err)
			}
		}
		return s
	}
	cold := open(false)
	want, err := cold.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	want = append([]float32(nil), want...)
	cold.Close()

	a := open(true)
	if _, err := a.PrefillCached(prompt); err != nil {
		t.Fatal(err)
	}
	homed := g.Stats().KVPagesHomed
	a.Close()
	st := g.Stats()
	t.Logf("closed: %d named pages homed, the store holds %d bytes; the card %d bytes by the backend's count, %d charged",
		st.KVPagesHomed-homed, store.Bytes(), st.Allocated, st.BudgetUsed)
	if st.Allocated != 0 || st.HeadBytes != 0 || st.KVPoolBytes != 0 {
		t.Fatalf("%d bytes left on %s after the model's last instance closed (head %d, KV pool %d)",
			st.Allocated, dev, st.HeadBytes, st.KVPoolBytes)
	}
	if st.KVPagesHomed == homed {
		t.Fatal("the last release homed no named page: the gate cannot see the prefix go home")
	}

	b := open(true)
	defer b.Close()
	up := g.Stats().KVPagesUploaded
	got, err := b.PrefillCached(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if b.KVRestored() == 0 || g.Stats().KVPagesUploaded == up {
		t.Fatalf("the next instance restored %d positions and uploaded %d pages: the prefix did not survive the close",
			b.KVRestored(), g.Stats().KVPagesUploaded-up)
	}
	if e, ok := coherentWithTheHost(want, got); !ok {
		t.Fatalf("restored from the store, the logits sit at NMSE %.3e from a cold run's", e)
	}
	t.Logf("the next instance restored %d positions, %d pages uploaded", b.KVRestored(), g.Stats().KVPagesUploaded-up)
}
