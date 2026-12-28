package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestARestoreThatFindsNothingKeepsTheReservation runs a hybrid on a card,
// sharing through the prefix cache, with history reserved for a prompt
// before its restore looks, as relocateFresh reserves it. With no restore
// point stored the restore lets nothing go, so the card announces no room
// the prompt's first chunk would take back. Once the prompt has run, the
// same prompt again lets the old sequence go and restores past it.
//
// VIOLATION SIGNATURE: a restore that lets the card's sequence go whatever
// it finds moves the card's room generation ("gave the reservation back");
// one that never lets it go restores nothing of the second prompt.
func TestARestoreThatFindsNothingKeepsTheReservation(t *testing.T) {
	dev := stepDevices()[0]
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	m, err := model.Open(jlmOf(t, testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := make([]int32, 0, 3*256+5)
	for j := 0; j < cap(prompt); j++ {
		prompt = append(prompt, int32((300+j*7)%m.Cfg.NVocab))
	}
	in := testInstance(t, m, 2048)
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if n := in.GPULayers(); n != m.Cfg.NLayer {
		t.Fatalf("%s took %d of %d blocks: %s", dev, n, m.Cfg.NLayer, g.Err())
	}
	mustKey(t, in, "reservation")
	if err := in.ShareKV(NewSharedStore()); err != nil {
		t.Fatal(err)
	}
	if !in.reserveKV(in.Session, len(prompt)) {
		t.Fatalf("%s refused %d positions of history", dev, len(prompt))
	}
	if in.kv.recurrent && in.kv.recAt == nil {
		in.kv.recAt, in.kv.endsAt = in.recFns()
	}
	in.kv.reseed(prompt)
	gen := g.RoomGen()
	n, err := in.restoreKV(len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	if n != 0 {
		t.Fatalf("restored %d positions with nothing stored", n)
	}
	if g.RoomGen() != gen {
		t.Fatal("a restore that found nothing gave the reservation back: the card announced room")
	}
	in.Reset()

	want, err := in.PrefillCached(prompt)
	if err != nil {
		t.Fatal(err)
	}
	want = append([]float32(nil), want...)
	in.Reset()
	if !in.reserveKV(in.Session, len(prompt)) {
		t.Fatalf("%s refused %d positions of history", dev, len(prompt))
	}
	got, err := in.PrefillCached(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if in.KVRestored() == 0 {
		t.Fatal("the prompt again restored nothing: the card kept the old sequence where the restore needed it gone")
	}
	if e, ok := coherentWithTheHost(want, got); !ok {
		t.Fatalf("restored past the old sequence, the logits sit at NMSE %.3e from the prompt's own", e)
	}
	t.Logf("nothing to find: no room announced; the prompt again restored %d of %d positions", in.KVRestored(), len(prompt))
}
