package server

import (
	"context"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"

	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device"
	hw "github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/internal/testdevices"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// cardUsed is the bytes the cards' pools have charged, every model's.
func cardUsed(e *Engine) uint64 {
	var n uint64
	for _, p := range e.pools.Pools() {
		if !p.Host() {
			n += p.Used()
		}
	}
	return n
}

// twoOnACard is an engine with 1200 MiB of one card, the CPU listed beside
// it: a model loaded first takes the card, one loaded second does not fit
// beside it.
func twoOnACard(t *testing.T) (*Engine, clients, string) {
	devs := testdevices.Take(t, 1, "cuda:0")
	e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
	t.Cleanup(e.Close)
	return e, serveEngine(t, e), devs[0] + "=1200M"
}

func (e *Engine) mustLoad(t *testing.T, id, file, spec string) *LoadedModel {
	t.Helper()
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, file), ModelID: id, DeviceIDs: []string{spec, device.CPU}})
	if err != nil {
		t.Fatal(err)
	}
	return lm
}

// TestDetachGivesTheCardBack: a model detached from its card gives back every
// byte it held there, its head and its scratch with its blocks, so the card's
// ledger reads what it read before the model was loaded and a second model
// then places every block. PlaceModel puts the first one back as a
// promotion would, demoting the second, though neither has a session.
//
// VIOLATION SIGNATURE. Moving the blocks alone (SetDeviceBlocks(s, 0), the
// "blocks only" arm) leaves the head and the scratch charged: the ledger
// stays above its pre-load bytes. A PlaceModel that does not attach the
// detached instance first places no block.
func TestDetachGivesTheCardBack(t *testing.T) {
	t.Run("detach", func(t *testing.T) {
		e, c, spec := twoOnACard(t)
		pre := cardUsed(e)
		a := e.mustLoad(t, "a", "Qwen3-0.6B-Q8_0.jlm", spec)
		if p := a.Placement(); p.DeviceBlocks != p.Blocks {
			t.Fatalf("a placed %d of %d blocks on an empty card: the fixture is wrong", p.DeviceBlocks, p.Blocks)
		}
		loaded := cardUsed(e)
		n, err := e.DetachModel("a")
		if err != nil {
			t.Fatal(err)
		}
		if n != a.m.Cfg.NLayer {
			t.Fatalf("DetachModel moved %d of %d blocks", n, a.m.Cfg.NLayer)
		}
		if got := cardUsed(e); got != pre {
			t.Fatalf("after DetachModel the card holds %d bytes; %d before the load, %d with a on it", got, pre, loaded)
		}
		// A second copy of a: what a held, b fits in.
		b := e.mustLoad(t, "b", "Qwen3-0.6B-Q8_0.jlm", spec)
		if p := b.Placement(); p.DeviceBlocks != p.Blocks {
			t.Fatalf("b placed %d of %d blocks on the card a left", p.DeviceBlocks, p.Blocks)
		}
		// Over the wire: a back on the card, b demoted for it.
		r, err := c.placement.PlaceModel(context.Background(), req(&v1.PlaceModelRequest{ModelId: "a"}))
		if err != nil {
			t.Fatal(err)
		}
		if got := r.Msg.GetDeviceBlocks(); got != int32(a.m.Cfg.NLayer) {
			t.Fatalf("PlaceModel put %d of %d of a's blocks on the card (moves %+v)", got, a.m.Cfg.NLayer, e.OrchMoves())
		}
		if p := b.Placement(); p.DeviceBlocks == p.Blocks {
			t.Fatalf("a took the card and b kept all %d blocks there: nothing was demoted", p.Blocks)
		}
	})
	t.Run("blocks only", func(t *testing.T) {
		e, _, spec := twoOnACard(t)
		pre := cardUsed(e)
		e.mustLoad(t, "a", "Qwen3-0.6B-Q8_0.jlm", spec)
		s, err := e.CreateSession(SessionOptions{ModelID: "a", SessionID: "s", MaxSeq: 64})
		if err != nil {
			t.Fatal(err)
		}
		if n := e.SetDeviceBlocks(s, 0); n != 0 {
			t.Fatalf("SetDeviceBlocks(s, 0) left %d blocks on the card", n)
		}
		if got := cardUsed(e); got == pre {
			t.Fatalf("SetDeviceBlocks(s, 0) gave back every byte: the detach arm's ledger check sees nothing")
		} else {
			t.Logf("blocks moved alone leave %d bytes charged (%d before the load)", got, pre)
		}
	})
}

// TestPlaceModelReachesAModelWithNoSession: a decision model and an encoder
// (which cannot have a session) are detached and placed again by name, and
// the encoder answers after.
//
// VIOLATION SIGNATURE. A PlaceModel that waits for a session to promote
// places none of either's blocks.
func TestPlaceModelReachesAModelWithNoSession(t *testing.T) {
	devs := testdevices.Take(t, 1, "cuda:0")
	e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
	t.Cleanup(e.Close)
	for _, m := range []struct{ id, file string }{
		{"dec", filepath.Join("openjev", "tinyopenjev-for-testing-Q8_0.jlm")},
		{"enc", filepath.Join("embed", "MiniLM-L6-v2.Q8_0.jlm")},
	} {
		lm := e.mustLoad(t, m.id, m.file, devs[0])
		if lm.Placement().DeviceBlocks == 0 {
			t.Fatalf("%s placed no block on the card at its load: %s", m.id, lm.Placement())
		}
		if _, err := e.DetachModel(m.id); err != nil {
			t.Fatal(err)
		}
		if n := lm.Placement().DeviceBlocks; n != 0 {
			t.Fatalf("%s holds %d blocks on the card after DetachModel", m.id, n)
		}
		n, err := e.PlaceModel(m.id)
		if err != nil {
			t.Fatal(err)
		}
		if n != lm.m.Cfg.NLayer {
			t.Fatalf("PlaceModel put %d of %s's %d blocks on the card: %s", n, m.id, lm.m.Cfg.NLayer, lm.Placement())
		}
	}
	r, err := e.Embed(context.Background(), EmbedOptions{Model: "enc", Inputs: []Prompt{{Kind: PromptText, Text: embedTexts()[0]}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Vectors) != 1 || len(r.Vectors[0]) == 0 {
		t.Fatalf("the placed encoder answered %d vectors", len(r.Vectors))
	}
}

// TestAKeptModelIsNeverAVictim: a kept model keeps its blocks on the card
// while another model's generate needs the room -- through a session opened
// after it was kept, and with no session at all, as a decision model -- and
// is still promoted when it generates. A pinned session is promoted too.
//
// VIOLATION SIGNATURE. Without keep, the "unkept" arm's a is demoted for b
// (the control: the gate sees a demotion it forbids). Drop the keep check
// from demotionVictim and the kept a loses its blocks; drop it from
// idleVictim and the kept decision model is b's victim; a promote that
// still returns on a pin leaves the pinned session at 0 blocks.
func TestAKeptModelIsNeverAVictim(t *testing.T) {
	turn := func(t *testing.T, c clients, id string) {
		t.Helper()
		if _, err := c.inference.Complete(context.Background(), req(&v1.GenerateRequest{SessionId: id, Prompt: text(story), MaxTokens: 4})); err != nil {
			t.Fatal(err)
		}
	}
	setup := func(t *testing.T, keep bool) (*Engine, clients, *LoadedModel, *LoadedModel) {
		e, c, spec := twoOnACard(t)
		a := e.mustLoad(t, "a", "Qwen3-0.6B-Q8_0.jlm", spec)
		if keep {
			if _, err := c.placement.SetModelKeep(context.Background(), req(&v1.SetModelKeepRequest{ModelId: "a", Keep: true})); err != nil {
				t.Fatal(err)
			}
		}
		b := e.mustLoad(t, "b", "Llama-3.2-1B-Instruct-Q4_K_M.jlm", spec)
		for _, s := range []struct{ model, id string }{{"a", "sa"}, {"b", "sb"}} {
			if _, err := e.CreateSession(SessionOptions{ModelID: s.model, SessionID: s.id, MaxSeq: 96}); err != nil {
				t.Fatal(err)
			}
		}
		if instBlocks(a) != a.m.Cfg.NLayer || instBlocks(b) == b.m.Cfg.NLayer {
			t.Fatalf("a holds %d of %d blocks and b %d of %d: the card held both, so the gate sees nothing",
				instBlocks(a), a.m.Cfg.NLayer, instBlocks(b), b.m.Cfg.NLayer)
		}
		turn(t, c, "sa")
		return e, c, a, b
	}
	t.Run("unkept", func(t *testing.T) {
		_, c, a, _ := setup(t, false)
		turn(t, c, "sb")
		if instBlocks(a) == a.m.Cfg.NLayer {
			t.Fatalf("b's generate left the unkept a whole on the card: no demotion for keep to forbid")
		}
	})
	t.Run("kept", func(t *testing.T) {
		e, c, a, b := setup(t, true)
		m, err := c.model.GetModel(context.Background(), req(&v1.GetModelRequest{ModelId: "a"}))
		if err != nil {
			t.Fatal(err)
		}
		if !m.Msg.GetModel().GetKeep() {
			t.Fatalf("GetModel does not report a kept")
		}
		turn(t, c, "sb")
		if got := instBlocks(a); got != a.m.Cfg.NLayer {
			t.Fatalf("the kept a went to %d of %d blocks for b's generate (moves %+v)", got, a.m.Cfg.NLayer, e.OrchMoves())
		}
		// Still promoted: off the card, a's generate brings it back, b
		// making the room.
		if _, err := e.DetachModel("a"); err != nil {
			t.Fatal(err)
		}
		turn(t, c, "sa")
		if got := instBlocks(a); got == 0 {
			t.Fatalf("the kept a was not promoted by its generate (moves %+v)", e.OrchMoves())
		}
		t.Logf("a %d, b %d blocks on the card", instBlocks(a), instBlocks(b))
	})
	t.Run("pinned is promoted", func(t *testing.T) {
		e, c, a, _ := setup(t, false)
		if _, err := c.placement.SetSessionPin(context.Background(), req(&v1.SetSessionPinRequest{SessionId: "sa", Pinned: true})); err != nil {
			t.Fatal(err)
		}
		s, err := c.session.GetSession(context.Background(), req(&v1.GetSessionRequest{SessionId: "sa"}))
		if err != nil {
			t.Fatal(err)
		}
		if !s.Msg.GetSession().GetPinned() {
			t.Fatalf("GetSession does not report sa pinned")
		}
		if _, err := e.DetachModel("a"); err != nil {
			t.Fatal(err)
		}
		turn(t, c, "sa")
		if instBlocks(a) == 0 {
			t.Fatalf("the pinned session was not promoted by its generate")
		}
	})
	t.Run("decision model", func(t *testing.T) {
		devs := testdevices.Take(t, 1, "cuda:0")
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		t.Cleanup(e.Close)
		dec := e.mustLoad(t, "dec", filepath.Join("openjev", "tinyopenjev-for-testing-Q8_0.jlm"), devs[0])
		b := e.mustLoad(t, "b", "Qwen3-0.6B-Q8_0.jlm", devs[0])
		if instBlocks(dec) == 0 {
			t.Fatalf("the decision model placed no block on the card")
		}
		if v := e.idleVictim(b, false, nil); v != dec {
			t.Fatalf("the unkept decision model is not b's idle victim (%v): the gate sees nothing", v)
		}
		if err := e.SetKeep("dec", true); err != nil {
			t.Fatal(err)
		}
		if !dec.Keep() {
			t.Fatalf("Keep does not report the decision model kept")
		}
		if v := e.idleVictim(b, false, nil); v != nil {
			t.Fatalf("the kept decision model is still a victim: %s", v.id)
		}
	})
}

// TestDevicesCarryTheirCostProfile: the CPU's entry names the CPU's model
// and every device carries the profile it is priced with -- the table's
// measurement of the hardware it states, or the derivation from what it
// states (tune.Store.Card) -- the card's among them, over the wire and from
// a model running on them.
//
// VIOLATION SIGNATURE. A CPU entry named for the platform ("linux/amd64
// host, ...") is not the name the table keys on, and its profile is missing.
func TestDevicesCarryTheirCostProfile(t *testing.T) {
	e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
	t.Cleanup(e.Close)
	c := serveEngine(t, e)
	// A host that does not say its model (a Windows or an arm64 Linux
	// runner) names its entry by the platform and carries no profile.
	host, err := hw.HostName()
	name := host
	if err != nil || host == "" {
		host, name = "", runtime.GOOS+"/"+runtime.GOARCH+" host, "+strconv.Itoa(runtime.NumCPU())+" logical CPUs"
	}
	devs, err := e.Devices(true)
	if err != nil {
		t.Fatal(err)
	}
	want := func(name, api string) *cost.Profile {
		if p, ok := cost.Known(name, api); ok {
			return &p
		}
		return nil
	}
	priced := 0
	for _, d := range devs {
		if d.Kind == KindCPU {
			if d.Name != name || d.Hardware != host {
				t.Fatalf("the CPU's entry is named %q (hardware %q); want %q (hardware %q)", d.Name, d.Hardware, name, host)
			}
			if w := want(host, runtime.GOARCH); (w == nil) != (d.Profile == nil) || w != nil && w.Name != d.Profile.Name {
				t.Fatalf("the CPU's profile is %+v, the table's %+v", d.Profile, w)
			}
		}
		if d.Profile != nil {
			priced++
		}
		t.Logf("%s: %q priced %v", d.ID, d.Hardware, d.Profile != nil)
	}
	if priced == 0 {
		// The CPU's entry was held to the table above, nil included: a host
		// in no row of it (a CI runner) carries no profile, and the wire
		// must carry none either.
		t.Logf("no device of %d carries a profile: this host's hardware is in no row of the table", len(devs))
	}
	ld, err := c.device.ListDevices(context.Background(), req(&v1.ListDevicesRequest{}))
	if err != nil {
		t.Fatal(err)
	}
	wire := 0
	for _, d := range ld.Msg.GetDevices() {
		if d.GetCostProfile() != nil {
			wire++
		}
	}
	if wire != priced {
		t.Fatalf("%d devices carry a profile over the wire, %d in the engine", wire, priced)
	}

	if !hasCUDA(devs) {
		t.Logf("no CUDA card listed: the model's card arm runs on a host with one")
		return
	}
	card := testdevices.Take(t, 1, "cuda:0")
	lm := e.mustLoad(t, "a", "Qwen3-0.6B-Q8_0.jlm", card[0])
	ps := lm.Profiles()
	if len(ps) < 2 || ps[0].ID != CPUGateID {
		t.Fatalf("the model's profiles %+v: want the CPU then its card", ps)
	}
	for _, p := range ps[1:] {
		if p.Hardware == "" || p.Profile == nil {
			t.Fatalf("the card %s (%q) the model runs on carries no profile", p.ID, p.Hardware)
		}
	}
	m, err := c.model.GetModel(context.Background(), req(&v1.GetModelRequest{ModelId: "a"}))
	if err != nil {
		t.Fatal(err)
	}
	if got := len(m.Msg.GetModel().GetDeviceCosts()); got != len(ps) {
		t.Fatalf("GetModel carries %d device costs, the model %d", got, len(ps))
	}
}

func hasCUDA(devs []DeviceInfo) bool {
	for _, d := range devs {
		if d.Backend == "cuda" && d.Available {
			return true
		}
	}
	return false
}
