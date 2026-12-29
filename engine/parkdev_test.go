package engine

import (
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/nn"
)

// TestParkTakesTheCardHistoryOffAndBack: a session with every block on
// the device parks (its history comes home; the instance keeps its blocks on
// the card), resumes onto the device, and decodes the tokens its solo run on the
// device decodes. A session sharing its history (ShareKV) parks as a server
// parks it, into a pinned view of a memory cache (ParkInto), while another
// session runs the same prompt and the shared store is trimmed to nothing.
func TestParkTakesTheCardHistoryOffAndBack(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")
	if src := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"); fileExists(src) {
		p = jlmOf(t, src)
	}
	m, err := model.Open(p)
	if err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	defer m.Close()
	g := swaTier(t)
	defer g.Close()
	const half, n = 20, 40
	for _, share := range []bool{false, true} {
		name := map[bool]string{false: "own", true: "shared"}[share]
		t.Run(name, func(t *testing.T) {
			// Long enough that the history seals pages before the park.
			prompt := m.Vocab.Encode(strings.Repeat("Once upon a time there was a little fox. ", 24), true)
			shared := NewSharedStore()
			start := func(store bool) *Instance {
				st := testInstance(t, m, 1024)
				st.SetDevice(g)
				if st.GPULayers() != m.Cfg.NLayer {
					st.Close()
					t.Skipf("CARD TOO SMALL: placed %d of %d blocks (%s) -- this gate proved nothing here",
						st.GPULayers(), m.Cfg.NLayer, g.Err())
				}
				if store {
					if err := st.SetCacheKey("park/" + name); err != nil {
						t.Fatal(err)
					}
					if err := st.ShareKV(shared); err != nil {
						t.Fatal(err)
					}
				}
				return st
			}
			solo := start(false)
			lg, err := solo.Prefill(prompt)
			if err != nil {
				t.Fatal(err)
			}
			want, _ := decodeIDs(t, solo, Greedy(lg), n)
			solo.Close()

			st := start(share)
			defer st.Close()
			if share {
				lg, err = st.PrefillCached(prompt)
			} else {
				lg, err = st.Prefill(prompt)
			}
			if err != nil {
				t.Fatal(err)
			}
			got, next := decodeIDs(t, st, Greedy(lg), half)
			var ps ParkStats
			if share {
				ps, err = st.ParkInto(NewMemStore().Pinned())
			} else {
				ps, err = st.Park()
			}
			if err != nil {
				t.Fatal(err)
			}
			// The session's history comes home; the instance's blocks stay on the
			// card, for every session leasing it.
			if ps.Blocks != m.Cfg.NLayer || heldOnDevice(st) != 0 || st.GPULayers() != m.Cfg.NLayer {
				t.Fatalf("park brought %d blocks' history home, left %d bytes of it on the device and %d of %d blocks placed",
					ps.Blocks, heldOnDevice(st), st.GPULayers(), m.Cfg.NLayer)
			}
			if share {
				// Another session on the prompt while this one is parked, and
				// the store trimmed to what sessions hold.
				other := start(true)
				if _, err := other.PrefillCached(prompt); err != nil {
					t.Fatal(err)
				}
				other.Close()
				shared.Trim(0)
			}
			if _, err := st.Resume(); err != nil {
				t.Fatal(err)
			}
			if heldOnDevice(st) == 0 {
				t.Fatalf("resume left the session's history off the device (%v)", st.DeviceDeclines())
			}
			rest, _ := decodeIDs(t, st, next, n-half)
			got = append(got, rest...)
			if !slices.Equal(got, want) {
				t.Fatalf("parked and resumed on the device %v\nsolo %v", got, want)
			}
			t.Logf("%s: %d positions, %d blocks home and back, %d pages out; %d tokens equal to the solo run",
				name, len(prompt)+n, ps.Blocks, ps.PagesOut, n)
		})
	}
}

// heldOnDevice is what st's session holds on its device now.
func heldOnDevice(st *Instance) uint64 {
	if d, ok := st.ld.(nn.Session); ok {
		return d.HeldBytes()
	}
	return 0
}

// TestAParkedSessionResumesWhereItsBlockMoved: a session sharing its history,
// every block on the card but one attention block on the CPU device, parks
// as a server parks it (that block's pages go out to the store, pinned), and
// while it is parked the instance moves the block back onto the card -- as
// the server's orchestrator does while a long prompt beside it outgrows the
// card. The session resumes, and decodes the tokens its solo run decodes, on
// a dense model and on a hybrid. Before, the resume faulted the parked pages
// through the card the block was now on, where the session's history was not,
// and every one missed: the request failed with "no such kv page".
func TestAParkedSessionResumesWhereItsBlockMoved(t *testing.T) {
	dev := stepDevices()[0]
	for _, name := range []string{"dense", "hybrid"} {
		t.Run(name, func(t *testing.T) {
			var m *model.Model
			var io []Option
			if name == "hybrid" {
				m, io = hybridModel(t)
			} else {
				var err error
				p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")
				if src := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"); fileExists(src) {
					p = jlmOf(t, src)
				}
				if m, err = model.Open(p); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
				}
				defer m.Close()
			}
			g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || g == nil {
				noDevice(t, dev, err)
			}
			defer g.Close()
			moved := -1
			for li := range m.Cfg.NLayer {
				if !m.Cfg.LayerKind(li).Recurrent() {
					moved = li
				}
			}
			ctx := 1024
			if m.Cfg.NCtx > 0 && m.Cfg.NCtx < ctx {
				ctx = m.Cfg.NCtx
			}
			// Ids of no text, so the synthetic hybrid's vocabulary serves too,
			// and pages of a key tile, so the history seals several.
			prompt := make([]int32, min(ctx/2, 200))
			for i := range prompt {
				prompt[i] = int32((i*7 + 3) % m.Cfg.NVocab)
			}
			n := min(40, ctx-len(prompt)-4)
			half := n / 2
			shared := NewSharedStore()
			start := func() *Instance {
				st := testInstance(t, m, ctx, append(append([]Option(nil), io...), withKVPage(kvKeyTile))...)
				if err := st.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if st.GPULayers() != m.Cfg.NLayer {
					st.Close()
					t.Skipf("CARD TOO SMALL: placed %d of %d blocks (%s) -- this gate proved nothing here",
						st.GPULayers(), m.Cfg.NLayer, g.Err())
				}
				return st
			}
			solo := start()
			lg, err := solo.Prefill(prompt)
			if err != nil {
				t.Fatal(err)
			}
			want, _ := decodeIDs(t, solo, Greedy(lg), n)
			solo.Close()

			// A session of its own on the instance, as the server opens one,
			// parked and resumed as no lease (As) while the instance places
			// as no session in particular (Place).
			st := start()
			defer st.Close()
			sess, err := st.NewSession(ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer sess.Close()
			var got, rest []int32
			var next int32
			bind := func(f func(in *Instance) error) {
				t.Helper()
				var ferr error
				if err := st.Bind(sess, func(in *Instance) { ferr = f(in) }); err != nil || ferr != nil {
					t.Fatal(err, ferr)
				}
			}
			bind(func(in *Instance) error {
				if err := in.SetCacheKey("park/moved/" + name); err != nil {
					return err
				}
				if err := in.ShareKV(shared); err != nil {
					return err
				}
				if _, err := in.MoveBlocks(moved, moved+1, nn.CPU); err != nil {
					return err
				}
				lg, err := in.PrefillCached(prompt)
				if err != nil {
					return err
				}
				got, next = decodeIDs(t, in, Greedy(lg), half)
				return nil
			})
			var ps ParkStats
			st.As(sess, func(in *Instance) { ps, err = in.ParkInto(NewMemStore().Pinned()) })
			if err != nil {
				t.Fatal(err)
			}
			if ps.PagesOut == 0 {
				t.Fatalf("block %d on the CPU device sent no page out at the park: the gate resumes nothing from the store", moved)
			}
			if perr := st.Place(func(in *Instance) { _, err = in.MoveBlocks(moved, moved+1, dev) }); perr != nil || err != nil {
				t.Fatal(perr, err)
			}
			if !st.devAt(moved) {
				t.Fatalf("block %d did not go back onto %s while the session was parked", moved, dev)
			}
			var in int
			st.As(sess, func(i *Instance) { in, err = i.Resume() })
			if err != nil {
				t.Fatal(err)
			}
			bind(func(i *Instance) error {
				rest, _ = decodeIDs(t, i, next, n-half)
				return nil
			})
			got = append(got, rest...)
			if !slices.Equal(got, want) {
				t.Fatalf("parked with block %d on the CPU, resumed with it on %s: %v\nsolo %v", moved, dev, got, want)
			}
			t.Logf("%s: block %d moved home, parked (%d pages out), moved back to %s, resumed (%d in); %d tokens equal to the solo run",
				name, moved, ps.PagesOut, dev, in, n)
		})
	}
}
