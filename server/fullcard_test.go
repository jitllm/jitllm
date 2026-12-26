package server

import (
	"os"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/internal/testdevices"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TestAFullCardKeepsEveryBlock holds a card the model fills to its blocks
// before the forms a placement may make (the rows' walks): the history a
// prompt grows takes its room from those forms, never from the blocks, so
// no block placed on the card is paged out, given a slot fewer or read from
// the host again as the prompt and its reply run. JITLLM_FULL_CARD_MODEL
// names the model (LFM2-24B-A2B at Q4_K_M by default, which fills a 16 GB
// card); a prompt whose history did not grow past placement proves nothing
// and the gate says so.
func TestAFullCardKeepsEveryBlock(t *testing.T) {
	name := os.Getenv("JITLLM_FULL_CARD_MODEL")
	if name == "" {
		name = "lfm2/LFM2-24B-A2B-Q4_K_M.jlm"
	}
	dev := testdevices.Take(t, 1, "cuda:0")[0]
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, DefaultMaxSeq: 4096}))
	defer e.Close()
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, name), ModelID: "m", DeviceIDs: []string{dev, device.CPU}})
	if err != nil {
		t.Fatal(err)
	}
	g := lm.gpuTier()
	n := lm.m.Cfg.NLayer
	if g == nil || instBlocks(lm) != n {
		t.Fatalf("PRECONDITION: %d of %d blocks placed on %s", instBlocks(lm), n, dev)
	}
	placed := g.Stats()
	if _, err := e.CreateSession(SessionOptions{ModelID: "m", SessionID: "s"}); err != nil {
		t.Fatal(err)
	}
	c := serveEngine(t, e)
	prompt := strings.Repeat(story+" there was a little girl who lived in a village near the forest. ", 60)
	for range 2 {
		if o := complete(c, &v1.GenerateRequest{SessionId: "s", Prompt: text(prompt), MaxTokens: 64, IgnoreEos: true}); o.err != nil {
			t.Fatal(o.err)
		}
	}
	st := g.Stats()
	t.Logf("%s on %s: %d of %d blocks; placed: %d slots, %d page-in(s), %d host page(s), composed %d MiB, history pool %d MiB; after: %d slots, %d page-in(s), %d page-out(s), %d streamed, %d host page(s), composed %d MiB, history pool %d MiB, %d growth(s), %d walk(s) given back; budget used %d MiB",
		name, dev, instBlocks(lm), n, placed.Slots, placed.PageIns, placed.HostPages, placed.ComposedBytes>>20, placed.KVPoolBytes>>20,
		st.Slots, st.PageIns, st.PageOuts, st.StreamBlocks, st.HostPages, st.ComposedBytes>>20, st.KVPoolBytes>>20, st.KVGrows, st.RowWalksWithheld, st.BudgetUsed>>20)
	if st.KVGrows == 0 {
		t.Fatalf("PRECONDITION: the history never grew past placement on %s: the gate holds nothing", dev)
	}
	if st.Slots < placed.Slots || st.PageIns != placed.PageIns || st.PageOuts != 0 || st.HostPages != placed.HostPages {
		t.Errorf("%s gave its blocks' room to the history: %d slots of %d, %d page-in(s) and %d page-out(s) since placement, %d host page(s) of %d",
			dev, st.Slots, placed.Slots, st.PageIns-placed.PageIns, st.PageOuts, st.HostPages, placed.HostPages)
	}
}
